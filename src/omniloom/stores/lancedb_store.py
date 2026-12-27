"""生产级 LanceDB 向量库统一封装（Arrow/Lance 列式本地持久化与对象存储 + SQL 预过滤）。

核心特性：
1. 支持本地目录嵌入式持久存储（经 POSIX 硬链接检测保护，规避 exFAT/SMB 的 MVCC 提交异常）以及
   远端对象存储 URI（`s3://` / `gs://` / `az://` / LanceDB Cloud `db://`）。
2. 自动管理强类型 Arrow 表 Schema：标量元数据以原生 Arrow 列存储，支持 DataFusion 原生
   `where(..., prefilter=True)` 谓词下推预过滤；嵌套 `dict`/`list` 元数据以 `_omniloom_extra_json` 无损保真。
3. 支持 `merge_insert("id")` 幂等覆盖更新、按 ID / SQL 条件 / `doc_id` 幂等删除以及统一相似度分值换算。
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.contracts import VectorRecord, VectorSearchHit
from omniloom.errors import CollectionNotFoundError, OptionalDependencyError, VectorStoreError
from omniloom.stores.base import (
    INTERNAL_EXTRA_META_KEY,
    BaseVectorStore,
    resolve_posix_db_dir,
    restore_metadata,
    split_scalar_and_extra_metadata,
)
from omniloom.stores.filters import compile_lancedb_filter
from omniloom.vectors.metrics import MetricType, distance_to_similarity, normalize_metric

_RESERVED_COLS: frozenset[str] = frozenset({"id", "vector", "text", INTERNAL_EXTRA_META_KEY, "_distance", "_score"})


def _import_lancedb() -> tuple[Any, Any]:
    os.environ.setdefault("RUST_LOG", "error")
    try:
        import lancedb
        import pyarrow as pa
    except ImportError as exc:
        raise OptionalDependencyError("lancedb", "lancedb", "LanceDB 列式向量存储引擎") from exc
    return lancedb, pa


def _arrow_type_for_value(pa: Any, value: Any) -> Any:
    if isinstance(value, bool):
        return pa.bool_()
    if isinstance(value, int):
        return pa.int64()
    if isinstance(value, float):
        return pa.float64()
    return pa.string()


def _coerce_for_arrow(pa: Any, arrow_type: Any, value: Any) -> Any:
    """将输入值安全转换为目标 Arrow 列兼容的 Python 原生类型。"""
    if value is None:
        return None
    if pa.types.is_boolean(arrow_type):
        return bool(value)
    if pa.types.is_integer(arrow_type):
        return int(value)
    if pa.types.is_floating(arrow_type):
        return float(value)
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return str(value)
    return value


class LanceDBVectorStore(BaseVectorStore):
    """生产级 LanceDB 列式磁盘原生向量库适配器。"""

    engine_name = "lancedb"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        uri: str | None = None,
        api_key: str | None = None,
        region: str | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        **kwargs: Any,
    ) -> None:
        lancedb, pa = _import_lancedb()
        self._lancedb = lancedb
        self._pa = pa
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._is_remote = False

        resolved_path: Path | None = None
        if uri:
            self._uri = str(uri)
            self._is_remote = True
            conn_kwargs: dict[str, Any] = {}
            if api_key:
                conn_kwargs["api_key"] = api_key
            if region:
                conn_kwargs["region"] = region
            self._db = lancedb.connect(self._uri, **conn_kwargs)
        elif path is not None:
            resolved_path, _ = resolve_posix_db_dir(path, subname="lancedb")
            self._uri = str(resolved_path)
            self._db = lancedb.connect(self._uri)
        else:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="omniloom_lancedb_")
            resolved_path = Path(self._tmp_dir.name)
            self._uri = str(resolved_path)
            self._db = lancedb.connect(self._uri)

        super().__init__(
            path=resolved_path,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
        )
        self._meta_file = (resolved_path / ".omniloom_lancedb_meta.json") if resolved_path is not None else None
        self._meta_cache: dict[str, dict[str, Any]] = self._load_meta_file()

    def _load_meta_file(self) -> dict[str, dict[str, Any]]:
        if self._meta_file is not None and self._meta_file.exists():
            try:
                data = json.loads(self._meta_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _save_meta_file(self) -> None:
        if self._meta_file is None:
            return
        self._meta_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._meta_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._meta_cache, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._meta_file)

    def _table_names(self) -> list[str]:
        if hasattr(self._db, "list_tables"):
            listing = self._db.list_tables()
            if hasattr(listing, "tables"):
                return sorted(str(t) for t in listing.tables)
            return sorted(str(t) for t in listing)
        return sorted(str(t) for t in self._db.table_names())

    def _open_table(self, col_name: str) -> Any:
        if col_name not in set(self._table_names()):
            raise CollectionNotFoundError(f"LanceDB 表 '{col_name}' 不存在")
        return self._db.open_table(col_name)

    def _get_table_info(self, col_name: str) -> tuple[Any, int, MetricType]:
        table = self._open_table(col_name)
        meta = self._meta_cache.get(col_name, {})
        dim = meta.get("dimension")
        if dim is None:
            vec_field = table.schema.field("vector")
            if hasattr(vec_field.type, "list_size") and vec_field.type.list_size:
                dim = int(vec_field.type.list_size)
            else:
                dim = self.dimension or 0
        metric = normalize_metric(meta.get("metric", self.metric))
        return table, int(dim), metric

    def _build_schema(
        self,
        dimension: int,
        scalar_types: Mapping[str, Any] | None = None,
    ) -> Any:
        pa = self._pa
        fields = [
            pa.field("id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), int(dimension))),
            pa.field("text", pa.string()),
            pa.field(INTERNAL_EXTRA_META_KEY, pa.string()),
        ]
        for col_name, col_type in sorted((scalar_types or {}).items()):
            if col_name not in _RESERVED_COLS:
                fields.append(pa.field(col_name, col_type))
        return pa.schema(fields)

    def create_collection(
        self,
        name: str | None = None,
        dimension: int | None = None,
        *,
        metric: str | None = None,
        recreate: bool = False,
        **kwargs: Any,
    ) -> None:
        col_name = self._resolve_collection(name)
        target_dim = dimension if dimension is not None else self.dimension
        if target_dim is None or int(target_dim) <= 0:
            raise VectorStoreError("创建 LanceDB 表必须提供正整数 dimension")
        target_dim = int(target_dim)
        target_metric = normalize_metric(metric if metric is not None else self.metric)

        if self.has_collection(col_name):
            if not recreate:
                _, existing_dim, _ = self._get_table_info(col_name)
                self._validate_dimension(target_dim, existing_dim, context=f"表 '{col_name}'")
                return
            self.drop_collection(col_name)

        schema = self._build_schema(target_dim)
        self._db.create_table(col_name, schema=schema, mode="overwrite")
        self._meta_cache[col_name] = {"dimension": target_dim, "metric": target_metric}
        self._save_meta_file()
        if col_name == self.collection_name:
            self.dimension = target_dim
            self.metric = target_metric

    def has_collection(self, name: str | None = None) -> bool:
        col_name = self._resolve_collection(name)
        return col_name in set(self._table_names())

    def drop_collection(self, name: str | None = None) -> None:
        col_name = self._resolve_collection(name)
        self._meta_cache.pop(col_name, None)
        self._save_meta_file()
        if self.has_collection(col_name):
            self._db.drop_table(col_name)

    def list_collections(self) -> list[str]:
        return self._table_names()

    def _infer_scalar_column_types(self, records: Sequence[VectorRecord]) -> dict[str, Any]:
        pa = self._pa
        col_types: dict[str, Any] = {}
        for rec in records:
            scalars, _ = split_scalar_and_extra_metadata(rec.metadata)
            for k, v in scalars.items():
                if k in _RESERVED_COLS:
                    continue
                t = _arrow_type_for_value(pa, v)
                if k not in col_types:
                    col_types[k] = t
                elif col_types[k] != t:
                    # 同一字段混入 int 与 float 时提升为 float64，其余类型冲突统一升为 string
                    if (pa.types.is_integer(col_types[k]) and pa.types.is_floating(t)) or (
                        pa.types.is_floating(col_types[k]) and pa.types.is_integer(t)
                    ):
                        col_types[k] = pa.float64()
                    else:
                        col_types[k] = pa.string()
        return col_types

    def _build_rows_for_schema(
        self,
        records: Sequence[VectorRecord],
        mat: np.ndarray,
        schema: Any,
    ) -> list[dict[str, Any]]:
        pa = self._pa
        scalar_col_types = {
            f.name: f.type for f in schema if f.name not in _RESERVED_COLS
        }
        rows: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            scalars, extras = split_scalar_and_extra_metadata(rec.metadata)
            row: dict[str, Any] = {
                "id": rec.id,
                "vector": mat[idx].tolist(),
                "text": rec.text,
            }
            for col_name, col_type in scalar_col_types.items():
                if col_name in scalars:
                    row[col_name] = _coerce_for_arrow(pa, col_type, scalars[col_name])
                else:
                    row[col_name] = None
            # 任何未出现在原生列中的额外标量字段同样保留在 extra_json 中，确保 100% 无损读取
            for k, v in scalars.items():
                if k not in scalar_col_types:
                    extras[k] = v
            row[INTERNAL_EXTRA_META_KEY] = json.dumps(extras, ensure_ascii=False) if extras else ""
            rows.append(row)
        return rows

    def upsert(
        self,
        records: Sequence[VectorRecord],
        *,
        collection: str | None = None,
        batch_size: int = 256,
    ) -> int:
        if not records:
            return 0
        col_name = self._resolve_collection(collection)
        inferred_dim = int(np.asarray(records[0].vector).reshape(-1).shape[0])
        if not self.has_collection(col_name):
            self.create_collection(col_name, dimension=self.dimension or inferred_dim, metric=self.metric)

        table, dim, metric = self._get_table_info(col_name)

        # 若当前表为空表且本批记录携带了标量元数据列，原地扩展 Schema 以解锁原生 SQL prefilter
        existing_scalar_cols = {f.name for f in table.schema if f.name not in _RESERVED_COLS}
        if table.count_rows() == 0:
            inferred_cols = self._infer_scalar_column_types(records)
            if set(inferred_cols.keys()) - existing_scalar_cols:
                full_schema = self._build_schema(dim, inferred_cols)
                table = self._db.create_table(col_name, schema=full_schema, mode="overwrite")
                self._meta_cache[col_name] = {"dimension": dim, "metric": metric}
                self._save_meta_file()

        total_written = 0
        for batch in self._iter_batches(records, batch_size):
            # 同一批次内去重同 ID 记录（保留后者），避免 merge_insert 单批内主键冲突
            dedup: dict[str, tuple[VectorRecord, int]] = {}
            mat = self._prepare_record_matrix(batch, expected_dim=dim, normalize_for_cosine=False)
            for idx, rec in enumerate(batch):
                dedup[rec.id] = (rec, idx)
            unique_recs = [r for r, _ in dedup.values()]
            unique_mat = np.ascontiguousarray(np.vstack([mat[i] for _, i in dedup.values()]).astype(np.float32))

            rows = self._build_rows_for_schema(unique_recs, unique_mat, table.schema)
            if table.count_rows() == 0:
                table.add(rows)
            else:
                (
                    table.merge_insert("id")
                    .when_matched_update_all()
                    .when_not_matched_insert_all()
                    .execute(rows)
                )
            total_written += len(batch)
        return total_written

    @staticmethod
    def _lance_metric(metric: MetricType) -> str:
        return {"cosine": "cosine", "ip": "dot", "l2": "l2"}[metric]

    @staticmethod
    def _convert_distance(dist: float, metric: MetricType) -> float:
        if metric == "cosine":
            return float(distance_to_similarity(dist, metric="cosine", cosine_is_distance=True))
        if metric == "ip":
            return float(distance_to_similarity(dist, metric="ip", ip_is_distance=True))
        return float(distance_to_similarity(dist, metric="l2", squared_l2=True))

    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        top_k: int = 5,
        filters: Any = None,
        collection: str | None = None,
        **kwargs: Any,
    ) -> list[VectorSearchHit]:
        if top_k <= 0:
            return []
        col_name = self._resolve_collection(collection)
        table, dim, metric = self._get_table_info(col_name)
        q_vec = self._prepare_vector(query_vector, expected_dim=dim, normalize_for_cosine=False)

        total_rows = int(table.count_rows())
        if total_rows == 0:
            return []

        parsed_flt = self._parse_filter(filters)
        table_cols = {f.name for f in table.schema}
        can_pushdown = parsed_flt is not None and parsed_flt.referenced_fields().issubset(table_cols)

        query_builder = table.search(q_vec.tolist()).metric(self._lance_metric(metric))
        if parsed_flt is not None and can_pushdown:
            sql_expr = compile_lancedb_filter(parsed_flt)
            if sql_expr:
                query_builder = query_builder.where(sql_expr, prefilter=True)
            rows = query_builder.limit(int(top_k)).to_list()
        elif parsed_flt is not None:
            # 过滤条件引用了未建原生列的动态扩展字段时，拉取候选并在 Python 层精确校验
            fetch_k = min(total_rows, max(int(top_k) * 8, 64))
            rows = query_builder.limit(fetch_k).to_list()
        else:
            rows = query_builder.limit(int(top_k)).to_list()

        hits: list[VectorSearchHit] = []
        for row in rows:
            meta = restore_metadata(row, skip_keys=_RESERVED_COLS)
            if parsed_flt is not None and not can_pushdown and not parsed_flt.matches(meta):
                continue
            score = self._convert_distance(float(row.get("_distance", 0.0)), metric)
            hits.append(
                VectorSearchHit(
                    id=str(row.get("id") or ""),
                    score=score,
                    text=str(row.get("text") or ""),
                    metadata=meta,
                )
            )
            if len(hits) >= int(top_k):
                break
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    @staticmethod
    def _escape_sql_str(val: str) -> str:
        return "'" + val.replace("'", "''") + "'"

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        filters: Any = None,
        doc_id: str | None = None,
        collection: str | None = None,
    ) -> int:
        if ids is None and filters is None and doc_id is None:
            raise VectorStoreError("delete() 必须至少提供 ids、filters 或 doc_id 之一")
        col_name = self._resolve_collection(collection)
        if not self.has_collection(col_name):
            return 0
        table, _, _ = self._get_table_info(col_name)
        before = int(table.count_rows())
        if before == 0:
            return 0

        parsed_flt = self._parse_filter(filters, doc_id=doc_id)
        table_cols = {f.name for f in table.schema}

        if ids is not None and len(ids) == 0 and parsed_flt is None:
            return 0

        # 能直接拼成原生 SQL WHERE 时一步原生删除
        can_sql_filter = parsed_flt is None or parsed_flt.referenced_fields().issubset(table_cols)
        if can_sql_filter:
            clauses: list[str] = []
            if ids is not None:
                if not ids:
                    return 0
                id_list = ", ".join(self._escape_sql_str(str(rid)) for rid in ids)
                clauses.append(f'"id" IN ({id_list})')
            if parsed_flt is not None:
                sql_flt = compile_lancedb_filter(parsed_flt)
                if sql_flt:
                    clauses.append(sql_flt)
            where_expr = " AND ".join(f"({c})" for c in clauses)
            table.delete(where_expr)
            after = int(table.count_rows())
            return max(0, before - after)

        # 动态扩展列删除回退：扫描符合条件的 id 后批量原生删除
        all_rows = table.to_arrow().to_pylist()
        id_set = set(ids) if ids is not None else None
        matched_ids = [
            str(r["id"])
            for r in all_rows
            if ((id_set is None) or (str(r["id"]) in id_set))
            and (parsed_flt is None or parsed_flt.matches(restore_metadata(r, skip_keys=_RESERVED_COLS)))
        ]
        if not matched_ids:
            return 0
        id_list = ", ".join(self._escape_sql_str(rid) for rid in matched_ids)
        table.delete(f'"id" IN ({id_list})')
        after = int(table.count_rows())
        return max(0, before - after)

    def get(
        self,
        ids: Sequence[str],
        *,
        collection: str | None = None,
    ) -> list[VectorRecord]:
        if not ids:
            return []
        col_name = self._resolve_collection(collection)
        if not self.has_collection(col_name):
            return []
        table, _, _ = self._get_table_info(col_name)
        if int(table.count_rows()) == 0:
            return []

        id_list = ", ".join(self._escape_sql_str(str(rid)) for rid in ids)
        rows = table.search().where(f'"id" IN ({id_list})').limit(len(ids) + 16).to_list()
        by_id: dict[str, VectorRecord] = {}
        for r in rows:
            rid = str(r.get("id") or "")
            vec_raw = r.get("vector") or []
            vec = vec_raw.tolist() if hasattr(vec_raw, "tolist") else list(vec_raw)
            text = str(r.get("text") or "")
            meta = restore_metadata(r, skip_keys=_RESERVED_COLS)
            by_id[rid] = VectorRecord(id=rid, vector=vec, text=text, metadata=meta)
        return [by_id[rid] for rid in ids if rid in by_id]

    def count(
        self,
        *,
        filters: Any = None,
        collection: str | None = None,
    ) -> int:
        col_name = self._resolve_collection(collection)
        if not self.has_collection(col_name):
            return 0
        table, _, _ = self._get_table_info(col_name)
        parsed_flt = self._parse_filter(filters)
        if parsed_flt is None:
            return int(table.count_rows())

        table_cols = {f.name for f in table.schema}
        if parsed_flt.referenced_fields().issubset(table_cols):
            sql_expr = compile_lancedb_filter(parsed_flt)
            if sql_expr:
                return int(table.count_rows(filter=sql_expr))
        all_rows = table.to_arrow().to_pylist()
        return sum(1 for r in all_rows if parsed_flt.matches(restore_metadata(r, skip_keys=_RESERVED_COLS)))

    def close(self) -> None:
        if not self._closed:
            if self._tmp_dir is not None:
                try:
                    self._tmp_dir.cleanup()
                except Exception:
                    pass
                self._tmp_dir = None
            super().close()


__all__ = ["LanceDBVectorStore"]
