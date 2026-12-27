"""生产级 Milvus 向量库统一封装（Milvus Lite 本地单文件 + 远端分布式集群）。

核心特性：
1. 基于官方现代统一 `MilvusClient`：本地 `path` 自动落盘为 Milvus Lite `.db` 文件，上线迁移至
   Milvus Standalone / 分布式集群只需传入 `uri="http://host:19530"` 与 `token`，业务代码零修改。
2. 显式主 Schema（VARCHAR 业务字符串主键 + FLOAT_VECTOR + VARCHAR 正文）配合 `enable_dynamic_field=True`
   动态 JSON 元数据字段，天然支持任意业务标量字段的原生布尔表达式预过滤（`compile_milvus_filter`）。
3. 统一三大度量语义（COSINE / IP / L2 -> 统一相似度降序），并处理 Milvus Lite 删除返回与计数刷新细节。
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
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
from omniloom.stores.filters import compile_milvus_filter
from omniloom.vectors.metrics import MetricType, distance_to_similarity, normalize_metric

_FIXED_FIELDS: frozenset[str] = frozenset({"id", "vector", "text"})


def _import_milvus() -> tuple[Any, Any]:
    try:
        from pymilvus import DataType, MilvusClient
    except ImportError as exc:
        raise OptionalDependencyError("pymilvus", "milvus", "Milvus / Milvus Lite 向量存储引擎") from exc
    return MilvusClient, DataType


class MilvusVectorStore(BaseVectorStore):
    """生产级 Milvus / Milvus Lite 统一向量库适配器。"""

    engine_name = "milvus"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        uri: str | None = None,
        token: str | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        index_type: str = "AUTOINDEX",
        max_id_length: int = 256,
        max_text_length: int = 65535,
        **kwargs: Any,
    ) -> None:
        MilvusClient, DataType = _import_milvus()
        self._data_type = DataType
        self.index_type = index_type
        self.max_id_length = int(max_id_length)
        self.max_text_length = int(max_text_length)
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._is_remote = False

        db_path: Path | None = None
        if uri:
            self._uri = str(uri)
            self._is_remote = self._uri.startswith(("http://", "https://", "tcp://"))
            client_kwargs: dict[str, Any] = {"uri": self._uri}
            if token:
                client_kwargs["token"] = token
            self._client = MilvusClient(**client_kwargs)
        elif path is not None:
            raw_path = Path(path).expanduser()
            if raw_path.suffix == ".db":
                parent_dir, _ = resolve_posix_db_dir(raw_path.parent, subname="milvus")
                db_path = parent_dir / raw_path.name
            else:
                resolved_dir, _ = resolve_posix_db_dir(raw_path, subname="milvus")
                db_path = resolved_dir / "milvus_lite.db"
            self._uri = str(db_path)
            self._client = MilvusClient(uri=self._uri)
        else:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="omniloom_milvus_")
            db_path = Path(self._tmp_dir.name) / "milvus_lite.db"
            self._uri = str(db_path)
            self._client = MilvusClient(uri=self._uri)

        super().__init__(
            path=db_path,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
        )
        self._collection_meta_cache: dict[str, tuple[int, MetricType]] = {}

    @staticmethod
    def _to_milvus_metric(metric: MetricType) -> str:
        return {"cosine": "COSINE", "ip": "IP", "l2": "L2"}[metric]

    @staticmethod
    def _from_milvus_metric(metric_type: str) -> MetricType:
        key = str(metric_type or "COSINE").strip().upper()
        if key == "IP":
            return "ip"
        if key == "L2":
            return "l2"
        return "cosine"

    def _get_collection_info(self, col_name: str) -> tuple[int, MetricType]:
        if col_name in self._collection_meta_cache:
            return self._collection_meta_cache[col_name]
        if not self.has_collection(col_name):
            raise CollectionNotFoundError(f"Milvus 集合 '{col_name}' 不存在")

        desc = self._client.describe_collection(collection_name=col_name)
        dim = self.dimension or 0
        for field in desc.get("fields", []):
            if field.get("name") == "vector":
                params = field.get("params") or {}
                if "dim" in params:
                    dim = int(params["dim"])
                break

        metric: MetricType = self.metric
        try:
            idx_desc = self._client.describe_index(collection_name=col_name, index_name="vector")
            if isinstance(idx_desc, dict) and idx_desc.get("metric_type"):
                metric = self._from_milvus_metric(str(idx_desc["metric_type"]))
        except Exception:
            pass

        self._collection_meta_cache[col_name] = (dim, metric)
        return dim, metric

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
            raise VectorStoreError("创建 Milvus 集合必须提供正整数 dimension")
        target_dim = int(target_dim)
        target_metric = normalize_metric(metric if metric is not None else self.metric)

        if self.has_collection(col_name):
            if not recreate:
                existing_dim, _ = self._get_collection_info(col_name)
                self._validate_dimension(target_dim, existing_dim, context=f"集合 '{col_name}'")
                return
            self.drop_collection(col_name)

        dt = self._data_type
        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field(field_name="id", datatype=dt.VARCHAR, is_primary=True, max_length=self.max_id_length)
        schema.add_field(field_name="vector", datatype=dt.FLOAT_VECTOR, dim=target_dim)
        schema.add_field(field_name="text", datatype=dt.VARCHAR, max_length=self.max_text_length)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type=str(kwargs.get("index_type", self.index_type)),
            metric_type=self._to_milvus_metric(target_metric),
        )
        self._client.create_collection(
            collection_name=col_name,
            schema=schema,
            index_params=index_params,
        )
        self._collection_meta_cache[col_name] = (target_dim, target_metric)
        if col_name == self.collection_name:
            self.dimension = target_dim
            self.metric = target_metric

    def has_collection(self, name: str | None = None) -> bool:
        col_name = self._resolve_collection(name)
        return bool(self._client.has_collection(collection_name=col_name))

    def drop_collection(self, name: str | None = None) -> None:
        col_name = self._resolve_collection(name)
        self._collection_meta_cache.pop(col_name, None)
        if self.has_collection(col_name):
            self._client.drop_collection(collection_name=col_name)

    def list_collections(self) -> list[str]:
        return sorted(str(c) for c in self._client.list_collections())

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
        if not self.has_collection(col_name):
            inferred_dim = int(np.asarray(records[0].vector).reshape(-1).shape[0])
            self.create_collection(col_name, dimension=self.dimension or inferred_dim, metric=self.metric)

        dim, _ = self._get_collection_info(col_name)
        total_written = 0

        for batch in self._iter_batches(records, batch_size):
            mat = self._prepare_record_matrix(batch, expected_dim=dim, normalize_for_cosine=False)
            rows: list[dict[str, Any]] = []
            for idx, rec in enumerate(batch):
                if len(rec.id.encode("utf-8")) > self.max_id_length:
                    raise VectorStoreError(f"Milvus 主键 id 超过最大字节长度 {self.max_id_length}：{rec.id[:32]}...")
                scalars, extras = split_scalar_and_extra_metadata(rec.metadata)
                # 防止元数据中的保留字段覆盖固定列
                for reserved in _FIXED_FIELDS:
                    if reserved in scalars:
                        extras[reserved] = scalars.pop(reserved)
                row: dict[str, Any] = {
                    **scalars,
                    "id": rec.id,
                    "vector": mat[idx].tolist(),
                    "text": rec.text[: self.max_text_length // 3] if len(rec.text.encode("utf-8")) > self.max_text_length else rec.text,
                }
                if extras:
                    row[INTERNAL_EXTRA_META_KEY] = json.dumps(extras, ensure_ascii=False)
                rows.append(row)
            self._client.upsert(collection_name=col_name, data=rows)
            total_written += len(batch)
        return total_written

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
        dim, metric = self._get_collection_info(col_name)
        q_vec = self._prepare_vector(query_vector, expected_dim=dim, normalize_for_cosine=False)
        filter_expr = compile_milvus_filter(self._parse_filter(filters))

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            raw_res = self._client.search(
                collection_name=col_name,
                data=[q_vec.tolist()],
                limit=int(top_k),
                filter=filter_expr,
                output_fields=["*"],
            )
        items = raw_res[0] if raw_res else []
        hits: list[VectorSearchHit] = []
        for item in items:
            entity = dict(item.get("entity") or {})
            rid = str(item.get("id") or entity.get("id") or "")
            text = str(entity.get("text") or "")
            meta = restore_metadata(entity, skip_keys=_FIXED_FIELDS)
            raw_dist = float(item.get("distance", 0.0))
            if metric == "l2":
                # Milvus L2 返回平方欧氏距离，统一换算为 (0, 1] 相似度
                score = float(distance_to_similarity(raw_dist, metric="l2", squared_l2=True))
            else:
                score = raw_dist
            hits.append(VectorSearchHit(id=rid, score=score, text=text, metadata=meta))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    @staticmethod
    def _extract_delete_count(res: Any) -> int:
        if isinstance(res, dict):
            return int(res.get("delete_count", 0))
        if isinstance(res, (list, tuple, set)):
            return len(res)
        return 0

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

        parsed_flt = self._parse_filter(filters, doc_id=doc_id)

        if ids is not None and parsed_flt is None:
            if not ids:
                return 0
            # 先查询实际存在的主键，确保删除返回计数严格准确
            existing = self._client.get(collection_name=col_name, ids=list(ids), output_fields=["id"])
            exist_ids = [str(row["id"]) for row in existing]
            if not exist_ids:
                return 0
            res = self._client.delete(collection_name=col_name, ids=exist_ids)
            cnt = self._extract_delete_count(res)
            return cnt if cnt > 0 else len(exist_ids)

        if ids is not None and parsed_flt is not None:
            if not ids:
                return 0
            existing = self._client.get(collection_name=col_name, ids=list(ids), output_fields=["*"])
            matched_ids = [
                str(row["id"])
                for row in existing
                if parsed_flt.matches(restore_metadata(dict(row), skip_keys=_FIXED_FIELDS))
            ]
            if not matched_ids:
                return 0
            res = self._client.delete(collection_name=col_name, ids=matched_ids)
            cnt = self._extract_delete_count(res)
            return cnt if cnt > 0 else len(matched_ids)

        expr = compile_milvus_filter(parsed_flt)
        matched = self._client.query(collection_name=col_name, filter=expr, output_fields=["id"])
        if not matched:
            return 0
        res = self._client.delete(collection_name=col_name, filter=expr)
        cnt = self._extract_delete_count(res)
        return cnt if cnt > 0 else len(matched)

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
        rows = self._client.get(collection_name=col_name, ids=list(ids), output_fields=["*"])
        by_id: dict[str, VectorRecord] = {}
        for row in rows:
            rec_dict = dict(row)
            rid = str(rec_dict.get("id") or "")
            vec = list(rec_dict.get("vector") or [])
            text = str(rec_dict.get("text") or "")
            meta = restore_metadata(rec_dict, skip_keys=_FIXED_FIELDS)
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
        parsed_flt = self._parse_filter(filters)
        if parsed_flt is None:
            # 在 Milvus Lite 中优先用精确标量计数避免删除后的 stats 延迟；若大集合超限回退 stats
            if not self._is_remote:
                try:
                    rows = self._client.query(collection_name=col_name, filter='id != ""', output_fields=["id"], limit=16384)
                    if len(rows) < 16384:
                        return len(rows)
                except Exception:
                    pass
            stats = self._client.get_collection_stats(collection_name=col_name)
            return int(stats.get("row_count", 0))

        expr = compile_milvus_filter(parsed_flt)
        rows = self._client.query(collection_name=col_name, filter=expr, output_fields=["id"], limit=16384)
        return len(rows)

    def close(self) -> None:
        if not self._closed:
            try:
                self._client.close()
            except Exception:
                pass
            if self._tmp_dir is not None:
                try:
                    self._tmp_dir.cleanup()
                except Exception:
                    pass
                self._tmp_dir = None
            super().close()


__all__ = ["MilvusVectorStore"]
