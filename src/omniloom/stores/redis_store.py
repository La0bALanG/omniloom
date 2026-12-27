"""生产级 Redis RediSearch 向量库统一封装（HNSW/FLAT + 自动 Schema + FT.SEARCH 预过滤）。

核心特性：
1. 懒导入 `redis` 与 `redis.commands.search.*`，缺包时抛出清晰的 `OptionalDependencyError`。
2. 同时支持连接字符串 `url`（如 `redis://:pass@127.0.0.1:6379/0`）、标准参数（`host`/`port`/`password`/`db`）
   以及连接池复用与外部客户端注入（`client=...`，便于测试 Mock 与自定义连接池）。
3. 支持 `HNSW` / `FLAT` 向量索引、`TagField` / `NumericField` / `TextField` 显式或自动推断 Schema 定义、
   `compile_redis_filter` 原生 `FT.SEARCH` 预过滤翻译、以及可选 `ttl` 键自动过期治理。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from omniloom.contracts import VectorRecord, VectorSearchHit
from omniloom.errors import CollectionNotFoundError, OptionalDependencyError, VectorStoreError
from omniloom.stores.base import (
    INTERNAL_EXTRA_META_KEY,
    INTERNAL_ID_KEY,
    INTERNAL_TEXT_KEY,
    BaseVectorStore,
    restore_metadata,
    split_scalar_and_extra_metadata,
)
from omniloom.stores.filters import compile_redis_filter
from omniloom.vectors.metrics import MetricType, distance_to_similarity, normalize_metric

RedisIndexAlgorithm = Literal["HNSW", "FLAT"]
_FIXED_REDIS_KEYS: frozenset[str] = frozenset(
    {"id", "embedding", "_omniloom_vec_dist", "payload", INTERNAL_ID_KEY, INTERNAL_TEXT_KEY, INTERNAL_EXTRA_META_KEY}
)


def _import_redis() -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    try:
        import redis
        from redis.commands.search.field import NumericField, TagField, TextField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType
        from redis.commands.search.query import Query
    except ImportError as exc:
        raise OptionalDependencyError("redis", "redis", "Redis RediSearch 向量存储引擎") from exc
    return redis, NumericField, TagField, TextField, VectorField, IndexDefinition, IndexType, Query


def _decode_redis_val(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


class RedisVectorStore(BaseVectorStore):
    """生产级 Redis RediSearch 统一向量库适配器。"""

    engine_name = "redis"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        url: str | None = None,
        host: str = "127.0.0.1",
        port: int = 6379,
        db: int = 0,
        username: str | None = None,
        password: str | None = None,
        ssl: bool = False,
        max_connections: int = 32,
        socket_timeout: float | None = 10.0,
        client: Any | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        index_algorithm: RedisIndexAlgorithm = "HNSW",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 100,
        hnsw_ef_runtime: int = 64,
        key_prefix: str = "omniloom:",
        ttl: int | None = None,
        schema_fields: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        (
            redis_mod,
            NumericField,
            TagField,
            TextField,
            VectorField,
            IndexDefinition,
            IndexType,
            Query,
        ) = _import_redis()
        self._redis_mod = redis_mod
        self._NumericField = NumericField
        self._TagField = TagField
        self._TextField = TextField
        self._VectorField = VectorField
        self._IndexDefinition = IndexDefinition
        self._IndexType = IndexType
        self._Query = Query

        self._owns_client = client is None
        self._pool: Any | None = None
        if client is not None:
            self._client = client
        elif url:
            self._pool = redis_mod.ConnectionPool.from_url(
                url,
                max_connections=int(max_connections),
                socket_timeout=socket_timeout,
                decode_responses=False,
            )
            self._client = redis_mod.Redis(connection_pool=self._pool)
        else:
            self._pool = redis_mod.ConnectionPool(
                host=host,
                port=int(port),
                db=int(db),
                username=username,
                password=password,
                ssl=bool(ssl),
                max_connections=int(max_connections),
                socket_timeout=socket_timeout,
                decode_responses=False,
            )
            self._client = redis_mod.Redis(connection_pool=self._pool)

        algo = str(index_algorithm).strip().upper()
        if algo not in ("HNSW", "FLAT"):
            raise VectorStoreError(f"Redis 索引算法仅支持 HNSW 或 FLAT，收到 '{index_algorithm}'")
        self.index_algorithm: RedisIndexAlgorithm = algo  # type: ignore[assignment]
        self.hnsw_m = int(hnsw_m)
        self.hnsw_ef_construction = int(hnsw_ef_construction)
        self.hnsw_ef_runtime = int(hnsw_ef_runtime)
        self.key_prefix = key_prefix if key_prefix.endswith(":") else f"{key_prefix}:"
        self.ttl = int(ttl) if ttl is not None else None
        self.schema_fields = {k: str(v).strip().lower() for k, v in (schema_fields or {}).items()}

        super().__init__(
            path=None,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
        )
        # 缓存集合维度、度量与已知数值型字段，加速过滤语法编译
        self._collection_configs: dict[str, dict[str, Any]] = {}

    def _index_name(self, col_name: str) -> str:
        return f"idx:{self.key_prefix}{col_name}"

    def _doc_key_prefix(self, col_name: str) -> str:
        return f"{self.key_prefix}{col_name}:"

    def _doc_key(self, col_name: str, record_id: str) -> str:
        return f"{self._doc_key_prefix(col_name)}{record_id}"

    @staticmethod
    def _to_redis_metric(metric: MetricType) -> str:
        return {"cosine": "COSINE", "ip": "IP", "l2": "L2"}[metric]

    def _build_schema_fields(
        self,
        dimension: int,
        metric: MetricType,
        extra_fields: Mapping[str, str] | None = None,
    ) -> tuple[list[Any], set[str]]:
        """构建 RediSearch 混合索引字段列表（TagField / NumericField / TextField / VectorField）。"""
        merged: dict[str, str] = {"doc_id": "tag", **self.schema_fields}
        for k, v in (extra_fields or {}).items():
            merged.setdefault(k, str(v).strip().lower())

        fields: list[Any] = [self._TextField(INTERNAL_TEXT_KEY)]
        numeric_fields: set[str] = set()
        for fname, ftype in sorted(merged.items()):
            if fname in _FIXED_REDIS_KEYS:
                continue
            if ftype == "numeric":
                fields.append(self._NumericField(fname))
                numeric_fields.add(fname)
            elif ftype == "text":
                fields.append(self._TextField(fname))
            else:
                fields.append(self._TagField(fname))

        vec_opts: dict[str, Any] = {
            "TYPE": "FLOAT32",
            "DIM": int(dimension),
            "DISTANCE_METRIC": self._to_redis_metric(metric),
        }
        if self.index_algorithm == "HNSW":
            vec_opts["M"] = self.hnsw_m
            vec_opts["EF_CONSTRUCTION"] = self.hnsw_ef_construction
            vec_opts["EF_RUNTIME"] = self.hnsw_ef_runtime

        fields.append(self._VectorField("embedding", self.index_algorithm, vec_opts))
        return fields, numeric_fields

    def _infer_fields_from_records(self, records: Sequence[VectorRecord]) -> dict[str, str]:
        inferred: dict[str, str] = {}
        for rec in records:
            scalars, _ = split_scalar_and_extra_metadata(rec.metadata)
            for k, v in scalars.items():
                if k in _FIXED_REDIS_KEYS:
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    inferred.setdefault(k, "numeric")
                else:
                    inferred.setdefault(k, "tag")
        return inferred

    def create_collection(
        self,
        name: str | None = None,
        dimension: int | None = None,
        *,
        metric: str | None = None,
        recreate: bool = False,
        schema_fields: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        col_name = self._resolve_collection(name)
        target_dim = dimension if dimension is not None else self.dimension
        if target_dim is None or int(target_dim) <= 0:
            raise VectorStoreError("创建 Redis RediSearch 索引必须提供正整数 dimension")
        target_dim = int(target_dim)
        target_metric = normalize_metric(metric if metric is not None else self.metric)

        if self.has_collection(col_name):
            if not recreate:
                existing = self._collection_configs.get(col_name)
                if existing and existing.get("dimension"):
                    self._validate_dimension(target_dim, int(existing["dimension"]), context=f"索引 '{col_name}'")
                return
            self.drop_collection(col_name)

        fields, numeric_fields = self._build_schema_fields(target_dim, target_metric, extra_fields=schema_fields)
        definition = self._IndexDefinition(
            prefix=[self._doc_key_prefix(col_name)],
            index_type=self._IndexType.HASH,
        )
        self._client.ft(self._index_name(col_name)).create_index(fields=fields, definition=definition)
        self._collection_configs[col_name] = {
            "dimension": target_dim,
            "metric": target_metric,
            "numeric_fields": numeric_fields,
        }
        if col_name == self.collection_name:
            self.dimension = target_dim
            self.metric = target_metric

    def has_collection(self, name: str | None = None) -> bool:
        col_name = self._resolve_collection(name)
        try:
            self._client.ft(self._index_name(col_name)).info()
            return True
        except Exception:
            return False

    def drop_collection(self, name: str | None = None) -> None:
        col_name = self._resolve_collection(name)
        self._collection_configs.pop(col_name, None)
        if self.has_collection(col_name):
            try:
                self._client.ft(self._index_name(col_name)).dropindex(delete_documents=True)
            except Exception:
                pass

    def list_collections(self) -> list[str]:
        idx_prefix = f"idx:{self.key_prefix}"
        try:
            raw_list = self._client.execute_command("FT._LIST")
        except Exception:
            return sorted(self._collection_configs.keys())
        names: list[str] = []
        for item in raw_list or []:
            decoded = str(_decode_redis_val(item))
            if decoded.startswith(idx_prefix):
                names.append(decoded[len(idx_prefix) :])
        return sorted(set(names))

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
            inferred_fields = self._infer_fields_from_records(records)
            self.create_collection(
                col_name,
                dimension=self.dimension or inferred_dim,
                metric=self.metric,
                schema_fields=inferred_fields,
            )

        cfg = self._collection_configs.get(col_name) or {"dimension": self.dimension or inferred_dim, "metric": self.metric}
        expected_dim = int(cfg["dimension"])
        total_written = 0

        for batch in self._iter_batches(records, batch_size):
            mat = self._prepare_record_matrix(batch, expected_dim=expected_dim, normalize_for_cosine=False)
            pipe = self._client.pipeline(transaction=False)
            for idx, rec in enumerate(batch):
                scalars, extras = split_scalar_and_extra_metadata(rec.metadata)
                mapping: dict[str, Any] = {
                    INTERNAL_ID_KEY: rec.id,
                    INTERNAL_TEXT_KEY: rec.text,
                    "embedding": mat[idx].astype(np.float32).tobytes(),
                }
                # 完整保留原始类型化的 metadata JSON，确保回读时 int/float/bool 类型无损还原
                full_meta = dict(rec.metadata or {})
                mapping[INTERNAL_EXTRA_META_KEY] = json.dumps(full_meta, ensure_ascii=False)
                for k, v in scalars.items():
                    if k in _FIXED_REDIS_KEYS:
                        continue
                    if isinstance(v, bool):
                        mapping[k] = "true" if v else "false"
                    else:
                        mapping[k] = v

                key = self._doc_key(col_name, rec.id)
                pipe.hset(key, mapping=mapping)
                if self.ttl is not None and self.ttl > 0:
                    pipe.expire(key, self.ttl)
            pipe.execute()
            total_written += len(batch)
        return total_written

    @staticmethod
    def _convert_distance(dist: float, metric: MetricType) -> float:
        if metric == "cosine":
            return float(distance_to_similarity(dist, metric="cosine", cosine_is_distance=True))
        if metric == "ip":
            return float(distance_to_similarity(dist, metric="ip", ip_is_distance=True))
        return float(distance_to_similarity(dist, metric="l2", squared_l2=True))

    def _extract_doc_fields(self, doc: Any) -> dict[str, Any]:
        if isinstance(doc, Mapping):
            return {str(_decode_redis_val(k)): _decode_redis_val(v) for k, v in doc.items()}
        data: dict[str, Any] = {}
        for k, v in vars(doc).items():
            if k.startswith("_") and not k.startswith("_omniloom_"):
                continue
            data[str(k)] = _decode_redis_val(v)
        return data

    @staticmethod
    def _restore_redis_metadata(fields: Mapping[str, Any]) -> dict[str, Any]:
        """优先从类型化 JSON 快照还原原始 Python 类型（int/float/bool/list/dict），缺失时回退 Hash 标量字段。"""
        base = restore_metadata(fields, skip_keys=_FIXED_REDIS_KEYS)
        extra_raw = fields.get(INTERNAL_EXTRA_META_KEY)
        if isinstance(extra_raw, str) and extra_raw:
            try:
                typed_meta = json.loads(extra_raw)
                if isinstance(typed_meta, dict):
                    base.update(typed_meta)
            except Exception:
                pass
        return base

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
        if not self.has_collection(col_name):
            raise CollectionNotFoundError(f"Redis RediSearch 索引 '{col_name}' 不存在")

        cfg = self._collection_configs.get(col_name) or {}
        expected_dim = cfg.get("dimension") or self.dimension
        metric: MetricType = normalize_metric(cfg.get("metric", self.metric))
        numeric_fields: set[str] = set(cfg.get("numeric_fields") or set())

        q_vec = self._prepare_vector(query_vector, expected_dim=expected_dim, normalize_for_cosine=False)
        parsed_flt = self._parse_filter(filters)
        flt_prefix = compile_redis_filter(parsed_flt, numeric_fields=numeric_fields)

        query_str = f"{flt_prefix}=>[KNN {int(top_k)} @embedding $vec AS _omniloom_vec_dist]"
        q_obj = (
            self._Query(query_str)
            .sort_by("_omniloom_vec_dist")
            .paging(0, int(top_k))
            .dialect(2)
        )
        res = self._client.ft(self._index_name(col_name)).search(
            q_obj,
            query_params={"vec": q_vec.astype(np.float32).tobytes()},
        )

        prefix = self._doc_key_prefix(col_name)
        hits: list[VectorSearchHit] = []
        for doc in getattr(res, "docs", []) or []:
            fields = self._extract_doc_fields(doc)
            raw_key = str(fields.get("id") or "")
            orig_id = str(fields.get(INTERNAL_ID_KEY) or (raw_key[len(prefix) :] if raw_key.startswith(prefix) else raw_key))
            text = str(fields.get(INTERNAL_TEXT_KEY) or "")
            meta = self._restore_redis_metadata(fields)
            raw_dist = float(fields.get("_omniloom_vec_dist", 0.0))
            score = self._convert_distance(raw_dist, metric)
            hits.append(VectorSearchHit(id=orig_id, score=score, text=text, metadata=meta))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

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
        cfg = self._collection_configs.get(col_name) or {}
        numeric_fields: set[str] = set(cfg.get("numeric_fields") or set())

        if ids is not None and parsed_flt is None:
            if not ids:
                return 0
            keys = [self._doc_key(col_name, rid) for rid in ids]
            return int(self._client.delete(*keys))

        if ids is not None and parsed_flt is not None:
            if not ids:
                return 0
            matched_keys: list[str] = []
            for rid in ids:
                key = self._doc_key(col_name, rid)
                raw_hash = self._client.hgetall(key)
                if not raw_hash:
                    continue
                decoded = {str(_decode_redis_val(k)): _decode_redis_val(v) for k, v in raw_hash.items() if _decode_redis_val(k) != "embedding"}
                if parsed_flt.matches(self._restore_redis_metadata(decoded)):
                    matched_keys.append(key)
            return int(self._client.delete(*matched_keys)) if matched_keys else 0

        flt_expr = compile_redis_filter(parsed_flt, numeric_fields=numeric_fields)
        q_obj = self._Query(flt_expr).no_content().paging(0, 10000).dialect(2)
        res = self._client.ft(self._index_name(col_name)).search(q_obj)
        keys = [str(_decode_redis_val(getattr(doc, "id", ""))) for doc in (getattr(res, "docs", []) or [])]
        keys = [k for k in keys if k]
        return int(self._client.delete(*keys)) if keys else 0

    def get(
        self,
        ids: Sequence[str],
        *,
        collection: str | None = None,
    ) -> list[VectorRecord]:
        if not ids:
            return []
        col_name = self._resolve_collection(collection)
        out: list[VectorRecord] = []
        for rid in ids:
            key = self._doc_key(col_name, rid)
            raw_hash = self._client.hgetall(key)
            if not raw_hash:
                continue
            decoded: dict[str, Any] = {}
            vec_bytes: bytes | None = None
            for k_raw, v_raw in raw_hash.items():
                k = str(_decode_redis_val(k_raw))
                if k == "embedding":
                    vec_bytes = v_raw if isinstance(v_raw, (bytes, bytearray)) else None
                else:
                    decoded[k] = _decode_redis_val(v_raw)
            vec = np.frombuffer(vec_bytes, dtype=np.float32).tolist() if vec_bytes else []
            orig_id = str(decoded.get(INTERNAL_ID_KEY) or rid)
            text = str(decoded.get(INTERNAL_TEXT_KEY) or "")
            meta = self._restore_redis_metadata(decoded)
            out.append(VectorRecord(id=orig_id, vector=vec, text=text, metadata=meta))
        return out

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
            info = self._client.ft(self._index_name(col_name)).info()
            raw = info.get(b"num_docs", info.get("num_docs", 0))
            return int(raw)
        cfg = self._collection_configs.get(col_name) or {}
        numeric_fields: set[str] = set(cfg.get("numeric_fields") or set())
        flt_expr = compile_redis_filter(parsed_flt, numeric_fields=numeric_fields)
        q_obj = self._Query(flt_expr).no_content().paging(0, 0).dialect(2)
        res = self._client.ft(self._index_name(col_name)).search(q_obj)
        return int(getattr(res, "total", 0))

    def health_check(self) -> dict[str, Any]:
        try:
            pong = bool(self._client.ping())
            return {
                "status": "ok" if pong else "error",
                "engine": self.engine_name,
                "collection": self.collection_name,
                "ping": pong,
                "closed": self._closed,
            }
        except Exception as exc:
            return {
                "status": "error",
                "engine": self.engine_name,
                "collection": self.collection_name,
                "error": str(exc),
                "closed": self._closed,
            }

    def close(self) -> None:
        if not self._closed:
            if self._owns_client:
                try:
                    self._client.close()
                except Exception:
                    pass
                if self._pool is not None:
                    try:
                        self._pool.disconnect()
                    except Exception:
                        pass
            super().close()


__all__ = ["RedisIndexAlgorithm", "RedisVectorStore"]
