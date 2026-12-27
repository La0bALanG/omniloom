"""生产级 Qdrant 向量库统一封装（Local 持久化 / 远端集群 + UUID5 主键映射 + 1-bit BQ）。

核心特性：
1. 无缝支持本地目录持久化模式（`path=...`，经 POSIX 安全卷检测保护）、纯内存模式（`path=None, url=None`）
   与远端 Qdrant 分布式集群模式（`url=...`, `api_key=...`, `prefer_grpc=...`）。
2. 自动将任意业务字符串 ID 确定性映射为 UUID5（避免 Qdrant 仅允许 int/UUID 主键的限制），并在查询/回查时
   无损还原原始业务 ID、原文与嵌套元数据。
3. 使用现代 `query_points()` API（兼容 qdrant-client >= 1.12），支持 `models.Filter` 原生预过滤、
   远端 Payload 索引自动创建与可选 1-bit BinaryQuantization 配置。
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.contracts import VectorRecord, VectorSearchHit
from omniloom.errors import CollectionNotFoundError, OptionalDependencyError, VectorStoreError
from omniloom.stores.base import (
    INTERNAL_EXTRA_META_KEY,
    INTERNAL_ID_KEY,
    INTERNAL_TEXT_KEY,
    BaseVectorStore,
    resolve_posix_db_dir,
    restore_metadata,
    split_scalar_and_extra_metadata,
)
from omniloom.stores.filters import compile_qdrant_filter
from omniloom.vectors.metrics import MetricType, distance_to_similarity, normalize_metric

# 固定 OmniLoom UUID5 命名空间，确保跨进程、跨重启对同一业务 ID 映射出严格一致的 Qdrant 点 ID
_OMNILOOM_UUID_NS = uuid.UUID("7c9e6679-7425-40de-944b-e07fc1f90ae7")


def _import_qdrant() -> tuple[Any, Any]:
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise OptionalDependencyError("qdrant-client", "qdrant", "Qdrant 向量存储引擎") from exc
    return QdrantClient, models


def _to_qdrant_point_id(record_id: str) -> str:
    """将任意业务字符串 ID 确定性转换为 Qdrant 兼容的 UUID5 字符串。"""
    return str(uuid.uuid5(_OMNILOOM_UUID_NS, record_id))


class QdrantVectorStore(BaseVectorStore):
    """生产级 Qdrant 统一向量库适配器（嵌入式 Local + 远端集群双模式）。"""

    engine_name = "qdrant"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 100,
        enable_binary_quantization: bool = False,
        bq_always_ram: bool = True,
        payload_indexes: Mapping[str, str] | None = None,
        prefer_grpc: bool = False,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        QdrantClient, models = _import_qdrant()
        self._models = models
        self._is_remote = bool(url)
        self._url = url
        self.hnsw_m = int(hnsw_m)
        self.hnsw_ef_construct = int(hnsw_ef_construct)
        self.enable_binary_quantization = bool(enable_binary_quantization)
        self.bq_always_ram = bool(bq_always_ram)
        self.payload_indexes = dict(payload_indexes or {})

        resolved_path: Path | None = None
        if url:
            client_kwargs: dict[str, Any] = {"url": url, "prefer_grpc": prefer_grpc}
            if api_key:
                client_kwargs["api_key"] = api_key
            if timeout is not None:
                client_kwargs["timeout"] = float(timeout)
            self._client = QdrantClient(**client_kwargs)
        elif path is not None:
            resolved_path, _ = resolve_posix_db_dir(path, subname="qdrant")
            self._client = QdrantClient(path=str(resolved_path))
        else:
            self._client = QdrantClient(location=":memory:")

        super().__init__(
            path=resolved_path,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
        )
        self._collection_meta_cache: dict[str, tuple[int, MetricType]] = {}

    def _to_qdrant_distance(self, metric: MetricType) -> Any:
        m = self._models.Distance
        if metric == "cosine":
            return m.COSINE
        if metric == "ip":
            return m.DOT
        return m.EUCLID

    def _from_qdrant_distance(self, distance: Any) -> MetricType:
        val = str(distance).lower()
        if "dot" in val:
            return "ip"
        if "euclid" in val:
            return "l2"
        return "cosine"

    def _get_collection_info(self, col_name: str) -> tuple[int, MetricType]:
        if col_name in self._collection_meta_cache:
            return self._collection_meta_cache[col_name]
        if not self.has_collection(col_name):
            raise CollectionNotFoundError(f"Qdrant 集合 '{col_name}' 不存在")
        info = self._client.get_collection(collection_name=col_name)
        vec_cfg = info.config.params.vectors
        dim = int(vec_cfg.size)
        metric = self._from_qdrant_distance(vec_cfg.distance)
        self._collection_meta_cache[col_name] = (dim, metric)
        return dim, metric

    def _ensure_payload_indexes(self, col_name: str, indexes: Mapping[str, str]) -> None:
        """在远端 Qdrant 服务上创建标量 Payload 索引（本地模式自动跳过）。"""
        if not self._is_remote:
            return
        models = self._models
        schema_map = {
            "keyword": models.PayloadSchemaType.KEYWORD,
            "integer": models.PayloadSchemaType.INTEGER,
            "float": models.PayloadSchemaType.FLOAT,
            "bool": models.PayloadSchemaType.BOOL,
            "text": models.PayloadSchemaType.TEXT,
        }
        all_indexes = {"doc_id": "keyword", **indexes}
        for field_name, schema_name in all_indexes.items():
            schema_type = schema_map.get(str(schema_name).lower(), models.PayloadSchemaType.KEYWORD)
            try:
                self._client.create_payload_index(
                    collection_name=col_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
            except Exception:
                pass

    def create_collection(
        self,
        name: str | None = None,
        dimension: int | None = None,
        *,
        metric: str | None = None,
        recreate: bool = False,
        enable_binary_quantization: bool | None = None,
        payload_indexes: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        col_name = self._resolve_collection(name)
        target_dim = dimension if dimension is not None else self.dimension
        if target_dim is None or int(target_dim) <= 0:
            raise VectorStoreError("创建 Qdrant 集合必须提供正整数 dimension")
        target_dim = int(target_dim)
        target_metric = normalize_metric(metric if metric is not None else self.metric)

        if self.has_collection(col_name):
            if not recreate:
                existing_dim, _ = self._get_collection_info(col_name)
                self._validate_dimension(target_dim, existing_dim, context=f"集合 '{col_name}'")
                return
            self.drop_collection(col_name)

        models = self._models
        use_bq = self.enable_binary_quantization if enable_binary_quantization is None else bool(enable_binary_quantization)
        quant_cfg = (
            models.BinaryQuantization(
                binary=models.BinaryQuantizationConfig(always_ram=self.bq_always_ram)
            )
            if use_bq
            else None
        )
        self._client.create_collection(
            collection_name=col_name,
            vectors_config=models.VectorParams(
                size=target_dim,
                distance=self._to_qdrant_distance(target_metric),
            ),
            hnsw_config=models.HnswConfigDiff(
                m=int(kwargs.get("hnsw_m", self.hnsw_m)),
                ef_construct=int(kwargs.get("hnsw_ef_construct", self.hnsw_ef_construct)),
            ),
            quantization_config=quant_cfg,
        )
        self._collection_meta_cache[col_name] = (target_dim, target_metric)
        if col_name == self.collection_name:
            self.dimension = target_dim
            self.metric = target_metric
        merged_indexes = {**self.payload_indexes, **(payload_indexes or {})}
        self._ensure_payload_indexes(col_name, merged_indexes)

    def has_collection(self, name: str | None = None) -> bool:
        col_name = self._resolve_collection(name)
        return bool(self._client.collection_exists(collection_name=col_name))

    def drop_collection(self, name: str | None = None) -> None:
        col_name = self._resolve_collection(name)
        self._collection_meta_cache.pop(col_name, None)
        if self.has_collection(col_name):
            self._client.delete_collection(collection_name=col_name)

    def list_collections(self) -> list[str]:
        resp = self._client.get_collections()
        return sorted(c.name for c in resp.collections)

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
        models = self._models
        total_written = 0

        for batch in self._iter_batches(records, batch_size):
            mat = self._prepare_record_matrix(batch, expected_dim=dim, normalize_for_cosine=False)
            points = []
            for idx, rec in enumerate(batch):
                scalars, extras = split_scalar_and_extra_metadata(rec.metadata)
                payload: dict[str, Any] = {
                    **scalars,
                    INTERNAL_ID_KEY: rec.id,
                    INTERNAL_TEXT_KEY: rec.text,
                }
                if extras:
                    payload[INTERNAL_EXTRA_META_KEY] = json.dumps(extras, ensure_ascii=False)
                points.append(
                    models.PointStruct(
                        id=_to_qdrant_point_id(rec.id),
                        vector=mat[idx].tolist(),
                        payload=payload,
                    )
                )
            self._client.upsert(collection_name=col_name, points=points, wait=True)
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
        q_filter = compile_qdrant_filter(self._parse_filter(filters))

        res = self._client.query_points(
            collection_name=col_name,
            query=q_vec.tolist(),
            query_filter=q_filter,
            limit=int(top_k),
            with_payload=True,
        )
        hits: list[VectorSearchHit] = []
        for pt in res.points:
            payload = dict(pt.payload or {})
            orig_id = str(payload.get(INTERNAL_ID_KEY) or pt.id)
            text = str(payload.get(INTERNAL_TEXT_KEY) or "")
            meta = restore_metadata(payload)
            if metric == "l2":
                # Qdrant EUCLID 返回非平方欧氏距离（越小越近），映射为 (0, 1] 相似度
                score = float(distance_to_similarity(float(pt.score), metric="l2", squared_l2=False))
            else:
                score = float(pt.score)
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

        models = self._models
        parsed_flt = self._parse_filter(filters, doc_id=doc_id)

        if ids is not None and parsed_flt is None:
            if not ids:
                return 0
            uuids = [_to_qdrant_point_id(rid) for rid in ids]
            existing = self._client.retrieve(collection_name=col_name, ids=uuids, with_payload=False, with_vectors=False)
            if not existing:
                return 0
            self._client.delete(
                collection_name=col_name,
                points_selector=models.PointIdsList(points=[pt.id for pt in existing]),
                wait=True,
            )
            return len(existing)

        if ids is not None and parsed_flt is not None:
            if not ids:
                return 0
            uuids = [_to_qdrant_point_id(rid) for rid in ids]
            existing = self._client.retrieve(collection_name=col_name, ids=uuids, with_payload=True, with_vectors=False)
            matched_pt_ids = [
                pt.id for pt in existing if parsed_flt.matches(restore_metadata(dict(pt.payload or {})))
            ]
            if not matched_pt_ids:
                return 0
            self._client.delete(
                collection_name=col_name,
                points_selector=models.PointIdsList(points=matched_pt_ids),
                wait=True,
            )
            return len(matched_pt_ids)

        q_filter = compile_qdrant_filter(parsed_flt)
        before_match = self._client.count(collection_name=col_name, count_filter=q_filter, exact=True).count
        if before_match == 0:
            return 0
        self._client.delete(
            collection_name=col_name,
            points_selector=models.FilterSelector(filter=q_filter),
            wait=True,
        )
        return int(before_match)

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
        uuids = [_to_qdrant_point_id(rid) for rid in ids]
        points = self._client.retrieve(
            collection_name=col_name,
            ids=uuids,
            with_payload=True,
            with_vectors=True,
        )
        by_orig_id: dict[str, VectorRecord] = {}
        for pt in points:
            payload = dict(pt.payload or {})
            orig_id = str(payload.get(INTERNAL_ID_KEY) or pt.id)
            text = str(payload.get(INTERNAL_TEXT_KEY) or "")
            meta = restore_metadata(payload)
            vec = pt.vector if isinstance(pt.vector, list) else list(pt.vector or [])
            by_orig_id[orig_id] = VectorRecord(id=orig_id, vector=vec, text=text, metadata=meta)
        return [by_orig_id[rid] for rid in ids if rid in by_orig_id]

    def count(
        self,
        *,
        filters: Any = None,
        collection: str | None = None,
    ) -> int:
        col_name = self._resolve_collection(collection)
        if not self.has_collection(col_name):
            return 0
        q_filter = compile_qdrant_filter(self._parse_filter(filters))
        return int(self._client.count(collection_name=col_name, count_filter=q_filter, exact=True).count)

    def close(self) -> None:
        if not self._closed:
            try:
                self._client.close()
            except Exception:
                pass
            super().close()


__all__ = ["QdrantVectorStore"]
