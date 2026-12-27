"""生产级 ChromaDB 向量库统一封装（PersistentClient 嵌入式 + HttpClient 远端服务）。

核心特性：
1. 同时支持本地目录持久化（`PersistentClient`，经 POSIX 原子卷检测保护）、纯内存模式（`EphemeralClient`）
   与远端 HTTP 服务模式（`HttpClient(host, port, ssl, headers)`）。
2. 自动持久化集合的 `omniloom:dimension` 与 `omniloom:metric` 元数据，冷重启后自动恢复并强制维度校验。
3. 支持原生 `where` 复合预过滤（通过德摩根定律支持 `$not`）及 Chroma 特色 `where_document` 全文子串过滤。
4. 统一距离到相似度换算：`cosine -> 1 - d`、`ip -> 1 - d`、`l2 -> 1 / (1 + sqrt(d))`，确保跨引擎分值严格一致。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.contracts import VectorRecord, VectorSearchHit
from omniloom.errors import CollectionNotFoundError, OptionalDependencyError, VectorStoreError
from omniloom.stores.base import (
    INTERNAL_EXTRA_META_KEY,
    INTERNAL_PLACEHOLDER_KEY,
    BaseVectorStore,
    resolve_posix_db_dir,
    restore_metadata,
    split_scalar_and_extra_metadata,
)
from omniloom.stores.filters import compile_chroma_filter
from omniloom.vectors.metrics import MetricType, distance_to_similarity, normalize_metric


def _import_chromadb() -> Any:
    try:
        import chromadb
    except ImportError as exc:
        raise OptionalDependencyError("chromadb", "chroma", "ChromaDB 向量存储引擎") from exc
    return chromadb


class ChromaVectorStore(BaseVectorStore):
    """生产级 ChromaDB 统一向量库适配器（PersistentClient + HttpClient + EphemeralClient）。"""

    engine_name = "chroma"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        host: str | None = None,
        port: int = 8000,
        ssl: bool = False,
        headers: Mapping[str, str] | None = None,
        tenant: str = "default_tenant",
        database: str = "default_database",
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        **kwargs: Any,
    ) -> None:
        chromadb = _import_chromadb()
        self._chromadb = chromadb
        self._is_remote = bool(host)

        resolved_path: Path | None = None
        if host:
            self._client = chromadb.HttpClient(
                host=host,
                port=int(port),
                ssl=bool(ssl),
                headers=dict(headers or {}),
                tenant=tenant,
                database=database,
            )
        elif path is not None:
            resolved_path, _ = resolve_posix_db_dir(path, subname="chroma")
            self._client = chromadb.PersistentClient(path=str(resolved_path))
        else:
            self._client = chromadb.EphemeralClient()

        super().__init__(
            path=resolved_path,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
        )
        self._dim_cache: dict[str, int] = {}
        self._metric_cache: dict[str, MetricType] = {}

    @staticmethod
    def _collection_name_of(col_obj: Any) -> str:
        return str(col_obj.name if hasattr(col_obj, "name") else col_obj)

    def _get_chroma_collection(self, col_name: str) -> Any:
        try:
            return self._client.get_collection(name=col_name)
        except Exception as exc:
            raise CollectionNotFoundError(f"ChromaDB 集合 '{col_name}' 不存在") from exc

    def _get_col_info(self, col_name: str) -> tuple[Any, int | None, MetricType]:
        col = self._get_chroma_collection(col_name)
        meta = dict(col.metadata or {})
        dim = self._dim_cache.get(col_name)
        if dim is None and "omniloom:dimension" in meta:
            dim = int(meta["omniloom:dimension"])
            self._dim_cache[col_name] = dim
        if dim is None:
            dim = self.dimension

        metric = self._metric_cache.get(col_name)
        if metric is None:
            raw_m = meta.get("omniloom:metric") or meta.get("hnsw:space") or self.metric
            metric = normalize_metric(str(raw_m))
            self._metric_cache[col_name] = metric
        return col, dim, metric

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
        target_metric = normalize_metric(metric if metric is not None else self.metric)

        if self.has_collection(col_name):
            if not recreate:
                _, existing_dim, _ = self._get_col_info(col_name)
                if target_dim is not None and existing_dim is not None:
                    self._validate_dimension(int(target_dim), existing_dim, context=f"集合 '{col_name}'")
                return
            self.drop_collection(col_name)

        col_meta: dict[str, Any] = {
            "hnsw:space": target_metric,
            "omniloom:metric": target_metric,
        }
        if target_dim is not None:
            if int(target_dim) <= 0:
                raise VectorStoreError("dimension 必须为正整数")
            col_meta["omniloom:dimension"] = int(target_dim)
            self._dim_cache[col_name] = int(target_dim)

        self._client.create_collection(name=col_name, metadata=col_meta)
        self._metric_cache[col_name] = target_metric
        if col_name == self.collection_name:
            if target_dim is not None:
                self.dimension = int(target_dim)
            self.metric = target_metric

    def has_collection(self, name: str | None = None) -> bool:
        col_name = self._resolve_collection(name)
        return col_name in set(self.list_collections())

    def drop_collection(self, name: str | None = None) -> None:
        col_name = self._resolve_collection(name)
        self._dim_cache.pop(col_name, None)
        self._metric_cache.pop(col_name, None)
        if self.has_collection(col_name):
            self._client.delete_collection(name=col_name)

    def list_collections(self) -> list[str]:
        return sorted(self._collection_name_of(c) for c in self._client.list_collections())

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

        col, expected_dim, _ = self._get_col_info(col_name)
        if expected_dim is None:
            expected_dim = inferred_dim
            self._dim_cache[col_name] = expected_dim

        total_written = 0
        for batch in self._iter_batches(records, batch_size):
            mat = self._prepare_record_matrix(batch, expected_dim=expected_dim, normalize_for_cosine=False)
            ids: list[str] = []
            embeddings: list[list[float]] = []
            documents: list[str] = []
            metadatas: list[dict[str, Any]] = []

            for idx, rec in enumerate(batch):
                scalars, extras = split_scalar_and_extra_metadata(rec.metadata)
                meta_out: dict[str, Any] = dict(scalars)
                if extras:
                    meta_out[INTERNAL_EXTRA_META_KEY] = json.dumps(extras, ensure_ascii=False)
                # ChromaDB 不允许传入空 metadata 字典，注入受控内部占位键
                if not meta_out:
                    meta_out[INTERNAL_PLACEHOLDER_KEY] = True

                ids.append(rec.id)
                embeddings.append(mat[idx].tolist())
                documents.append(rec.text)
                metadatas.append(meta_out)

            col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
            total_written += len(batch)
        return total_written

    def _convert_distance(self, dist: float, metric: MetricType) -> float:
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
        where_document: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[VectorSearchHit]:
        if top_k <= 0:
            return []
        col_name = self._resolve_collection(collection)
        col, expected_dim, metric = self._get_col_info(col_name)
        q_vec = self._prepare_vector(query_vector, expected_dim=expected_dim, normalize_for_cosine=False)

        total_count = int(col.count())
        if total_count == 0:
            return []

        parsed_flt = self._parse_filter(filters)
        where = compile_chroma_filter(parsed_flt)
        n_results = min(int(top_k), total_count)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [q_vec.tolist()],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            query_kwargs["where"] = where
        if where_document is not None:
            query_kwargs["where_document"] = where_document

        try:
            res = col.query(**query_kwargs)
        except Exception:
            # 当过滤匹配数为 0 且 HNSW 候选不足时安全退化返回空
            return []

        res_ids = (res.get("ids") or [[]])[0]
        res_docs = (res.get("documents") or [[]])[0]
        res_metas = (res.get("metadatas") or [[]])[0]
        res_dists = (res.get("distances") or [[]])[0]

        hits: list[VectorSearchHit] = []
        for rid, doc_text, raw_meta, dist in zip(res_ids, res_docs, res_metas, res_dists, strict=False):
            meta = restore_metadata(dict(raw_meta or {}))
            score = self._convert_distance(float(dist), metric)
            hits.append(VectorSearchHit(id=str(rid), score=score, text=str(doc_text or ""), metadata=meta))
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
        col, _, _ = self._get_col_info(col_name)
        parsed_flt = self._parse_filter(filters, doc_id=doc_id)
        where = compile_chroma_filter(parsed_flt)

        if ids is not None and where is None:
            if not ids:
                return 0
            existing = col.get(ids=list(ids), include=[])
            exist_ids = list(existing.get("ids") or [])
            if not exist_ids:
                return 0
            col.delete(ids=exist_ids)
            return len(exist_ids)

        if ids is not None and where is not None:
            if not ids:
                return 0
            existing = col.get(ids=list(ids), where=where, include=[])
            matched_ids = list(existing.get("ids") or [])
            if not matched_ids:
                return 0
            col.delete(ids=matched_ids)
            return len(matched_ids)

        existing = col.get(where=where, include=[])
        matched_ids = list(existing.get("ids") or [])
        if not matched_ids:
            return 0
        col.delete(ids=matched_ids)
        return len(matched_ids)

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
        col, _, _ = self._get_col_info(col_name)
        res = col.get(ids=list(ids), include=["embeddings", "documents", "metadatas"])
        res_ids = list(res.get("ids") or [])
        res_embs = res.get("embeddings")
        res_docs = list(res.get("documents") or [])
        res_metas = list(res.get("metadatas") or [])

        by_id: dict[str, VectorRecord] = {}
        for idx, rid in enumerate(res_ids):
            vec_raw = res_embs[idx] if res_embs is not None else []
            vec = vec_raw.tolist() if hasattr(vec_raw, "tolist") else list(vec_raw)
            text = str(res_docs[idx] or "") if idx < len(res_docs) else ""
            meta = restore_metadata(dict(res_metas[idx] or {})) if idx < len(res_metas) else {}
            by_id[str(rid)] = VectorRecord(id=str(rid), vector=vec, text=text, metadata=meta)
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
        col, _, _ = self._get_col_info(col_name)
        parsed_flt = self._parse_filter(filters)
        if parsed_flt is None:
            return int(col.count())
        where = compile_chroma_filter(parsed_flt)
        res = col.get(where=where, include=[])
        return len(res.get("ids") or [])


__all__ = ["ChromaVectorStore"]
