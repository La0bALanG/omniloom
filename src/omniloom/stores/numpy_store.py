"""零第三方重依赖纯 NumPy + JSON/NPZ 本地持久化向量库（开箱即用兜底引擎）。

特点：
1. 仅依赖核心依赖 `numpy` 与 Python 标准库，无任何可选扩展包依赖，安装核心包 `pip install omniloom` 即刻可用。
2. 支持纯内存模式（`path=None`）与本地目录持久化模式（`path=/path/to/dir`），采用原子替换落盘防损坏。
3. 100% 精确扫描 + 全量 `MetadataFilter` 求值，适合作为离线单测基准、小规模知识库与零依赖兜底后端。
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.contracts import VectorRecord, VectorSearchHit
from omniloom.errors import CollectionNotFoundError, VectorStoreError
from omniloom.stores.base import BaseVectorStore
from omniloom.vectors.metrics import MetricType, compute_similarity, normalize_metric


@dataclass
class _NumpyCollection:
    """单个 NumPy 集合的内存状态。"""

    name: str
    dimension: int
    metric: MetricType
    ids: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    metadatas: list[dict[str, Any]] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    id_to_pos: dict[str, int] = field(default_factory=dict)


class NumpyVectorStore(BaseVectorStore):
    """纯 NumPy + JSON/NPZ 零外部依赖本地持久化向量库。"""

    engine_name = "numpy"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            path=path,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
        )
        self._collections: dict[str, _NumpyCollection] = {}
        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            self._load_existing_collections()

    def _collection_dir(self, name: str) -> Path:
        assert self.path is not None
        return self.path / name

    def _load_existing_collections(self) -> None:
        """从持久化根目录扫描并加载全部已有集合。"""
        if self.path is None or not self.path.exists():
            return
        for child in sorted(self.path.iterdir()):
            if not child.is_dir():
                continue
            meta_file = child / "meta.json"
            if meta_file.exists():
                self._load_collection_from_disk(child.name)

    def _load_collection_from_disk(self, name: str) -> _NumpyCollection | None:
        if self.path is None:
            return None
        col_dir = self._collection_dir(name)
        meta_file = col_dir / "meta.json"
        vec_file = col_dir / "vectors.npz"
        if not meta_file.exists():
            return None
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        dim = int(meta["dimension"])
        metric = normalize_metric(meta.get("metric", "cosine"))
        ids = list(meta.get("ids", []))
        texts = list(meta.get("texts", []))
        metadatas = list(meta.get("metadatas", []))
        if vec_file.exists():
            with np.load(str(vec_file)) as data:
                vecs = np.ascontiguousarray(data["vectors"].astype(np.float32))
        else:
            vecs = np.empty((0, dim), dtype=np.float32)

        col = _NumpyCollection(
            name=name,
            dimension=dim,
            metric=metric,
            ids=ids,
            texts=texts,
            metadatas=metadatas,
            vectors=vecs.reshape(-1, dim) if len(ids) > 0 else np.empty((0, dim), dtype=np.float32),
            id_to_pos={rid: idx for idx, rid in enumerate(ids)},
        )
        self._collections[name] = col
        return col

    def _persist_collection(self, col: _NumpyCollection) -> None:
        """原子写入集合元数据 JSON 与压缩向量 NPZ，防异常中断写坏数据。"""
        if self.path is None:
            return
        col_dir = self._collection_dir(col.name)
        col_dir.mkdir(parents=True, exist_ok=True)

        meta_payload = {
            "name": col.name,
            "dimension": col.dimension,
            "metric": col.metric,
            "ids": col.ids,
            "texts": col.texts,
            "metadatas": col.metadatas,
        }
        tmp_meta = col_dir / "meta.json.tmp"
        tmp_meta.write_text(json.dumps(meta_payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_meta, col_dir / "meta.json")

        tmp_vec = col_dir / "vectors.tmp.npz"
        np.savez_compressed(str(tmp_vec), vectors=col.vectors)
        os.replace(tmp_vec, col_dir / "vectors.npz")

    def _get_collection(self, name: str | None) -> _NumpyCollection:
        col_name = self._resolve_collection(name)
        if col_name not in self._collections:
            loaded = self._load_collection_from_disk(col_name)
            if loaded is None:
                raise CollectionNotFoundError(f"集合 '{col_name}' 不存在")
        return self._collections[col_name]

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
            raise VectorStoreError("创建 NumPy 集合必须提供正整数 dimension")
        target_dim = int(target_dim)
        target_metric = normalize_metric(metric if metric is not None else self.metric)

        if self.has_collection(col_name):
            if not recreate:
                existing = self._get_collection(col_name)
                self._validate_dimension(target_dim, existing.dimension, context=f"集合 '{col_name}'")
                return
            self.drop_collection(col_name)

        col = _NumpyCollection(
            name=col_name,
            dimension=target_dim,
            metric=target_metric,
            vectors=np.empty((0, target_dim), dtype=np.float32),
        )
        self._collections[col_name] = col
        if col_name == self.collection_name:
            self.dimension = target_dim
            self.metric = target_metric
        self._persist_collection(col)

    def has_collection(self, name: str | None = None) -> bool:
        col_name = self._resolve_collection(name)
        if col_name in self._collections:
            return True
        if self.path is not None and (self._collection_dir(col_name) / "meta.json").exists():
            return self._load_collection_from_disk(col_name) is not None
        return False

    def drop_collection(self, name: str | None = None) -> None:
        col_name = self._resolve_collection(name)
        self._collections.pop(col_name, None)
        if self.path is not None:
            col_dir = self._collection_dir(col_name)
            if col_dir.exists():
                shutil.rmtree(col_dir, ignore_errors=True)

    def list_collections(self) -> list[str]:
        names = set(self._collections.keys())
        if self.path is not None and self.path.exists():
            for child in self.path.iterdir():
                if child.is_dir() and (child / "meta.json").exists():
                    names.add(child.name)
        return sorted(names)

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

        col = self._get_collection(col_name)
        total_written = 0
        for batch in self._iter_batches(records, batch_size):
            mat = self._prepare_record_matrix(batch, expected_dim=col.dimension, normalize_for_cosine=False)
            new_vecs: list[np.ndarray] = []
            for idx, rec in enumerate(batch):
                vec = mat[idx]
                meta_copy = dict(rec.metadata or {})
                if rec.id in col.id_to_pos:
                    pos = col.id_to_pos[rec.id]
                    col.texts[pos] = rec.text
                    col.metadatas[pos] = meta_copy
                    col.vectors[pos] = vec
                else:
                    new_pos = len(col.ids)
                    col.id_to_pos[rec.id] = new_pos
                    col.ids.append(rec.id)
                    col.texts.append(rec.text)
                    col.metadatas.append(meta_copy)
                    new_vecs.append(vec)
                total_written += 1

            if new_vecs:
                stacked = np.vstack(new_vecs).astype(np.float32, copy=False)
                if col.vectors.shape[0] == 0:
                    col.vectors = np.ascontiguousarray(stacked)
                else:
                    col.vectors = np.ascontiguousarray(np.vstack([col.vectors, stacked]))

        self._persist_collection(col)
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
        col = self._get_collection(collection)
        q_vec = self._prepare_vector(query_vector, expected_dim=col.dimension, normalize_for_cosine=False)
        if len(col.ids) == 0:
            return []

        flt = self._parse_filter(filters)
        if flt is not None:
            cand_indices = [i for i, meta in enumerate(col.metadatas) if flt.matches(meta)]
            if not cand_indices:
                return []
            sub_vecs = col.vectors[cand_indices]
            scores = compute_similarity(q_vec, sub_vecs, metric=col.metric, assume_normalized=False)
            k = min(int(top_k), len(cand_indices))
            order = np.argsort(scores)[::-1][:k]
            return [
                VectorSearchHit(
                    id=col.ids[cand_indices[int(local_i)]],
                    score=float(scores[int(local_i)]),
                    text=col.texts[cand_indices[int(local_i)]],
                    metadata=dict(col.metadatas[cand_indices[int(local_i)]]),
                )
                for local_i in order
            ]

        scores = compute_similarity(q_vec, col.vectors, metric=col.metric, assume_normalized=False)
        k = min(int(top_k), len(col.ids))
        if k < len(col.ids):
            part = np.argpartition(scores, -k)[-k:]
            order = part[np.argsort(scores[part])[::-1]]
        else:
            order = np.argsort(scores)[::-1]
        return [
            VectorSearchHit(
                id=col.ids[int(pos)],
                score=float(scores[int(pos)]),
                text=col.texts[int(pos)],
                metadata=dict(col.metadatas[int(pos)]),
            )
            for pos in order
        ]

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
        col = self._get_collection(col_name)
        if not col.ids:
            return 0

        flt = self._parse_filter(filters, doc_id=doc_id)
        id_set = set(ids) if ids is not None else None
        if id_set is not None and len(id_set) == 0 and flt is None:
            return 0

        keep_positions: list[int] = []
        deleted = 0
        for idx, (rid, meta) in enumerate(zip(col.ids, col.metadatas, strict=True)):
            match_id = (id_set is None) or (rid in id_set)
            match_flt = (flt is None) or flt.matches(meta)
            # 当同时传入 ids 与 filters/doc_id 时取交集删除；单传其一则按该条件删除
            should_delete = match_id and match_flt
            if should_delete:
                deleted += 1
            else:
                keep_positions.append(idx)

        if deleted > 0:
            col.ids = [col.ids[i] for i in keep_positions]
            col.texts = [col.texts[i] for i in keep_positions]
            col.metadatas = [col.metadatas[i] for i in keep_positions]
            col.vectors = (
                np.ascontiguousarray(col.vectors[keep_positions])
                if keep_positions
                else np.empty((0, col.dimension), dtype=np.float32)
            )
            col.id_to_pos = {rid: pos for pos, rid in enumerate(col.ids)}
            self._persist_collection(col)
        return deleted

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
        col = self._get_collection(col_name)
        out: list[VectorRecord] = []
        for rid in ids:
            pos = col.id_to_pos.get(rid)
            if pos is not None:
                out.append(
                    VectorRecord(
                        id=rid,
                        vector=col.vectors[pos].tolist(),
                        text=col.texts[pos],
                        metadata=dict(col.metadatas[pos]),
                    )
                )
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
        col = self._get_collection(col_name)
        flt = self._parse_filter(filters)
        if flt is None:
            return len(col.ids)
        return sum(1 for meta in col.metadatas if flt.matches(meta))


__all__ = ["NumpyVectorStore"]
