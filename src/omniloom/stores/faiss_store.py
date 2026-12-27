"""生产级 FAISS 向量库统一封装（多索引类型 + SQLite/NPZ 持久化 + Filtered-ANN 自适应路由）。

核心特性：
1. 支持四大主流 FAISS 索引内核：`flat` / `hnsw` / `ivf_flat` / `ivf_pq`，自动适配 `cosine` / `ip` / `l2` 度量，
   返回分值严格统一为“越大越相关”的相似度语义。
2. 内置 **Filtered-ANN 过滤坍塌自适应代价路由器**：
   - 在近似图/倒排索引（HNSW / IVF）上执行标量过滤检索时，先精确计算白名单选择率 `selectivity`；
   - 当 `selectivity < fallback_selectivity_threshold`（默认 `0.05`）时，自动降级为 Filtered Flat 精确子集扫描，
     彻底规避 HNSW 图断连造成的空结果与召回雪崩，实现 100% Recall@K 且延迟反降！
   - 可在 `search(..., adaptive_routing=False)` 显式关闭，以便压测或教学对比复现过滤坍塌现象。
3. 生产级生命周期治理：支持任意业务字符串 ID、增量幂等 upsert、逻辑墓碑删除与 `compact()` 物理压缩、
   以及 `index.faiss + vectors.npy + meta.sqlite` 全套本地持久化与冷重启恢复。
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from omniloom.contracts import VectorRecord, VectorSearchHit
from omniloom.errors import CollectionNotFoundError, OptionalDependencyError, VectorStoreError
from omniloom.stores.base import BaseVectorStore
from omniloom.vectors.metrics import (
    MetricType,
    compute_similarity,
    distance_to_similarity,
    l2_normalize,
    normalize_metric,
)

FaissIndexType = Literal["flat", "hnsw", "ivf_flat", "ivf_pq"]
_VALID_INDEX_TYPES: frozenset[str] = frozenset({"flat", "hnsw", "ivf_flat", "ivf_pq"})


def _import_faiss() -> Any:
    try:
        import faiss
    except ImportError as exc:
        raise OptionalDependencyError("faiss-cpu", "faiss", "FAISS 向量存储引擎") from exc
    return faiss


@dataclass
class _FaissCollectionState:
    """单个 FAISS 集合的内存与持久化状态封装。"""

    name: str
    dimension: int
    metric: MetricType
    index_type: FaissIndexType
    index: Any
    hnsw_m: int = 16
    hnsw_ef_construction: int = 100
    hnsw_ef_search: int = 64
    ivf_nlist: int = 64
    ivf_nprobe: int = 8
    pq_m: int = 8
    pq_nbits: int = 8
    # 原始向量（未强制改写原值，供 get() 与精确兜底扫描使用），slot 索引与 FAISS 连续槽位一一对应
    raw_vectors: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    # 索引侧向量（cosine 时已 L2 单位归一化，用于精确兜底高速内积与重建索引）
    indexed_vectors: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    id_to_slot: dict[str, int] = field(default_factory=dict)
    slot_to_id: dict[int, str] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)
    metadatas: dict[str, dict[str, Any]] = field(default_factory=dict)
    tombstone_count: int = 0
    needs_train: bool = False


class FaissVectorStore(BaseVectorStore):
    """生产级 FAISS 向量存储适配器（含 Filtered-ANN 过滤坍塌自适应代价路由）。"""

    engine_name = "faiss"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        index_type: FaissIndexType = "flat",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 100,
        hnsw_ef_search: int = 64,
        ivf_nlist: int = 64,
        ivf_nprobe: int = 8,
        pq_m: int = 8,
        pq_nbits: int = 8,
        adaptive_routing: bool = True,
        fallback_selectivity_threshold: float = 0.05,
        auto_compact_ratio: float = 0.35,
        **kwargs: Any,
    ) -> None:
        self._faiss = _import_faiss()
        super().__init__(
            path=path,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
        )
        idx_type = str(index_type).strip().lower()
        if idx_type not in _VALID_INDEX_TYPES:
            raise VectorStoreError(f"不支持的 FAISS 索引类型 '{index_type}'，可选：{sorted(_VALID_INDEX_TYPES)}")
        self.index_type: FaissIndexType = idx_type  # type: ignore[assignment]
        self.hnsw_m = int(hnsw_m)
        self.hnsw_ef_construction = int(hnsw_ef_construction)
        self.hnsw_ef_search = int(hnsw_ef_search)
        self.ivf_nlist = int(ivf_nlist)
        self.ivf_nprobe = int(ivf_nprobe)
        self.pq_m = int(pq_m)
        self.pq_nbits = int(pq_nbits)
        self.adaptive_routing = bool(adaptive_routing)
        self.fallback_selectivity_threshold = float(fallback_selectivity_threshold)
        self.auto_compact_ratio = float(auto_compact_ratio)
        self.last_search_info: dict[str, Any] = {}

        self._collections: dict[str, _FaissCollectionState] = {}
        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            self._load_existing_collections()

    def _faiss_metric(self, metric: MetricType) -> int:
        if metric == "l2":
            return int(self._faiss.METRIC_L2)
        return int(self._faiss.METRIC_INNER_PRODUCT)

    def _build_index(
        self,
        *,
        dim: int,
        metric: MetricType,
        index_type: FaissIndexType,
        hnsw_m: int,
        hnsw_ef_construction: int,
        hnsw_ef_search: int,
        ivf_nlist: int,
        ivf_nprobe: int,
        pq_m: int,
        pq_nbits: int,
        train_vectors: np.ndarray | None = None,
    ) -> tuple[Any, bool]:
        """构造指定类型的 FAISS 索引，对 IVF/PQ 自动安全处理训练与小样本保护。"""
        faiss = self._faiss
        f_metric = self._faiss_metric(metric)

        if index_type == "flat":
            idx = faiss.IndexFlatL2(dim) if metric == "l2" else faiss.IndexFlatIP(dim)
            return idx, False

        if index_type == "hnsw":
            idx = faiss.IndexHNSWFlat(dim, hnsw_m, f_metric)
            idx.hnsw.efConstruction = hnsw_ef_construction
            idx.hnsw.efSearch = hnsw_ef_search
            return idx, False

        if index_type == "ivf_flat":
            if train_vectors is None or len(train_vectors) < 2:
                # 尚未有足够训练数据时先暂用 Flat，待后续样本足够或 compact 时升级为 IVF
                idx = faiss.IndexFlatL2(dim) if metric == "l2" else faiss.IndexFlatIP(dim)
                return idx, True
            eff_nlist = max(1, min(ivf_nlist, len(train_vectors) // 2))
            quantizer = faiss.IndexFlatL2(dim) if metric == "l2" else faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFFlat(quantizer, dim, eff_nlist, f_metric)
            idx.train(train_vectors)
            idx.nprobe = min(ivf_nprobe, eff_nlist)
            return idx, False

        if index_type == "ivf_pq":
            # PQ 需要 dim 可被 pq_m 整除，且样本数需满足聚类质心下限（至少 2^nbits）
            min_samples = max(1 << pq_nbits, 32)
            eff_pq_m = pq_m
            if dim % eff_pq_m != 0:
                # 自动寻找不大于 pq_m 且整除 dim 的最大子空间划分，防止 C++ 层抛异常
                divisors = [d for d in range(min(pq_m, dim), 0, -1) if dim % d == 0]
                eff_pq_m = divisors[0] if divisors else 1
            if train_vectors is None or len(train_vectors) < min_samples:
                idx = faiss.IndexFlatL2(dim) if metric == "l2" else faiss.IndexFlatIP(dim)
                return idx, True
            eff_nlist = max(1, min(ivf_nlist, len(train_vectors) // 4))
            quantizer = faiss.IndexFlatL2(dim) if metric == "l2" else faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFPQ(quantizer, dim, eff_nlist, eff_pq_m, pq_nbits, f_metric)
            idx.train(train_vectors)
            idx.nprobe = min(ivf_nprobe, eff_nlist)
            return idx, False

        raise VectorStoreError(f"未知的 FAISS 索引类型 '{index_type}'")

    # ==================== 磁盘持久化（index.faiss + vectors.npy + meta.sqlite） ====================

    def _collection_dir(self, name: str) -> Path:
        assert self.path is not None
        return self.path / name

    def _load_existing_collections(self) -> None:
        if self.path is None or not self.path.exists():
            return
        for child in sorted(self.path.iterdir()):
            if child.is_dir() and (child / "meta.sqlite").exists():
                self._load_collection_from_disk(child.name)

    def _load_collection_from_disk(self, name: str) -> _FaissCollectionState | None:
        if self.path is None:
            return None
        col_dir = self._collection_dir(name)
        db_path = col_dir / "meta.sqlite"
        index_path = col_dir / "index.faiss"
        vec_path = col_dir / "vectors.npy"
        if not db_path.exists():
            return None

        with sqlite3.connect(str(db_path)) as conn:
            cfg_row = conn.execute("SELECT config_json FROM collection_config WHERE id = 1").fetchone()
            if not cfg_row:
                return None
            cfg = json.loads(cfg_row[0])
            rows = conn.execute(
                "SELECT slot, record_id, active, text, metadata_json FROM records ORDER BY slot ASC"
            ).fetchall()

        dim = int(cfg["dimension"])
        metric = normalize_metric(cfg.get("metric", "cosine"))
        index_type: FaissIndexType = cfg.get("index_type", "flat")

        if vec_path.exists():
            raw_vecs = np.ascontiguousarray(np.load(str(vec_path)).astype(np.float32)).reshape(-1, dim)
        else:
            raw_vecs = np.empty((0, dim), dtype=np.float32)

        indexed_vecs = (
            l2_normalize(raw_vecs, dtype=np.float32)
            if (metric == "cosine" and len(raw_vecs) > 0)
            else raw_vecs.copy()
        )

        if index_path.exists():
            index = self._faiss.read_index(str(index_path))
            needs_train = bool(cfg.get("needs_train", False))
        else:
            index, needs_train = self._build_index(
                dim=dim,
                metric=metric,
                index_type=index_type,
                hnsw_m=int(cfg.get("hnsw_m", self.hnsw_m)),
                hnsw_ef_construction=int(cfg.get("hnsw_ef_construction", self.hnsw_ef_construction)),
                hnsw_ef_search=int(cfg.get("hnsw_ef_search", self.hnsw_ef_search)),
                ivf_nlist=int(cfg.get("ivf_nlist", self.ivf_nlist)),
                ivf_nprobe=int(cfg.get("ivf_nprobe", self.ivf_nprobe)),
                pq_m=int(cfg.get("pq_m", self.pq_m)),
                pq_nbits=int(cfg.get("pq_nbits", self.pq_nbits)),
                train_vectors=indexed_vecs if len(indexed_vecs) > 0 else None,
            )
            if len(indexed_vecs) > 0:
                index.add(indexed_vecs)

        state = _FaissCollectionState(
            name=name,
            dimension=dim,
            metric=metric,
            index_type=index_type,
            index=index,
            hnsw_m=int(cfg.get("hnsw_m", self.hnsw_m)),
            hnsw_ef_construction=int(cfg.get("hnsw_ef_construction", self.hnsw_ef_construction)),
            hnsw_ef_search=int(cfg.get("hnsw_ef_search", self.hnsw_ef_search)),
            ivf_nlist=int(cfg.get("ivf_nlist", self.ivf_nlist)),
            ivf_nprobe=int(cfg.get("ivf_nprobe", self.ivf_nprobe)),
            pq_m=int(cfg.get("pq_m", self.pq_m)),
            pq_nbits=int(cfg.get("pq_nbits", self.pq_nbits)),
            raw_vectors=raw_vecs,
            indexed_vectors=indexed_vecs,
            needs_train=needs_train,
        )

        tombstones = 0
        for slot, rid, active, text, meta_json in rows:
            if active:
                state.id_to_slot[rid] = int(slot)
                state.slot_to_id[int(slot)] = rid
                state.texts[rid] = text
                state.metadatas[rid] = json.loads(meta_json or "{}")
            else:
                tombstones += 1
        state.tombstone_count = tombstones

        self._collections[name] = state
        return state

    def _persist_collection(self, state: _FaissCollectionState) -> None:
        if self.path is None:
            return
        col_dir = self._collection_dir(state.name)
        col_dir.mkdir(parents=True, exist_ok=True)

        # 1. 保存 FAISS 二进制索引文件
        tmp_idx = col_dir / "index.faiss.tmp"
        self._faiss.write_index(state.index, str(tmp_idx))
        os.replace(tmp_idx, col_dir / "index.faiss")

        # 2. 保存原始浮点向量矩阵
        tmp_vec = col_dir / "vectors.tmp.npy"
        np.save(str(tmp_vec), state.raw_vectors)
        os.replace(tmp_vec, col_dir / "vectors.npy")

        # 3. 事务原子写入 SQLite 元数据映射表
        db_path = col_dir / "meta.sqlite"
        cfg_json = json.dumps(
            {
                "name": state.name,
                "dimension": state.dimension,
                "metric": state.metric,
                "index_type": state.index_type,
                "hnsw_m": state.hnsw_m,
                "hnsw_ef_construction": state.hnsw_ef_construction,
                "hnsw_ef_search": state.hnsw_ef_search,
                "ivf_nlist": state.ivf_nlist,
                "ivf_nprobe": state.ivf_nprobe,
                "pq_m": state.pq_m,
                "pq_nbits": state.pq_nbits,
                "needs_train": state.needs_train,
            },
            ensure_ascii=False,
        )
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS collection_config (id INTEGER PRIMARY KEY, config_json TEXT NOT NULL)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    slot INTEGER PRIMARY KEY,
                    record_id TEXT NOT NULL,
                    active INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.execute("INSERT OR REPLACE INTO collection_config (id, config_json) VALUES (1, ?)", (cfg_json,))
            conn.execute("DELETE FROM records")
            rows = []
            for slot in range(len(state.raw_vectors)):
                rid = state.slot_to_id.get(slot)
                if rid is not None:
                    rows.append(
                        (
                            slot,
                            rid,
                            1,
                            state.texts.get(rid, ""),
                            json.dumps(state.metadatas.get(rid, {}), ensure_ascii=False),
                        )
                    )
                else:
                    rows.append((slot, f"__tombstone_{slot}", 0, "", "{}"))
            if rows:
                conn.executemany(
                    "INSERT INTO records (slot, record_id, active, text, metadata_json) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )

    def _get_state(self, name: str | None) -> _FaissCollectionState:
        col_name = self._resolve_collection(name)
        if col_name not in self._collections:
            loaded = self._load_collection_from_disk(col_name)
            if loaded is None:
                raise CollectionNotFoundError(f"FAISS 集合 '{col_name}' 不存在")
        return self._collections[col_name]

    # ==================== 集合管理接口 ====================

    def create_collection(
        self,
        name: str | None = None,
        dimension: int | None = None,
        *,
        metric: str | None = None,
        recreate: bool = False,
        index_type: FaissIndexType | None = None,
        **kwargs: Any,
    ) -> None:
        col_name = self._resolve_collection(name)
        target_dim = dimension if dimension is not None else self.dimension
        if target_dim is None or int(target_dim) <= 0:
            raise VectorStoreError("创建 FAISS 集合必须提供正整数 dimension")
        target_dim = int(target_dim)
        target_metric = normalize_metric(metric if metric is not None else self.metric)
        target_idx_type: FaissIndexType = (index_type or self.index_type)  # type: ignore[assignment]
        if target_idx_type not in _VALID_INDEX_TYPES:
            raise VectorStoreError(f"不支持的 FAISS 索引类型 '{target_idx_type}'")

        if self.has_collection(col_name):
            if not recreate:
                existing = self._get_state(col_name)
                self._validate_dimension(target_dim, existing.dimension, context=f"集合 '{col_name}'")
                return
            self.drop_collection(col_name)

        hnsw_m = int(kwargs.get("hnsw_m", self.hnsw_m))
        hnsw_efc = int(kwargs.get("hnsw_ef_construction", self.hnsw_ef_construction))
        hnsw_efs = int(kwargs.get("hnsw_ef_search", self.hnsw_ef_search))
        ivf_nlist = int(kwargs.get("ivf_nlist", self.ivf_nlist))
        ivf_nprobe = int(kwargs.get("ivf_nprobe", self.ivf_nprobe))
        pq_m = int(kwargs.get("pq_m", self.pq_m))
        pq_nbits = int(kwargs.get("pq_nbits", self.pq_nbits))

        index, needs_train = self._build_index(
            dim=target_dim,
            metric=target_metric,
            index_type=target_idx_type,
            hnsw_m=hnsw_m,
            hnsw_ef_construction=hnsw_efc,
            hnsw_ef_search=hnsw_efs,
            ivf_nlist=ivf_nlist,
            ivf_nprobe=ivf_nprobe,
            pq_m=pq_m,
            pq_nbits=pq_nbits,
        )
        state = _FaissCollectionState(
            name=col_name,
            dimension=target_dim,
            metric=target_metric,
            index_type=target_idx_type,
            index=index,
            hnsw_m=hnsw_m,
            hnsw_ef_construction=hnsw_efc,
            hnsw_ef_search=hnsw_efs,
            ivf_nlist=ivf_nlist,
            ivf_nprobe=ivf_nprobe,
            pq_m=pq_m,
            pq_nbits=pq_nbits,
            raw_vectors=np.empty((0, target_dim), dtype=np.float32),
            indexed_vectors=np.empty((0, target_dim), dtype=np.float32),
            needs_train=needs_train,
        )
        self._collections[col_name] = state
        if col_name == self.collection_name:
            self.dimension = target_dim
            self.metric = target_metric
        self._persist_collection(state)

    def has_collection(self, name: str | None = None) -> bool:
        col_name = self._resolve_collection(name)
        if col_name in self._collections:
            return True
        if self.path is not None and (self._collection_dir(col_name) / "meta.sqlite").exists():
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
                if child.is_dir() and (child / "meta.sqlite").exists():
                    names.add(child.name)
        return sorted(names)

    # ==================== 写入、压缩重建与删除 ====================

    def compact(self, collection: str | None = None) -> int:
        """物理压缩 FAISS 索引：彻底清除已删除/覆盖的墓碑槽位并按需完成 IVF/PQ 索引训练。"""
        state = self._get_state(collection)
        active_items = sorted((slot, rid) for slot, rid in state.slot_to_id.items())
        if not active_items:
            idx, needs_train = self._build_index(
                dim=state.dimension,
                metric=state.metric,
                index_type=state.index_type,
                hnsw_m=state.hnsw_m,
                hnsw_ef_construction=state.hnsw_ef_construction,
                hnsw_ef_search=state.hnsw_ef_search,
                ivf_nlist=state.ivf_nlist,
                ivf_nprobe=state.ivf_nprobe,
                pq_m=state.pq_m,
                pq_nbits=state.pq_nbits,
            )
            state.index = idx
            state.needs_train = needs_train
            state.raw_vectors = np.empty((0, state.dimension), dtype=np.float32)
            state.indexed_vectors = np.empty((0, state.dimension), dtype=np.float32)
            state.id_to_slot.clear()
            state.slot_to_id.clear()
            state.tombstone_count = 0
            self._persist_collection(state)
            return 0

        old_slots = [s for s, _ in active_items]
        new_raw = np.ascontiguousarray(state.raw_vectors[old_slots])
        new_indexed = np.ascontiguousarray(state.indexed_vectors[old_slots])

        new_idx, needs_train = self._build_index(
            dim=state.dimension,
            metric=state.metric,
            index_type=state.index_type,
            hnsw_m=state.hnsw_m,
            hnsw_ef_construction=state.hnsw_ef_construction,
            hnsw_ef_search=state.hnsw_ef_search,
            ivf_nlist=state.ivf_nlist,
            ivf_nprobe=state.ivf_nprobe,
            pq_m=state.pq_m,
            pq_nbits=state.pq_nbits,
            train_vectors=new_indexed,
        )
        new_idx.add(new_indexed)

        new_id_to_slot: dict[str, int] = {}
        new_slot_to_id: dict[int, str] = {}
        for new_slot, (_, rid) in enumerate(active_items):
            new_id_to_slot[rid] = new_slot
            new_slot_to_id[new_slot] = rid

        removed_tombstones = state.tombstone_count
        state.index = new_idx
        state.needs_train = needs_train
        state.raw_vectors = new_raw
        state.indexed_vectors = new_indexed
        state.id_to_slot = new_id_to_slot
        state.slot_to_id = new_slot_to_id
        state.tombstone_count = 0
        self._persist_collection(state)
        return removed_tombstones

    def _maybe_auto_compact(self, state: _FaissCollectionState) -> None:
        total_slots = len(state.raw_vectors)
        if total_slots == 0:
            return
        if state.tombstone_count >= 64 and (state.tombstone_count / total_slots) >= self.auto_compact_ratio:
            self.compact(state.name)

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

        state = self._get_state(col_name)
        total_written = 0

        for batch in self._iter_batches(records, batch_size):
            # 同一批次内若出现重复 id，仅保留最后一条确保语义严格幂等
            dedup_map: dict[str, tuple[VectorRecord, int]] = {}
            raw_mat = self._prepare_record_matrix(batch, expected_dim=state.dimension, normalize_for_cosine=False)
            for i, rec in enumerate(batch):
                dedup_map[rec.id] = (rec, i)

            unique_items = list(dedup_map.values())
            batch_raw = np.ascontiguousarray(np.vstack([raw_mat[i] for _, i in unique_items]).astype(np.float32))
            batch_indexed = (
                l2_normalize(batch_raw, dtype=np.float32) if state.metric == "cosine" else batch_raw.copy()
            )

            start_slot = len(state.raw_vectors)
            for offset, (rec, _) in enumerate(unique_items):
                if rec.id in state.id_to_slot:
                    old_slot = state.id_to_slot[rec.id]
                    state.slot_to_id.pop(old_slot, None)
                    state.tombstone_count += 1
                new_slot = start_slot + offset
                state.id_to_slot[rec.id] = new_slot
                state.slot_to_id[new_slot] = rec.id
                state.texts[rec.id] = rec.text
                state.metadatas[rec.id] = dict(rec.metadata or {})

            if state.raw_vectors.shape[0] == 0:
                state.raw_vectors = batch_raw
                state.indexed_vectors = batch_indexed
            else:
                state.raw_vectors = np.ascontiguousarray(np.vstack([state.raw_vectors, batch_raw]))
                state.indexed_vectors = np.ascontiguousarray(np.vstack([state.indexed_vectors, batch_indexed]))

            # 若 IVF/PQ 之前因样本不足处于暂缓训练态，现在样本足够则一次性构建真正索引
            if state.needs_train and state.index_type in ("ivf_flat", "ivf_pq"):
                min_needed = max(1 << state.pq_nbits, 32) if state.index_type == "ivf_pq" else 4
                if len(state.id_to_slot) >= min_needed:
                    self.compact(col_name)
                    total_written += len(batch)
                    continue

            state.index.add(batch_indexed)
            total_written += len(batch)

        self._maybe_auto_compact(state)
        self._persist_collection(state)
        return total_written

    # ==================== 检索与 Filtered-ANN 自适应代价路由器 ====================

    def _build_search_params(self, state: _FaissCollectionState, selector: Any | None) -> Any | None:
        faiss = self._faiss
        if state.index_type == "hnsw" and isinstance(state.index, faiss.IndexHNSW):
            params = faiss.SearchParametersHNSW()
            params.efSearch = state.hnsw_ef_search
            if selector is not None:
                params.sel = selector
            return params
        if state.index_type in ("ivf_flat", "ivf_pq") and isinstance(state.index, faiss.IndexIVF):
            params = faiss.SearchParametersIVF()
            params.nprobe = state.ivf_nprobe
            if selector is not None:
                params.sel = selector
            return params
        if selector is not None:
            return faiss.SearchParameters(sel=selector)
        return None

    def _convert_faiss_score(self, raw_score: float, metric: MetricType) -> float:
        if metric == "l2":
            return float(distance_to_similarity(raw_score, metric="l2", squared_l2=True))
        return float(raw_score)

    def _exact_subset_search(
        self,
        state: _FaissCollectionState,
        q_raw: np.ndarray,
        q_indexed: np.ndarray,
        allowed_slots: np.ndarray,
        top_k: int,
    ) -> list[VectorSearchHit]:
        """对白名单子集执行 100% 精确向量扫描（用于 Flat 或 Filtered-ANN 低选择率自适应兜底）。"""
        if len(allowed_slots) == 0:
            return []
        if state.metric == "cosine":
            sub_vecs = state.indexed_vectors[allowed_slots]
            scores = compute_similarity(q_indexed, sub_vecs, metric="cosine", assume_normalized=True)
        else:
            sub_vecs = state.raw_vectors[allowed_slots]
            scores = compute_similarity(q_raw, sub_vecs, metric=state.metric, assume_normalized=False)

        k = min(int(top_k), len(allowed_slots))
        if k < len(allowed_slots):
            part = np.argpartition(scores, -k)[-k:]
            order = part[np.argsort(scores[part])[::-1]]
        else:
            order = np.argsort(scores)[::-1]

        hits: list[VectorSearchHit] = []
        for local_i in order:
            slot = int(allowed_slots[int(local_i)])
            rid = state.slot_to_id[slot]
            hits.append(
                VectorSearchHit(
                    id=rid,
                    score=float(scores[int(local_i)]),
                    text=state.texts.get(rid, ""),
                    metadata=dict(state.metadatas.get(rid, {})),
                )
            )
        return hits

    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        top_k: int = 5,
        filters: Any = None,
        collection: str | None = None,
        adaptive_routing: bool | None = None,
        fallback_selectivity_threshold: float | None = None,
        ef_search: int | None = None,
        nprobe: int | None = None,
        **kwargs: Any,
    ) -> list[VectorSearchHit]:
        if top_k <= 0:
            return []
        state = self._get_state(collection)
        q_raw = self._prepare_vector(query_vector, expected_dim=state.dimension, normalize_for_cosine=False)
        q_indexed = l2_normalize(q_raw, dtype=np.float32) if state.metric == "cosine" else q_raw

        active_count = len(state.id_to_slot)
        if active_count == 0:
            self.last_search_info = {"route": "empty", "selectivity": 0.0, "allowed_count": 0, "active_count": 0}
            return []

        flt = self._parse_filter(filters)
        use_adaptive = self.adaptive_routing if adaptive_routing is None else bool(adaptive_routing)
        threshold = (
            self.fallback_selectivity_threshold
            if fallback_selectivity_threshold is None
            else float(fallback_selectivity_threshold)
        )

        # 覆盖单次查询级 ANN 调优参数
        orig_ef = state.hnsw_ef_search
        orig_nprobe = state.ivf_nprobe
        if ef_search is not None:
            state.hnsw_ef_search = int(ef_search)
        if nprobe is not None:
            state.ivf_nprobe = int(nprobe)

        try:
            if flt is not None:
                allowed_list = [
                    slot
                    for slot, rid in state.slot_to_id.items()
                    if flt.matches(state.metadatas.get(rid))
                ]
                allowed_slots = np.asarray(allowed_list, dtype=np.int64)
                selectivity = len(allowed_slots) / float(active_count)

                if len(allowed_slots) == 0:
                    self.last_search_info = {
                        "route": "empty_filter",
                        "selectivity": 0.0,
                        "allowed_count": 0,
                        "active_count": active_count,
                        "index_type": state.index_type,
                    }
                    return []

                # 分支 1：Flat 索引直接精确子集扫描
                if state.index_type == "flat" or state.needs_train:
                    self.last_search_info = {
                        "route": "exact_flat",
                        "selectivity": selectivity,
                        "allowed_count": int(len(allowed_slots)),
                        "active_count": active_count,
                        "index_type": state.index_type,
                    }
                    return self._exact_subset_search(state, q_raw, q_indexed, allowed_slots, top_k)

                # 分支 2：Filtered-ANN 过滤坍塌自适应代价路由器（选择率低于阈值时切换精确白名单扫描）
                if use_adaptive and selectivity < threshold:
                    self.last_search_info = {
                        "route": "adaptive_exact_fallback",
                        "selectivity": selectivity,
                        "allowed_count": int(len(allowed_slots)),
                        "active_count": active_count,
                        "index_type": state.index_type,
                        "threshold": threshold,
                    }
                    return self._exact_subset_search(state, q_raw, q_indexed, allowed_slots, top_k)

                # 分支 3：中高选择率或显式关闭自适应路由 -> FAISS 原生 IDSelectorBatch 内核级预过滤
                self.last_search_info = {
                    "route": "ann_prefilter",
                    "selectivity": selectivity,
                    "allowed_count": int(len(allowed_slots)),
                    "active_count": active_count,
                    "index_type": state.index_type,
                    "threshold": threshold,
                }
                selector = self._faiss.IDSelectorBatch(allowed_slots)
                params = self._build_search_params(state, selector)
                k = min(int(top_k), int(len(allowed_slots)))
                scores, ids = state.index.search(q_indexed.reshape(1, -1), k, params=params)
            else:
                # 无过滤检索（若存在逻辑删除墓碑，自动注入活跃槽位白名单）
                self.last_search_info = {
                    "route": "exact_flat" if state.index_type == "flat" else "ann_unfiltered",
                    "selectivity": 1.0,
                    "allowed_count": active_count,
                    "active_count": active_count,
                    "index_type": state.index_type,
                }
                selector = None
                if state.tombstone_count > 0:
                    active_arr = np.asarray(list(state.slot_to_id.keys()), dtype=np.int64)
                    selector = self._faiss.IDSelectorBatch(active_arr)
                params = self._build_search_params(state, selector)
                k = min(int(top_k), active_count)
                if params is not None:
                    scores, ids = state.index.search(q_indexed.reshape(1, -1), k, params=params)
                else:
                    scores, ids = state.index.search(q_indexed.reshape(1, -1), k)

            hits: list[VectorSearchHit] = []
            for raw_s, slot in zip(scores[0].tolist(), ids[0].tolist(), strict=False):
                if slot < 0:
                    continue
                rid = state.slot_to_id.get(int(slot))
                if rid is None:
                    continue
                hits.append(
                    VectorSearchHit(
                        id=rid,
                        score=self._convert_faiss_score(float(raw_s), state.metric),
                        text=state.texts.get(rid, ""),
                        metadata=dict(state.metadatas.get(rid, {})),
                    )
                )
            # 统一确保返回列表严格按相似度降序排列
            hits.sort(key=lambda h: h.score, reverse=True)
            return hits
        finally:
            state.hnsw_ef_search = orig_ef
            state.ivf_nprobe = orig_nprobe

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        filters: Any = None,
        doc_id: str | None = None,
        collection: str | None = None,
        physical_compact: bool = False,
    ) -> int:
        if ids is None and filters is None and doc_id is None:
            raise VectorStoreError("delete() 必须至少提供 ids、filters 或 doc_id 之一")
        col_name = self._resolve_collection(collection)
        if not self.has_collection(col_name):
            return 0
        state = self._get_state(col_name)
        if not state.id_to_slot:
            return 0

        flt = self._parse_filter(filters, doc_id=doc_id)
        id_set = set(ids) if ids is not None else None
        if id_set is not None and len(id_set) == 0 and flt is None:
            return 0

        to_delete: list[str] = []
        for rid in list(state.id_to_slot.keys()):
            match_id = (id_set is None) or (rid in id_set)
            match_flt = (flt is None) or flt.matches(state.metadatas.get(rid))
            if match_id and match_flt:
                to_delete.append(rid)

        for rid in to_delete:
            slot = state.id_to_slot.pop(rid)
            state.slot_to_id.pop(slot, None)
            state.texts.pop(rid, None)
            state.metadatas.pop(rid, None)
            state.tombstone_count += 1

        if to_delete:
            if physical_compact:
                self.compact(col_name)
            else:
                self._maybe_auto_compact(state)
                self._persist_collection(state)
        return len(to_delete)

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
        state = self._get_state(col_name)
        out: list[VectorRecord] = []
        for rid in ids:
            slot = state.id_to_slot.get(rid)
            if slot is not None:
                out.append(
                    VectorRecord(
                        id=rid,
                        vector=state.raw_vectors[slot].tolist(),
                        text=state.texts.get(rid, ""),
                        metadata=dict(state.metadatas.get(rid, {})),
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
        state = self._get_state(col_name)
        flt = self._parse_filter(filters)
        if flt is None:
            return len(state.id_to_slot)
        return sum(1 for rid in state.id_to_slot if flt.matches(state.metadatas.get(rid)))

    def stats(self, collection: str | None = None) -> dict[str, Any]:
        info = super().stats(collection=collection)
        col_name = self._resolve_collection(collection)
        if self.has_collection(col_name):
            state = self._get_state(col_name)
            info.update(
                {
                    "index_type": state.index_type,
                    "tombstones": state.tombstone_count,
                    "ntotal_slots": len(state.raw_vectors),
                    "adaptive_routing": self.adaptive_routing,
                    "fallback_selectivity_threshold": self.fallback_selectivity_threshold,
                    "last_search_info": dict(self.last_search_info),
                }
            )
        return info


__all__ = ["FaissIndexType", "FaissVectorStore"]
