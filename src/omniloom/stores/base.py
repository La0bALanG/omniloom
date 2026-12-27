"""OmniLoom 异构向量库抽象基类（BaseVectorStore）与 POSIX 安全落盘工具。

核心职责：
1. 严格实现冻结契约 `omniloom.contracts.VectorStoreProtocol`，提供统一的生命周期、上下文管理、
   维度校验、批量分片写入、`delete_by_doc_id` 幂等覆盖、`stats()`、`health_check()` 与 `list_collections()`。
2. 提供 `supports_posix_atomic_fs` 与 `resolve_posix_db_dir`，在检测到外置 exFAT/FAT32 或不支持
   硬链接/WAL 文件锁的网络卷时自动回退至本机 POSIX 临时目录，避免嵌入式数据库底层崩溃。
3. 提供跨引擎通用的元数据编码/解码辅助工具，保证任意嵌套 JSON 元数据在各引擎间无损读写。
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np

from omniloom.contracts import VectorRecord, VectorSearchHit
from omniloom.errors import DimensionMismatchError, VectorStoreError
from omniloom.stores.filters import MetadataFilter, combine_filters, parse_filter
from omniloom.vectors.metrics import MetricType, l2_normalize, normalize_metric

logger = logging.getLogger(__name__)

# 内部元数据保留键前缀，避免污染用户业务元数据
INTERNAL_ID_KEY = "_omniloom_id"
INTERNAL_TEXT_KEY = "_omniloom_text"
INTERNAL_EXTRA_META_KEY = "_omniloom_extra_json"
INTERNAL_PLACEHOLDER_KEY = "_omniloom_empty"


def supports_posix_atomic_fs(directory: Path) -> bool:
    """探测目标目录所在文件系统是否支持 POSIX 硬链接与原子文件锁（过滤 exFAT/部分网络卷）。"""
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    probe_src = directory / f".omniloom_posix_src_{os.getpid()}"
    probe_dst = directory / f".omniloom_posix_dst_{os.getpid()}"
    try:
        probe_src.write_bytes(b"ok")
        if probe_dst.exists():
            probe_dst.unlink()
        os.link(probe_src, probe_dst)
        return True
    except OSError:
        return False
    finally:
        for probe in (probe_dst, probe_src):
            try:
                if probe.exists():
                    probe.unlink()
            except OSError:
                pass


def resolve_posix_db_dir(
    path: str | Path | None,
    *,
    subname: str = "omniloom_vdb",
    env_var: str = "OMNILOOM_VDB_DIR",
) -> tuple[Path, bool]:
    """解析嵌入式向量库支持 POSIX 原子锁的持久化目录。

    Returns:
        `(resolved_dir, fell_back_to_tmp)`：
        - 若目标路径位于 ext4 / APFS / NTFS 等支持 POSIX 硬链接的本地文件系统，原样返回且 `fell_back_to_tmp=False`；
        - 若检测到外置 exFAT 或不支持硬链接的网络卷，自动回退至本机系统临时盘并设 `fell_back_to_tmp=True`。
    """
    if path is not None:
        candidate = Path(path).expanduser().resolve()
    else:
        env_dir = os.getenv(env_var)
        candidate = (Path(env_dir).expanduser().resolve() / subname) if env_dir else (Path.cwd() / ".omniloom_vdb" / subname)

    if supports_posix_atomic_fs(candidate):
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate, False

    fallback = Path(tempfile.gettempdir()) / "omniloom_posix_vdb" / subname / candidate.name
    fallback.mkdir(parents=True, exist_ok=True)
    logger.warning(
        "检测到目录 '%s' 所在文件系统不支持 POSIX 硬链接/原子锁，已自动回退至本地 POSIX 目录 '%s'",
        candidate,
        fallback,
    )
    return fallback, True


def is_native_scalar(value: Any) -> bool:
    """判断元数据值是否为所有向量库原生支持的标量类型（str / int / float / bool）。"""
    return isinstance(value, (str, int, float, bool))


def split_scalar_and_extra_metadata(metadata: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """将业务 metadata 拆分为原生标量字典（供各引擎下推过滤）与复杂嵌套扩展字典（JSON 保真）。"""
    scalars: dict[str, Any] = {}
    extras: dict[str, Any] = {}
    for k, v in (metadata or {}).items():
        if str(k).startswith("_omniloom_"):
            continue
        if v is None:
            extras[k] = None
        elif is_native_scalar(v):
            scalars[k] = v
        else:
            extras[k] = v
    return scalars, extras


def restore_metadata(raw_fields: Mapping[str, Any], *, skip_keys: frozenset[str] = frozenset()) -> dict[str, Any]:
    """从引擎返回的扁平字段字典中还原干净的用户业务 `metadata`（剔除内部保留键）。"""
    restored: dict[str, Any] = {}
    extra_raw = raw_fields.get(INTERNAL_EXTRA_META_KEY)
    if isinstance(extra_raw, str) and extra_raw:
        try:
            extra_obj = json.loads(extra_raw)
            if isinstance(extra_obj, dict):
                restored.update(extra_obj)
        except Exception:
            pass

    for k, v in raw_fields.items():
        if k in skip_keys or str(k).startswith("_omniloom_"):
            continue
        if v is not None:
            restored[k] = v
    return restored


def compute_dir_size_bytes(path: Path | None) -> int:
    """统计持久化目录或单文件所占用的真实磁盘字节数。"""
    if path is None or not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


class BaseVectorStore(ABC):
    """OmniLoom 异构向量库统一抽象基类（严格满足 `VectorStoreProtocol`）。"""

    engine_name: str = "base"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
    ) -> None:
        self.collection_name: str = collection_name or "default"
        self.dimension: int | None = int(dimension) if dimension is not None else None
        self.metric: MetricType = normalize_metric(metric)
        self.path: Path | None = Path(path).expanduser() if path is not None else None
        self._closed: bool = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ==================== 公共校验与批处理辅助 ====================

    def _resolve_collection(self, collection: str | None) -> str:
        return collection or self.collection_name

    def _validate_dimension(self, actual_dim: int, expected_dim: int | None, *, context: str = "向量") -> None:
        """强制校验向量维度一致性，不匹配时抛出 `DimensionMismatchError`。"""
        if actual_dim <= 0:
            raise DimensionMismatchError(f"{context}维度必须大于 0，当前为 {actual_dim}")
        if expected_dim is not None and actual_dim != expected_dim:
            raise DimensionMismatchError(
                f"{context}维度不匹配：期望 {expected_dim} 维，实际收到 {actual_dim} 维",
                details={"expected_dim": expected_dim, "actual_dim": actual_dim, "engine": self.engine_name},
            )

    def _prepare_vector(
        self,
        vector: Sequence[float] | np.ndarray,
        *,
        expected_dim: int | None = None,
        normalize_for_cosine: bool = False,
        context: str = "查询向量",
    ) -> np.ndarray:
        """将单条向量转为 C-contiguous `float32` 1D 数组并完成有限性与维度校验。"""
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if not np.isfinite(arr).all():
            raise VectorStoreError(f"{context}包含 NaN 或 Inf 非有限数值")
        self._validate_dimension(int(arr.shape[0]), expected_dim, context=context)
        if normalize_for_cosine:
            arr = l2_normalize(arr, dtype=np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _prepare_record_matrix(
        self,
        records: Sequence[VectorRecord],
        *,
        expected_dim: int | None = None,
        normalize_for_cosine: bool = False,
    ) -> np.ndarray:
        """校验一批 `VectorRecord` 的向量形状、有限性与维度，返回 `(N, D)` float32 矩阵。"""
        if not records:
            return np.empty((0, expected_dim or 0), dtype=np.float32)

        first = np.asarray(records[0].vector, dtype=np.float32).reshape(-1)
        inferred_dim = int(first.shape[0])
        target_dim = expected_dim if expected_dim is not None else inferred_dim
        self._validate_dimension(inferred_dim, target_dim, context="写入记录[0]")

        mat = np.empty((len(records), target_dim), dtype=np.float32)
        for idx, rec in enumerate(records):
            if not rec.id or not isinstance(rec.id, str):
                raise VectorStoreError(f"第 {idx} 条记录的 id 必须为非空字符串")
            vec = np.asarray(rec.vector, dtype=np.float32).reshape(-1)
            self._validate_dimension(int(vec.shape[0]), target_dim, context=f"写入记录[{rec.id}]")
            if not np.isfinite(vec).all():
                raise VectorStoreError(f"写入记录[{rec.id}]的向量包含 NaN 或 Inf")
            mat[idx] = vec

        if normalize_for_cosine:
            mat = l2_normalize(mat, dtype=np.float32)
        return np.ascontiguousarray(mat, dtype=np.float32)

    @staticmethod
    def _iter_batches(records: Sequence[VectorRecord], batch_size: int) -> Iterator[Sequence[VectorRecord]]:
        """将记录序列按 `batch_size` 切片为连续批次。"""
        step = max(int(batch_size), 1)
        for start in range(0, len(records), step):
            yield records[start : start + step]

    @staticmethod
    def _parse_filter(filters: Any, *, doc_id: str | None = None) -> MetadataFilter | None:
        return combine_filters(parse_filter(filters), doc_id=doc_id)

    # ==================== 统一标准抽象接口 ====================

    @abstractmethod
    def create_collection(
        self,
        name: str | None = None,
        dimension: int | None = None,
        *,
        metric: str = "cosine",
        recreate: bool = False,
        **kwargs: Any,
    ) -> None:
        """创建目标集合/表/索引；当 `recreate=True` 时先删后建。"""

    @abstractmethod
    def has_collection(self, name: str | None = None) -> bool:
        """判断目标集合是否已存在。"""

    @abstractmethod
    def drop_collection(self, name: str | None = None) -> None:
        """删除目标集合及其全部数据（若不存在应幂等静默返回）。"""

    @abstractmethod
    def list_collections(self) -> list[str]:
        """列出当前存储实例中全部已创建的集合名称。"""

    @abstractmethod
    def upsert(
        self,
        records: Sequence[VectorRecord],
        *,
        collection: str | None = None,
        batch_size: int = 256,
    ) -> int:
        """批量幂等写入或按 `id` 覆盖更新记录，返回实际写入条数。"""

    @abstractmethod
    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        top_k: int = 5,
        filters: Any = None,
        collection: str | None = None,
        **kwargs: Any,
    ) -> list[VectorSearchHit]:
        """执行带可选标量预过滤的 Top-K 语义检索。

        返回列表**严格按 `score` 相似度降序排列（越大越相关）**。
        """

    @abstractmethod
    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        filters: Any = None,
        doc_id: str | None = None,
        collection: str | None = None,
    ) -> int:
        """按主键列表、标量过滤条件或 `doc_id` 删除记录，返回删除条数。"""

    def delete_by_doc_id(self, doc_id: str, *, collection: str | None = None) -> int:
        """按源文档 `doc_id` 幂等删除全部历史切片（供重复入库覆盖更新使用）。"""
        return self.delete(doc_id=doc_id, collection=collection)

    @abstractmethod
    def get(
        self,
        ids: Sequence[str],
        *,
        collection: str | None = None,
    ) -> list[VectorRecord]:
        """按业务主键批量精确回查完整 `VectorRecord`（含向量、文本与元数据）。"""

    @abstractmethod
    def count(
        self,
        *,
        filters: Any = None,
        collection: str | None = None,
    ) -> int:
        """统计集合中全部或满足标量过滤条件的记录总数。"""

    def stats(self, collection: str | None = None) -> dict[str, Any]:
        """返回当前集合的统计诊断信息（引擎、集合、维度、度量、条数、磁盘占用等）。"""
        col = self._resolve_collection(collection)
        exists = self.has_collection(col)
        return {
            "engine": self.engine_name,
            "collection": col,
            "exists": exists,
            "count": self.count(collection=col) if exists else 0,
            "dimension": self.dimension,
            "metric": self.metric,
            "path": str(self.path) if self.path is not None else None,
            "disk_bytes": compute_dir_size_bytes(self.path),
            "collections": self.list_collections(),
        }

    def health_check(self) -> dict[str, Any]:
        """检查底层存储健康状态与可达性。"""
        try:
            cols = self.list_collections()
            return {
                "status": "ok",
                "engine": self.engine_name,
                "collection": self.collection_name,
                "collections_count": len(cols),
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
        """释放底层文件句柄或网络连接池（幂等安全）。"""
        self._closed = True


__all__ = [
    "INTERNAL_ID_KEY",
    "INTERNAL_TEXT_KEY",
    "INTERNAL_EXTRA_META_KEY",
    "INTERNAL_PLACEHOLDER_KEY",
    "supports_posix_atomic_fs",
    "resolve_posix_db_dir",
    "is_native_scalar",
    "split_scalar_and_extra_metadata",
    "restore_metadata",
    "compute_dir_size_bytes",
    "BaseVectorStore",
]
