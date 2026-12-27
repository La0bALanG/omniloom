"""向量量化压缩与过采样重打分工具（SQ8 标量 8-bit 4× 压缩 & BQ 1-bit 32× 压缩）。

设计要点：
1. 纯 NumPy 实现，零第三方重依赖，可在任意 CPU 环境中独立运行与序列化。
2. `SQ8Quantizer`：采用逐维仿射量化将 float32（4 字节）压缩为 uint8（1 字节），实现约 4× 内存压缩与 >99% Recall 保持。
3. `BinaryQuantizer`：提取符号位并用 `np.packbits` 紧凑位打包为每 8 维 1 字节，实现 32× 内存压缩；
   提供基于 256 项 POPCNT 查找表的矢量化汉明距离粗排，以及 `rescore()` 两阶段“过采样粗排 + 原始向量精确重打分”。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from omniloom.vectors.metrics import compute_similarity, l2_normalize

# 预计算 0~255 每个 uint8 字节中置位 bit 数量（POPCNT 查找表），用于纯 NumPy 高速计算汉明距离
_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class SQ8Quantizer:
    """标量 8-bit 量化器（Scalar Quantization INT8/UINT8，理论 4× 向量内存压缩）。"""

    def __init__(self, *, per_dimension: bool = True, quantile_clip: float | None = None) -> None:
        """初始化 SQ8 量化器。

        Args:
            per_dimension: 是否按每个特征维度独立统计 min/max 量化区间（默认 True，精度显著更高）。
            quantile_clip: 可选离群值分位裁剪（如 0.001 表示按 [0.1%, 99.9%] 裁剪极端离群点），默认 None。
        """
        if quantile_clip is not None and not (0.0 < quantile_clip < 0.5):
            raise ValueError(f"quantile_clip 必须位于 (0, 0.5) 之间，当前为 {quantile_clip}")
        self.per_dimension = per_dimension
        self.quantile_clip = quantile_clip
        self.dim: int | None = None
        self._min: np.ndarray | None = None
        self._scale: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        """量化区间是否已完成拟合。"""
        return self._min is not None and self._scale is not None and self.dim is not None

    def fit(self, vectors: Sequence[Sequence[float]] | np.ndarray) -> SQ8Quantizer:
        """基于训练样本学习标量量化区间参数（min 与 scale）。"""
        mat = np.asarray(vectors, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
            raise ValueError("SQ8Quantizer.fit 需要非空二维向量矩阵 (N, D)")
        if not np.isfinite(mat).all():
            raise ValueError("训练向量包含 NaN 或 Inf")

        axis = 0 if self.per_dimension else None
        if self.quantile_clip is not None:
            low = np.quantile(mat, self.quantile_clip, axis=axis)
            high = np.quantile(mat, 1.0 - self.quantile_clip, axis=axis)
        else:
            low = np.min(mat, axis=axis)
            high = np.max(mat, axis=axis)

        low_arr = np.broadcast_to(np.asarray(low, dtype=np.float64), (mat.shape[1],)).copy()
        high_arr = np.broadcast_to(np.asarray(high, dtype=np.float64), (mat.shape[1],)).copy()
        span = high_arr - low_arr
        # 若某一维所有样本取值相同（跨度极小），用 1.0 占位避免后续除零
        scale = np.where(span > 1e-12, span / 255.0, 1.0)

        self.dim = int(mat.shape[1])
        self._min = low_arr
        self._scale = scale
        return self

    def encode(self, vectors: Sequence[float] | Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """将 float32/float64 向量量化编码为紧凑 `uint8` 数组。"""
        if not self.is_fitted or self._min is None or self._scale is None:
            raise RuntimeError("SQ8Quantizer 尚未 fit，请先调用 fit() 或 fit_encode()")
        arr = np.asarray(vectors, dtype=np.float64)
        was_1d = arr.ndim == 1
        mat = arr.reshape(1, -1) if was_1d else arr
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise ValueError(f"输入向量维度 {mat.shape[-1]} 与拟合维度 {self.dim} 不一致")

        scaled = np.rint((mat - self._min) / self._scale)
        codes = np.ascontiguousarray(np.clip(scaled, 0.0, 255.0).astype(np.uint8))
        return codes[0] if was_1d else codes

    def fit_encode(self, vectors: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """一次性完成区间拟合与编码。"""
        return self.fit(vectors).encode(vectors)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """将 `uint8` 量化编码反量化还原为近似 `float32` 向量。"""
        if not self.is_fitted or self._min is None or self._scale is None:
            raise RuntimeError("SQ8Quantizer 尚未 fit，无法执行反量化")
        arr = np.asarray(codes, dtype=np.float64)
        was_1d = arr.ndim == 1
        mat = arr.reshape(1, -1) if was_1d else arr
        if mat.ndim != 2 or mat.shape[1] != self.dim:
            raise ValueError(f"编码维度 {mat.shape[-1]} 与拟合维度 {self.dim} 不一致")

        restored = mat * self._scale + self._min
        out = np.ascontiguousarray(restored.astype(np.float32))
        return out[0] if was_1d else out

    def search(
        self,
        query: Sequence[float] | np.ndarray,
        codes: np.ndarray,
        *,
        top_k: int = 10,
        metric: str = "cosine",
    ) -> tuple[np.ndarray, np.ndarray]:
        """在 SQ8 量化向量底库上执行近似相似度检索，返回降序 `(scores, indices)`。"""
        if top_k <= 0 or codes.shape[0] == 0:
            return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)
        decoded = self.decode(codes)
        scores = compute_similarity(query, decoded, metric=metric, assume_normalized=False)
        k = min(top_k, len(scores))
        # argpartition 在大库上 O(N) 筛选前 k 个后再精确降序排序
        if k < len(scores):
            part = np.argpartition(scores, -k)[-k:]
            order = part[np.argsort(scores[part])[::-1]]
        else:
            order = np.argsort(scores)[::-1]
        return scores[order], order.astype(np.int64)

    def compression_ratio(self, dim: int | None = None) -> float:
        """计算相对于 float32 的内存压缩比（标量 8-bit 理论恒为 4.0×）。"""
        d = dim or self.dim
        if not d or d <= 0:
            return 4.0
        return float((d * 4) / d)

    def state_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的量化器参数状态。"""
        if not self.is_fitted or self._min is None or self._scale is None:
            raise RuntimeError("SQ8Quantizer 尚未 fit，无法导出状态")
        return {
            "per_dimension": self.per_dimension,
            "quantile_clip": self.quantile_clip,
            "dim": self.dim,
            "min": self._min.tolist(),
            "scale": self._scale.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> SQ8Quantizer:
        """从状态字典恢复已拟合的 SQ8Quantizer 实例。"""
        obj = cls(
            per_dimension=bool(state.get("per_dimension", True)),
            quantile_clip=state.get("quantile_clip"),
        )
        obj.dim = int(state["dim"])
        obj._min = np.asarray(state["min"], dtype=np.float64)
        obj._scale = np.asarray(state["scale"], dtype=np.float64)
        return obj


class BinaryQuantizer:
    """1-bit 二进制向量量化器（32× 热内存压缩 + 汉明距离粗排 + 过采样原向量重打分）。"""

    def __init__(
        self,
        *,
        dim: int | None = None,
        threshold: float | np.ndarray = 0.0,
        use_mean_threshold: bool = False,
    ) -> None:
        """初始化 1-bit 二进制量化器。

        Args:
            dim: 原始浮点向量维度（可选，首次 `fit` 或 `encode` 时自动推导）。
            threshold: 二值化阈值（默认 0.0，即按符号位 `x > 0` 映射为 1，否则为 0）。
            use_mean_threshold: 调用 `fit()` 时是否按训练分布逐维均值作为阈值（对非零均值模型有益）。
        """
        self.dim = dim
        self.use_mean_threshold = use_mean_threshold
        self._threshold: float | np.ndarray = threshold

    def fit(self, vectors: Sequence[Sequence[float]] | np.ndarray) -> BinaryQuantizer:
        """记录向量维度，并在 `use_mean_threshold=True` 时学习逐维均值阈值。"""
        mat = np.asarray(vectors, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
            raise ValueError("BinaryQuantizer.fit 需要非空二维向量矩阵 (N, D)")
        self.dim = int(mat.shape[1])
        if self.use_mean_threshold:
            self._threshold = np.mean(mat, axis=0)
        return self

    def encode(self, vectors: Sequence[float] | Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """将浮点向量二值化并按每 8 维 1 字节位打包为 `uint8` 紧凑矩阵（体积直降 32×）。"""
        arr = np.asarray(vectors, dtype=np.float64)
        was_1d = arr.ndim == 1
        mat = arr.reshape(1, -1) if was_1d else arr
        if mat.ndim != 2 or mat.shape[1] == 0:
            raise ValueError("输入向量必须为非空 1D 或 2D 数组")
        if not np.isfinite(mat).all():
            raise ValueError("输入向量包含 NaN 或 Inf")

        if self.dim is None:
            self.dim = int(mat.shape[1])
        elif mat.shape[1] != self.dim:
            raise ValueError(f"输入向量维度 {mat.shape[1]} 与量化器维度 {self.dim} 不一致")

        bits = (mat > self._threshold).astype(np.uint8)
        packed = np.ascontiguousarray(np.packbits(bits, axis=1))
        return packed[0] if was_1d else packed

    def decode(self, packed: np.ndarray, *, normalize: bool = False) -> np.ndarray:
        """将位打包 `uint8` 还原为双极性 `{-1.0, +1.0}` 浮点向量。"""
        if self.dim is None:
            raise RuntimeError("BinaryQuantizer 维度未知，请先指定 dim 或调用 encode()/fit()")
        arr = np.asarray(packed, dtype=np.uint8)
        was_1d = arr.ndim == 1
        mat = arr.reshape(1, -1) if was_1d else arr
        unpacked = np.unpackbits(mat, axis=1)[:, : self.dim]
        bipolar = np.where(unpacked > 0, 1.0, -1.0).astype(np.float32)
        if normalize:
            bipolar = l2_normalize(bipolar, dtype=np.float32)
        return bipolar[0] if was_1d else np.ascontiguousarray(bipolar)

    @staticmethod
    def hamming_distance(query_packed: np.ndarray, corpus_packed: np.ndarray) -> np.ndarray:
        """计算单条或多条打包二进制向量与底库的精确汉明距离（不同 bit 数）。"""
        q = np.asarray(query_packed, dtype=np.uint8)
        c = np.asarray(corpus_packed, dtype=np.uint8)
        q_1d = q.ndim == 1
        q2 = q.reshape(1, -1) if q_1d else q
        c2 = c.reshape(1, -1) if c.ndim == 1 else c
        if q2.shape[1] != c2.shape[1]:
            raise ValueError(f"打包字节长度不匹配：query={q2.shape[1]}, corpus={c2.shape[1]}")
        if c2.shape[0] == 0:
            return np.empty((0,), dtype=np.int32) if q_1d else np.empty((q2.shape[0], 0), dtype=np.int32)

        # 按位异或后通过 256 项 POPCNT 表统计置位数量
        if q2.shape[0] == 1:
            xor_bytes = np.bitwise_xor(c2, q2[0])
            dists = _POPCNT_LUT[xor_bytes].sum(axis=1, dtype=np.int32)
            return dists if q_1d else dists.reshape(1, -1)

        out = np.empty((q2.shape[0], c2.shape[0]), dtype=np.int32)
        for i in range(q2.shape[0]):
            xor_bytes = np.bitwise_xor(c2, q2[i])
            out[i] = _POPCNT_LUT[xor_bytes].sum(axis=1, dtype=np.int32)
        return out

    def search(
        self,
        query: Sequence[float] | np.ndarray,
        corpus_packed: np.ndarray,
        *,
        top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """在 1-bit 二进制索引上执行高速汉明粗排，返回按相似度估计降序排列的 `(scores, indices)`。

        相似度估计公式：`score = 1.0 - 2.0 * hamming / dim`（范围 `[-1.0, 1.0]`，越大越相似）。
        """
        n = int(corpus_packed.shape[0])
        if top_k <= 0 or n == 0:
            return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)

        q_arr = np.asarray(query)
        q_packed = q_arr if q_arr.dtype == np.uint8 else self.encode(q_arr)
        eff_dim = self.dim or int(corpus_packed.shape[1] * 8)

        hamming = self.hamming_distance(q_packed, corpus_packed)
        k = min(top_k, n)
        if k < n:
            part = np.argpartition(hamming, k - 1)[:k]
            order = part[np.argsort(hamming[part])]
        else:
            order = np.argsort(hamming)
        scores = 1.0 - (2.0 * hamming[order].astype(np.float64) / float(eff_dim))
        return scores, order.astype(np.int64)

    def rescore(
        self,
        query: Sequence[float] | np.ndarray,
        corpus_packed: np.ndarray,
        original_vectors: np.ndarray,
        *,
        top_k: int = 10,
        oversample: int = 4,
        metric: str = "cosine",
        assume_normalized: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """两阶段二进制粗排 + 过采样原精度浮点重打分（兼顾 32× 热内存压缩与高 Recall）。

        1. 第一阶段：在 1-bit 紧凑位数组上按汉明距离高速召回 `top_k * oversample` 个候选；
        2. 第二阶段：仅按候选下标随机读取少量原精度浮点向量，计算精确相似度并重排输出最终 Top-K。
        """
        n = int(corpus_packed.shape[0])
        if n != int(original_vectors.shape[0]):
            raise ValueError(
                f"打包向量条数 ({n}) 与原始浮点向量条数 ({original_vectors.shape[0]}) 不一致"
            )
        if top_k <= 0 or n == 0:
            return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.int64)

        cand_k = min(n, max(top_k * max(int(oversample), 1), top_k))
        _, cand_indices = self.search(query, corpus_packed, top_k=cand_k)
        cand_vecs = original_vectors[cand_indices]
        exact_scores = compute_similarity(
            query,
            cand_vecs,
            metric=metric,
            assume_normalized=assume_normalized,
        )
        final_k = min(top_k, len(cand_indices))
        local_order = np.argsort(exact_scores)[::-1][:final_k]
        return exact_scores[local_order], cand_indices[local_order].astype(np.int64)

    def compression_ratio(self, dim: int | None = None) -> float:
        """计算相对于 float32 的精确内存压缩比（高维为 8 的倍数时精确等于 32.0×）。"""
        d = dim or self.dim
        if not d or d <= 0:
            return 32.0
        packed_bytes = (d + 7) // 8
        return float((d * 4) / packed_bytes)

    def state_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的量化器配置。"""
        threshold_val: float | list[float]
        if isinstance(self._threshold, np.ndarray):
            threshold_val = self._threshold.tolist()
        else:
            threshold_val = float(self._threshold)
        return {
            "dim": self.dim,
            "use_mean_threshold": self.use_mean_threshold,
            "threshold": threshold_val,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> BinaryQuantizer:
        """从状态字典恢复 BinaryQuantizer 实例。"""
        raw_t = state.get("threshold", 0.0)
        threshold: float | np.ndarray = np.asarray(raw_t, dtype=np.float64) if isinstance(raw_t, list) else float(raw_t)
        return cls(
            dim=int(state["dim"]) if state.get("dim") is not None else None,
            threshold=threshold,
            use_mean_threshold=bool(state.get("use_mean_threshold", False)),
        )


__all__ = [
    "SQ8Quantizer",
    "BinaryQuantizer",
]
