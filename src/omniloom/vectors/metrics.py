"""向量相似度度量、float64 安全 L2 归一化与 MRL 弹性降维工具集。

设计要点：
1. 所有范数、点积与欧氏距离计算默认在 float64 中间精度执行，避免高维向量累积误差与特定 BLAS 平台的虚假浮点警告。
2. `mrl_truncate` 在截断 Matryoshka (MRL) 前缀维度后默认自动重新执行 L2 归一化，杜绝“截断后未重归一化导致内积与余弦失配”的生产陷阱。
3. 统一距离与相似度换算口径：OmniLoom 全栈检索分值严格遵守“越大越相关”语义。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, overload

import numpy as np

MetricType = Literal["cosine", "ip", "l2"]

_METRIC_ALIASES: dict[str, MetricType] = {
    "cosine": "cosine",
    "cos": "cosine",
    "ip": "ip",
    "dot": "ip",
    "inner_product": "ip",
    "dot_product": "ip",
    "l2": "l2",
    "euclidean": "l2",
    "euclid": "l2",
}


def normalize_metric(metric: str) -> MetricType:
    """将各种度量名称规范化为标准度量标识（`cosine` / `ip` / `l2`）。"""
    key = (metric or "cosine").strip().lower()
    if key not in _METRIC_ALIASES:
        supported = ", ".join(sorted({"cosine", "ip", "l2"}))
        raise ValueError(f"不支持的距离度量 '{metric}'，仅支持：{supported}")
    return _METRIC_ALIASES[key]


def _as_float64_array(vectors: Sequence[float] | Sequence[Sequence[float]] | np.ndarray) -> tuple[np.ndarray, bool]:
    """将 1D 或 2D 向量输入安全转换为 float64 二维矩阵，并返回原始是否为 1D 标记。"""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size == 0:
            raise ValueError("输入向量不能为空")
        return arr.reshape(1, -1), True
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("输入向量维度不能为 0")
        return arr, False
    raise ValueError(f"输入向量必须为 1D 或 2D 数组，当前维度 ndim={arr.ndim}")


def l2_normalize(
    vectors: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    eps: float = 1e-12,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """使用 float64 精度对 1D/2D 向量执行安全 L2 单位归一化。

    对零向量（范数小于 `eps`）保持零值而非产生 NaN/Inf，输出保证为 C 连续数组。
    """
    mat64, was_1d = _as_float64_array(vectors)
    if mat64.shape[0] == 0:
        out_empty = np.empty(mat64.shape, dtype=dtype)
        return np.ascontiguousarray(out_empty)

    if not np.isfinite(mat64).all():
        raise ValueError("输入向量包含 NaN 或 Inf 非有限数值")

    # 在 float64 精度下计算每行 L2 模长，防止高维平方和溢出或精度损失
    norms = np.linalg.norm(mat64, axis=1, keepdims=True)
    # 零向量保留 0.0，其余行按安全裁剪后的模长缩放为单位长度
    safe_norms = np.where(norms > eps, norms, 1.0)
    normalized = np.where(norms > eps, mat64 / safe_norms, 0.0)
    out = np.ascontiguousarray(normalized.astype(dtype, copy=False))
    return out[0] if was_1d else out


def mrl_truncate(
    vectors: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    target_dim: int,
    *,
    normalize: bool = True,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Matryoshka Representation Learning (MRL) 弹性前缀截断与重归一化。

    Args:
        vectors: 原始高维 1D `(D,)` 或 2D `(N, D)` 向量。
        target_dim: 目标截断维度，需满足 `1 <= target_dim <= D`。
        normalize: 截断后是否立即重新执行 L2 单位归一化（强烈建议保持 True）。
        dtype: 返回数组精度，默认为 `np.float32`。
    """
    if target_dim <= 0:
        raise ValueError(f"target_dim 必须为正整数，当前为 {target_dim}")
    mat64, was_1d = _as_float64_array(vectors)
    orig_dim = mat64.shape[1]
    if target_dim > orig_dim:
        raise ValueError(f"目标截断维度 target_dim={target_dim} 不能大于原始维度 {orig_dim}")

    truncated = mat64[:, :target_dim]
    if normalize:
        out = l2_normalize(truncated, dtype=dtype)
    else:
        out = np.ascontiguousarray(truncated.astype(dtype, copy=False))
    return out[0] if was_1d else out


def inner_product(
    query: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    corpus: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """在 float64 精度下批量计算内积（Inner Product）。

    - query 为 1D `(D,)`、corpus 为 2D `(N, D)` 时返回 `(N,)`；
    - query 为 2D `(Q, D)`、corpus 为 2D `(N, D)` 时返回 `(Q, N)`。
    """
    q64, q_1d = _as_float64_array(query)
    c64, c_1d = _as_float64_array(corpus)
    if q64.shape[1] != c64.shape[1]:
        raise ValueError(f"向量维度不匹配：query={q64.shape[1]}, corpus={c64.shape[1]}")
    if c64.shape[0] == 0:
        return np.empty((0,), dtype=np.float64) if q_1d else np.empty((q64.shape[0], 0), dtype=np.float64)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        scores = q64 @ c64.T
    if q_1d and c_1d:
        return scores[0, 0:1].reshape(())
    if q_1d:
        return scores[0]
    if c_1d:
        return scores[:, 0]
    return scores


def cosine_similarity(
    query: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    corpus: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    assume_normalized: bool = False,
) -> np.ndarray:
    """批量计算余弦相似度（范围 `[-1.0, 1.0]`，越大越相似）。"""
    q64, q_1d = _as_float64_array(query)
    c64, c_1d = _as_float64_array(corpus)
    if q64.shape[1] != c64.shape[1]:
        raise ValueError(f"向量维度不匹配：query={q64.shape[1]}, corpus={c64.shape[1]}")
    if c64.shape[0] == 0:
        return np.empty((0,), dtype=np.float64) if q_1d else np.empty((q64.shape[0], 0), dtype=np.float64)

    if not assume_normalized:
        q64 = l2_normalize(q64, dtype=np.float64)
        c64 = l2_normalize(c64, dtype=np.float64)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sims = np.clip(q64 @ c64.T, -1.0, 1.0)
    if q_1d and c_1d:
        return sims[0, 0:1].reshape(())
    if q_1d:
        return sims[0]
    if c_1d:
        return sims[:, 0]
    return sims


def l2_distance(
    query: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    corpus: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    squared: bool = False,
) -> np.ndarray:
    """批量计算欧氏 L2 距离（`squared=True` 返回平方 L2 距离，越小越相似）。"""
    q64, q_1d = _as_float64_array(query)
    c64, c_1d = _as_float64_array(corpus)
    if q64.shape[1] != c64.shape[1]:
        raise ValueError(f"向量维度不匹配：query={q64.shape[1]}, corpus={c64.shape[1]}")
    if c64.shape[0] == 0:
        return np.empty((0,), dtype=np.float64) if q_1d else np.empty((q64.shape[0], 0), dtype=np.float64)

    # 利用 ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b 兼顾批量效率与内存占用，对极小矩阵也可直接作差
    if q64.shape[0] * c64.shape[0] <= 200_000:
        diff = q64[:, None, :] - c64[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
    else:
        q_norm_sq = np.sum(q64 * q64, axis=1, keepdims=True)
        c_norm_sq = np.sum(c64 * c64, axis=1, keepdims=True).T
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            dist_sq = np.maximum(q_norm_sq + c_norm_sq - 2.0 * (q64 @ c64.T), 0.0)

    dist = dist_sq if squared else np.sqrt(np.maximum(dist_sq, 0.0))
    if q_1d and c_1d:
        return dist[0, 0:1].reshape(())
    if q_1d:
        return dist[0]
    if c_1d:
        return dist[:, 0]
    return dist


@overload
def l2_distance_to_similarity(distance: float, *, squared: bool = False) -> float: ...


@overload
def l2_distance_to_similarity(distance: np.ndarray, *, squared: bool = False) -> np.ndarray: ...


def l2_distance_to_similarity(distance: float | np.ndarray, *, squared: bool = False) -> float | np.ndarray:
    """将欧氏距离单调映射为 `(0, 1]` 区间相似度分值：`1 / (1 + d)`（距离为 0 时等于 1.0）。"""
    if isinstance(distance, np.ndarray):
        d = np.maximum(distance.astype(np.float64), 0.0)
        if squared:
            d = np.sqrt(d)
        return 1.0 / (1.0 + d)
    d_val = max(float(distance), 0.0)
    if squared:
        d_val = math.sqrt(d_val)
    return 1.0 / (1.0 + d_val)


def distance_to_similarity(
    distance: float | np.ndarray,
    metric: str = "cosine",
    *,
    squared_l2: bool = False,
    cosine_is_distance: bool = True,
    ip_is_distance: bool = False,
) -> float | np.ndarray:
    """将不同向量库返回的距离或原始得分统一换算为“越大越相关”的相似度分值。

    各度量约定：
    - `cosine`: 若底层返回余弦距离 `1 - cos_sim`（如 Chroma/LanceDB/Redis），设 `cosine_is_distance=True` -> `1 - d`；
      若底层直接返回余弦相似度（如 Qdrant/Milvus/FAISS），设 `cosine_is_distance=False` -> 原值。
    - `ip`: 若底层返回 `1 - dot`（如 Chroma/LanceDB/Redis），设 `ip_is_distance=True` -> `1 - d`；
      否则直接返回内积原值。
    - `l2`: 若底层返回平方 L2 距离（如 FAISS/Milvus/Chroma/LanceDB/Redis），设 `squared_l2=True` -> `1 / (1 + sqrt(d))`；
      若返回欧氏距离（如 Qdrant EUCLID），设 `squared_l2=False` -> `1 / (1 + d)`。
    """
    m = normalize_metric(metric)
    if m == "cosine":
        if cosine_is_distance:
            return 1.0 - distance
        return distance if isinstance(distance, np.ndarray) else float(distance)
    if m == "ip":
        if ip_is_distance:
            return 1.0 - distance
        return distance if isinstance(distance, np.ndarray) else float(distance)
    return l2_distance_to_similarity(distance, squared=squared_l2)


def similarity_to_distance(similarity: float | np.ndarray, metric: str = "cosine") -> float | np.ndarray:
    """将统一相似度分值逆变换回标准距离口径（`cosine -> 1 - s`, `ip -> -s`, `l2 -> (1/s) - 1`）。"""
    m = normalize_metric(metric)
    if m == "cosine":
        return 1.0 - similarity
    if m == "ip":
        return -similarity
    if isinstance(similarity, np.ndarray):
        clipped = np.clip(similarity.astype(np.float64), 1e-12, 1.0)
        return (1.0 / clipped) - 1.0
    s_val = min(max(float(similarity), 1e-12), 1.0)
    return (1.0 / s_val) - 1.0


def compute_similarity(
    query: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    corpus: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    metric: str = "cosine",
    assume_normalized: bool = False,
) -> np.ndarray:
    """按统一相似度语义（越大越相关）批量计算 query 与 corpus 的相关性分值。"""
    m = normalize_metric(metric)
    if m == "cosine":
        return cosine_similarity(query, corpus, assume_normalized=assume_normalized)
    if m == "ip":
        return inner_product(query, corpus)
    dists = l2_distance(query, corpus, squared=False)
    return l2_distance_to_similarity(dists, squared=False)


__all__ = [
    "MetricType",
    "normalize_metric",
    "l2_normalize",
    "mrl_truncate",
    "cosine_similarity",
    "inner_product",
    "l2_distance",
    "l2_distance_to_similarity",
    "distance_to_similarity",
    "similarity_to_distance",
    "compute_similarity",
]
