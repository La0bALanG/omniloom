"""OmniLoom 向量计算与压缩子包（相似度度量、L2 归一化、MRL 截断、SQ8/BQ 量化）。"""

from __future__ import annotations

from omniloom.vectors.metrics import (
    MetricType,
    compute_similarity,
    cosine_similarity,
    distance_to_similarity,
    inner_product,
    l2_distance,
    l2_distance_to_similarity,
    l2_normalize,
    mrl_truncate,
    normalize_metric,
    similarity_to_distance,
)
from omniloom.vectors.quantization import BinaryQuantizer, SQ8Quantizer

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
    "SQ8Quantizer",
    "BinaryQuantizer",
]
