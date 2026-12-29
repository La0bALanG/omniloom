r"""多路融合分数校准、WeKnora MMR 多样性重选、时效权威治理、父段回溯与 ACL 元数据过滤引擎。

核心能力（企业级全场景检索融合与治理底座）：
1. 统一元数据过滤 `matches_filters`：原生支持分层 ACL 权限上限（`max_access_level`）、精确值、集合成员与范围条件；
2. 四大分布校准与融合算子：Min-Max（Bruch CC）、Qdrant DBSF（$\mu \pm 3\sigma$ 截断）、Z-Score+Sigmoid 与无参数 RRF；
3. WeKnora 风格最大边际相关性 `mmr_select`：兼顾高相关与近重复驱逐，支持单文档配额 `max_per_doc` 限流与缺向量平滑回退；
4. 时效指数半衰期衰减与 RAGFlow 文档权威度联合治理 `apply_time_authority_governance`（内置历史/旧版意图自动豁免）；
5. Parent-Child / Auto-Merging 上下文回溯 `expand_parent_context`：小片精准命中、完整父段无损回溯并自动合并同父兄弟片。
"""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any

import numpy as np

from omniloom.retrieval.schema import (
    ACCESS_LEVEL_RANK,
    RetrievalDocument,
    RetrievalHit,
)

# 历史追溯意图关键词（命中时自动豁免时间衰减与废止惩罚，避免误压用户指名查询的历史旧文档）
_HISTORICAL_KEYWORDS: tuple[str, ...] = (
    "2024",
    "2023",
    "2022",
    "2021",
    "2020",
    "旧版",
    "老版",
    "废止",
    "已废止",
    "历史",
    "以前",
    "过往",
    "历年",
)

# 匹配 4 位公历年份（用于对比 reference_date.year 判定显式历史年份追溯意图）
_YEAR_PATTERN = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")

# 缺失属性哨兵对象
_MISSING = object()


# ==============================================================================
# 1. 统一结构化元数据与分层 ACL 权限过滤器
# ==============================================================================
def _resolve_doc_field(doc: RetrievalDocument, field_name: str) -> Any:
    """优先从 `RetrievalDocument` 顶层字段读取值，不存在时回退至 `doc.metadata`。"""
    val = getattr(doc, field_name, _MISSING)
    if val is not _MISSING:
        return val
    return doc.metadata.get(field_name, _MISSING)


def _compare_values(actual: Any, expected: Any, op: str) -> bool:
    """执行类型安全的精确、范围与成员比较。"""
    if actual is _MISSING or actual is None:
        return False

    if op == "eq":
        if isinstance(actual, (int, float)) and isinstance(expected, str):
            try:
                return float(actual) == float(expected)
            except ValueError:
                return str(actual) == expected
        return actual == expected

    if op == "ne":
        return not _compare_values(actual, expected, "eq")

    if op == "in":
        if isinstance(expected, (list, tuple, set, frozenset)):
            return any(_compare_values(actual, item, "eq") for item in expected)
        return _compare_values(actual, expected, "eq")

    if op == "not_in":
        return not _compare_values(actual, expected, "in")

    # 数值/字符串可比较范围运算（gt / gte / lt / lte）
    try:
        lhs: Any = actual
        rhs: Any = expected
        if isinstance(actual, (int, float)) and isinstance(expected, str):
            rhs = float(expected)
        elif isinstance(actual, str) and isinstance(expected, (int, float)):
            lhs = float(actual)
        if op == "gt":
            return bool(lhs > rhs)
        if op == "gte":
            return bool(lhs >= rhs)
        if op == "lt":
            return bool(lhs < rhs)
        if op == "lte":
            return bool(lhs <= rhs)
    except (TypeError, ValueError):
        return False
    return False


def _match_condition(actual: Any, condition: Any) -> bool:
    """支持单值精确匹配、列表/集合成员匹配与声明式范围操作符字典匹配。"""
    if isinstance(condition, dict):
        for raw_op, target in condition.items():
            if target is None:
                continue
            op = raw_op.lstrip("$").lower()
            if op in ("eq", "ne", "gt", "gte", "lt", "lte", "in", "not_in"):
                if not _compare_values(actual, target, op):
                    return False
            else:
                # 未知操作符按精确比较兜底，避免静默放行
                if not _compare_values(actual, target, "eq"):
                    return False
        return True

    if isinstance(condition, (list, tuple, set, frozenset)):
        return _compare_values(actual, condition, "in")

    return _compare_values(actual, condition, "eq")


def matches_filters(doc: RetrievalDocument, filters: dict[str, Any] | None) -> bool:
    """判断文档切片是否满足全部结构化元数据过滤条件（严格 AND 语义）。

    支持字段与语法：
    - 分层 ACL 权限上限：`max_access_level`（`public=0 <= internal=1 <= confidential=2`），未知等级默认拒绝防越权；
    - 精确/集合权限匹配：`access_level`（如 `"public"` 或 `["public", "internal"]`）；
    - 标准治理字段：`department`、`effective_year`、`status`、`doc_id`、`chunk_id`、`effective_date`、`authority_score`；
    - 便捷范围后缀：`<field>_gte` / `<field>_lte` / `<field>_gt` / `<field>_lt`、`min_<field>` / `max_<field>`；
    - 字典操作符：`{"effective_year": {"gte": 2024, "lte": 2025}}` 或 `{"department": ["rd", "ops"]}`；
    - 自定义扩展属性：自动回退读取 `doc.metadata[key]`。
    """
    if not filters:
        return True

    for key, val in filters.items():
        if val is None or val == "":
            continue

        # 1. 分层 ACL 最高权限边界检查（核心安全红线）
        if key == "max_access_level":
            allowed_rank = ACCESS_LEVEL_RANK.get(str(val).strip().lower(), -1)
            doc_rank = ACCESS_LEVEL_RANK.get(str(doc.access_level).strip().lower(), 99)
            if doc_rank > allowed_rank:
                return False
            continue

        # 2. 便捷范围后缀/前缀键解析（如 effective_year_gte / min_effective_year / max_effective_year）
        if key.endswith(("_gte", "_lte", "_gt", "_lt")):
            base_field, op = key.rsplit("_", 1)
            actual = _resolve_doc_field(doc, base_field)
            if not _compare_values(actual, val, op):
                return False
            continue

        if key.startswith("min_") and key != "min_score":
            base_field = key[4:]
            actual = _resolve_doc_field(doc, base_field)
            if not _compare_values(actual, val, "gte"):
                return False
            continue

        if key.startswith("max_") and key != "max_access_level":
            base_field = key[4:]
            actual = _resolve_doc_field(doc, base_field)
            if not _compare_values(actual, val, "lte"):
                return False
            continue

        # 3. 常规精确、集合或操作符字典匹配
        actual = _resolve_doc_field(doc, key)
        if not _match_condition(actual, val):
            return False

    return True


# ==============================================================================
# 2. 多路异构分数分布校准器（Min-Max / DBSF / Z-Score+Sigmoid）
# ==============================================================================
def normalize_minmax(scores: dict[str, float]) -> dict[str, float]:
    """Min-Max 极差线性归一化至 `[0.0, 1.0]`（Bruch et al. 凸组合校准器）。

    边界约定：
    - 空字典返回 `{}`；
    - 仅含 1 个候选且得分 `> 0` 时返回 `1.0`（保留唯一候选有效信号）；
    - 多候选得分完全相等（极差 `< 1e-12`，无区分度）时统一归 `0.0`，防止注入虚假偏置。
    """
    if not scores:
        return {}
    if len(scores) == 1:
        only_k, only_v = next(iter(scores.items()))
        return {only_k: 1.0 if float(only_v) > 0.0 else 0.0}

    vals = [float(v) for v in scores.values()]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span < 1e-12:
        return {k: 0.0 for k in scores}
    return {k: float((float(v) - lo) / span) for k, v in scores.items()}


def normalize_dbsf(scores: dict[str, float]) -> dict[str, float]:
    """Qdrant DBSF（Distribution-Based Score Fusion）统计分布校准器。

    以 `[μ - 3σ, μ + 3σ]` 区间做线性缩放并硬截断至 `[0.0, 1.0]`，
    在保留通道置信梯度的同时对中度长尾离群分值具备截断稳健性。
    """
    if not scores:
        return {}
    vals = np.asarray(list(scores.values()), dtype=np.float64)
    mu = float(np.mean(vals))
    sigma = float(np.std(vals))
    if sigma < 1e-12:
        return {k: 0.5 for k in scores}

    lo = mu - 3.0 * sigma
    hi = mu + 3.0 * sigma
    span = hi - lo
    return {
        k: float(max(0.0, min(1.0, (float(v) - lo) / span)))
        for k, v in scores.items()
    }


def normalize_zscore_sigmoid(scores: dict[str, float]) -> dict[str, float]:
    """Z-Score 标准化叠加 Sigmoid 非线性压限校准至 `(0.0, 1.0)`。

    对极端离群尖峰具备平滑上界饱和抗噪能力，同时避免 `math.exp` 上下溢出。
    """
    if not scores:
        return {}
    vals = np.asarray(list(scores.values()), dtype=np.float64)
    mu = float(np.mean(vals))
    sigma = float(np.std(vals))
    if sigma < 1e-12:
        return {k: 0.5 for k in scores}

    calibrated: dict[str, float] = {}
    for k, v in scores.items():
        z = (float(v) - mu) / sigma
        z_clamped = max(-30.0, min(30.0, z))
        calibrated[k] = float(1.0 / (1.0 + math.exp(-z_clamped)))
    return calibrated


# ==============================================================================
# 3. 多路融合算子（RRF 榜单融合 + 通用得分字典校准融合）
# ==============================================================================
def fuse_rrf(
    ranked_lists: list[tuple[list[RetrievalHit], float]],
    *,
    k: int = 60,
) -> list[RetrievalHit]:
    """加权倒数排名融合（Reciprocal Rank Fusion）。

    公式：`score(d) = Σ_i w_i / (k + rank_i(d))`，完全丢弃原始量纲绝对分值，对极端离群尖峰 100% 免疫。
    Args:
        ranked_lists: 由 `(channel_hits, weight)` 组成的有序命中榜单列表。
        k: RRF 平滑常数（默认 60；减小 k 可放大头部排名分差）。
    Returns:
        按融合总分降序排列的新 `list[RetrievalHit]`（带 1-indexed `rank` 与通道排名审计元数据）。
    """
    if not ranked_lists:
        return []
    if k < 0:
        raise ValueError(f"RRF 平滑常数 k 必须为非负整数，当前为 {k}")

    fused_scores: dict[str, float] = {}
    doc_lookup: dict[str, RetrievalDocument] = {}
    base_meta: dict[str, dict[str, Any]] = {}
    channel_ranks: dict[str, dict[str, int]] = {}
    channel_scores: dict[str, dict[str, float]] = {}

    for ch_idx, (hits, weight) in enumerate(ranked_lists):
        w = float(weight)
        if w <= 0.0 or not hits:
            continue
        seen_in_channel: set[str] = set()
        rank = 0
        for hit in hits:
            cid = hit.chunk_id
            if cid in seen_in_channel:
                continue
            seen_in_channel.add(cid)
            rank += 1
            fused_scores[cid] = fused_scores.get(cid, 0.0) + w / (k + rank)

            if cid not in doc_lookup:
                doc_lookup[cid] = hit.document
                base_meta[cid] = dict(hit.metadata)

            ch_key = hit.source or f"channel_{ch_idx}"
            if ch_key in channel_ranks.get(cid, {}):
                ch_key = f"{ch_key}#{ch_idx}"
            channel_ranks.setdefault(cid, {})[ch_key] = rank
            channel_scores.setdefault(cid, {})[ch_key] = float(hit.score)

    ranked_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)
    results: list[RetrievalHit] = []
    for idx, cid in enumerate(ranked_ids, start=1):
        meta = {
            **base_meta[cid],
            "fusion_method": "rrf",
            "rrf_k": k,
            "channel_ranks": channel_ranks.get(cid, {}),
            "channel_scores": channel_scores.get(cid, {}),
        }
        results.append(
            RetrievalHit(
                document=doc_lookup[cid],
                score=float(fused_scores[cid]),
                source="rrf",
                rank=idx,
                metadata=meta,
            )
        )
    return results


def fuse_score_dicts(
    channel_scores: list[dict[str, float]] | dict[str, dict[str, float]],
    weights: list[float] | dict[str, float] | None = None,
    method: str = "dbsf",
    *,
    rrf_k: int = 60,
) -> dict[str, float]:
    """跨异构通道原始得分字典统一融合器（支持 `dbsf` / `minmax` / `zscore` / `rrf`）。

    Args:
        channel_scores: 各通道 `{chunk_id: raw_score}` 列表，或 `{channel_name: {chunk_id: raw_score}}` 命名映射。
        weights: 与通道一一对应的融合权重列表或按通道名映射的权重字典；为 `None` 时默认等权 `1.0`。
        method: 融合校准策略，支持 `"dbsf"`（默认）、`"minmax"`、`"zscore"`（或 `"zscore_sigmoid"`）、`"rrf"`。
        rrf_k: 仅当 `method == "rrf"` 时生效的倒数排名平滑常数。
    Returns:
        融合后的 `{chunk_id: fused_score}` 综合得分映射。
    """
    if not channel_scores:
        return {}

    if isinstance(channel_scores, dict):
        ch_names = list(channel_scores.keys())
        score_list = [channel_scores[k] for k in ch_names]
        if weights is None:
            w_list = [1.0] * len(score_list)
        elif isinstance(weights, dict):
            w_list = [float(weights.get(k, 1.0)) for k in ch_names]
        else:
            w_list = [float(w) for w in weights]
    else:
        score_list = list(channel_scores)
        if weights is None:
            w_list = [1.0] * len(score_list)
        elif isinstance(weights, dict):
            w_list = [float(v) for v in weights.values()]
        else:
            w_list = [float(w) for w in weights]

    if len(w_list) != len(score_list):
        raise ValueError(
            f"channel_scores 数量（{len(score_list)}）与 weights 数量（{len(w_list)}）不一致"
        )

    mode = (method or "dbsf").strip().lower()
    if mode == "rrf":
        fused_rrf: dict[str, float] = {}
        for sm, w in zip(score_list, w_list, strict=False):
            if w <= 0.0 or not sm:
                continue
            ordered = sorted(sm.keys(), key=lambda cid: float(sm[cid]), reverse=True)
            for rank, cid in enumerate(ordered, start=1):
                fused_rrf[cid] = fused_rrf.get(cid, 0.0) + w / (rrf_k + rank)
        return fused_rrf

    normalizers = {
        "dbsf": normalize_dbsf,
        "minmax": normalize_minmax,
        "zscore": normalize_zscore_sigmoid,
        "zscore_sigmoid": normalize_zscore_sigmoid,
    }
    if mode not in normalizers:
        supported = ", ".join(sorted({"dbsf", "minmax", "zscore", "rrf"}))
        raise ValueError(f"不支持的融合方式 '{method}'，可选值：{supported}")

    norm_fn = normalizers[mode]
    norm_maps: list[tuple[dict[str, float], float]] = []
    all_ids: set[str] = set()
    for sm, w in zip(score_list, w_list, strict=False):
        if w <= 0.0 or not sm:
            continue
        nm = norm_fn(sm)
        norm_maps.append((nm, w))
        all_ids.update(nm.keys())

    fused: dict[str, float] = {}
    for cid in all_ids:
        fused[cid] = float(sum(w * nm.get(cid, 0.0) for nm, w in norm_maps))
    return fused


def fuse_hit_lists(
    channel_hits: list[tuple[list[RetrievalHit], float]],
    *,
    method: str = "dbsf",
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievalHit]:
    """将多通道 `(hits, weight)` 按指定算法（`rrf`/`dbsf`/`zscore`/`minmax`）统一融合为有序 `list[RetrievalHit]`。"""
    if not channel_hits:
        return []

    mode = (method or "dbsf").strip().lower()
    if mode == "rrf":
        merged = fuse_rrf(channel_hits, k=rrf_k)
        return merged[:top_k] if top_k is not None else merged

    score_dicts: list[dict[str, float]] = []
    weights: list[float] = []
    doc_lookup: dict[str, RetrievalDocument] = {}
    base_meta: dict[str, dict[str, Any]] = {}
    channel_scores: dict[str, dict[str, float]] = {}

    for ch_idx, (hits, weight) in enumerate(channel_hits):
        w = float(weight)
        if w <= 0.0 or not hits:
            continue
        sm: dict[str, float] = {}
        for hit in hits:
            cid = hit.chunk_id
            if cid not in sm or float(hit.score) > sm[cid]:
                sm[cid] = float(hit.score)
            if cid not in doc_lookup:
                doc_lookup[cid] = hit.document
                base_meta[cid] = dict(hit.metadata)
            ch_key = hit.source or f"channel_{ch_idx}"
            if ch_key in channel_scores.get(cid, {}):
                ch_key = f"{ch_key}#{ch_idx}"
            channel_scores.setdefault(cid, {})[ch_key] = float(hit.score)
        score_dicts.append(sm)
        weights.append(w)

    if not score_dicts:
        return []

    fused_map = fuse_score_dicts(score_dicts, weights, method=mode, rrf_k=rrf_k)
    ranked_ids = sorted(fused_map.keys(), key=lambda cid: fused_map[cid], reverse=True)
    if top_k is not None:
        ranked_ids = ranked_ids[:top_k]

    out: list[RetrievalHit] = []
    for idx, cid in enumerate(ranked_ids, start=1):
        out.append(
            RetrievalHit(
                document=doc_lookup[cid],
                score=float(fused_map[cid]),
                source=f"fused_{mode}",
                rank=idx,
                metadata={
                    **base_meta[cid],
                    "fusion_method": mode,
                    "channel_scores": channel_scores.get(cid, {}),
                },
            )
        )
    return out


# ==============================================================================
# 4. WeKnora 风格 MMR 多样性重选与单文档配额限流
# ==============================================================================
def _safe_cosine_1d(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """高精度 float64 安全余弦相似度（兼容未归一化向量与零向量）。"""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(a, b)) / (na * nb))))


def _char_bigram_jaccard(text_a: str, text_b: str) -> float:
    """缺少稠密向量时的字符 2-gram Jaccard 文本冗余近似（保证无向量时不崩且具备去重能力）。"""
    sa = re.sub(r"\s+", "", text_a.lower())
    sb = re.sub(r"\s+", "", text_b.lower())
    if not sa or not sb:
        return 0.0
    ga = {sa[i : i + 2] for i in range(max(1, len(sa) - 1))}
    gb = {sb[i : i + 2] for i in range(max(1, len(sb) - 1))}
    union = len(ga | gb)
    return float(len(ga & gb) / union) if union > 0 else 0.0


def mmr_select(
    hits: list[RetrievalHit],
    doc_embeddings: dict[str, np.ndarray],
    *,
    top_k: int = 5,
    lambda_mult: float = 0.5,
    max_per_doc: int | None = None,
) -> list[RetrievalHit]:
    """WeKnora 风格最大边际相关性（MMR）多样性重选与单文档配额限流。

    目标函数：`argmax_{d ∈ R\\S} [ λ · rel_norm(d) - (1 - λ) · max_{s ∈ S} sim(d, s) ]`
    - 既保住头部高相关候选，又自动驱逐多份近重复周报/抄送件霸屏 Top-K；
    - 缺失向量时平滑回退到字符 2-gram Jaccard 相似度，绝不因缺键抛出 `KeyError`。
    """
    if not hits or top_k <= 0:
        return []

    lam = max(0.0, min(1.0, float(lambda_mult)))
    rel_map = normalize_minmax({h.chunk_id: float(h.score) for h in hits})

    selected: list[RetrievalHit] = []
    remaining = list(hits)
    doc_counts: dict[str, int] = {}

    while remaining and len(selected) < top_k:
        best_idx = -1
        best_mmr = -1e9

        for idx, cand in enumerate(remaining):
            if max_per_doc is not None and doc_counts.get(cand.doc_id, 0) >= max_per_doc:
                continue

            cid = cand.chunk_id
            rel = rel_map.get(cid, 0.0)
            if not selected:
                redundancy = 0.0
            else:
                v_c = doc_embeddings.get(cid)
                redundancy = 0.0
                for prev in selected:
                    v_s = doc_embeddings.get(prev.chunk_id)
                    if v_c is not None and v_s is not None:
                        sim = _safe_cosine_1d(v_c, v_s)
                    else:
                        sim = _char_bigram_jaccard(cand.document.clean_text, prev.document.clean_text)
                    if sim > redundancy:
                        redundancy = sim

            mmr_score = lam * rel - (1.0 - lam) * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        # 若因单文档配额过严导致全部剩余候选受限，则优雅放宽配额补齐槽位
        if best_idx < 0:
            best_idx = 0
            best_mmr = lam * rel_map.get(remaining[0].chunk_id, 0.0)

        chosen = remaining.pop(best_idx)
        doc_counts[chosen.doc_id] = doc_counts.get(chosen.doc_id, 0) + 1
        src = chosen.source if chosen.source.endswith("+mmr") else f"{chosen.source}+mmr"
        selected.append(
            RetrievalHit(
                document=chosen.document,
                score=float(chosen.score),
                source=src,
                rank=len(selected) + 1,
                metadata={**chosen.metadata, "mmr_score": round(float(best_mmr), 4)},
            )
        )

    return selected


# ==============================================================================
# 5. 时效指数半衰期衰减 × RAGFlow 文档权威度治理（含历史追溯意图豁免）
# ==============================================================================
def _parse_iso_date(date_str: str | None) -> date | None:
    """容错解析 `YYYY-MM-DD`、`YYYY/MM/DD` 或 `YYYY` 格式日期字符串。"""
    if not date_str:
        return None
    s = str(date_str).strip()
    if not s:
        return None
    # 截取日期部分（兼容 ISO 时间戳 YYYY-MM-DDTHH:MM:SS）
    head = s[:10].replace("/", "-")
    parts = head.split("-")
    try:
        if len(parts) == 3:
            return date(int(parts[0]), int(parts[1]), int(parts[2]))
        if len(parts) == 2:
            return date(int(parts[0]), int(parts[1]), 1)
        if len(parts) == 1 and len(parts[0]) == 4:
            return date(int(parts[0]), 7, 1)
    except ValueError:
        return None
    return None


def compute_time_decay(
    effective_date: str,
    *,
    reference_date: str | None = None,
    half_life_days: float = 180.0,
) -> float:
    """计算指数半衰期时间新鲜度因子：`R(d) = exp(-ln(2) / T_{1/2} * Δt_days)`。

    Args:
        effective_date: 文档生效日期字符串（如 `"2025-07-01"`）。
        reference_date: 基准参考日期字符串；为 `None` 时取当天 `date.today()`。
        half_life_days: 半衰期天数（默认 180 天；小于等于 0 时返回 `1.0` 不衰减）。
    Returns:
        区间 `(0.0, 1.0]` 内的新鲜度分值；未来日期钳位为 `1.0`，无法解析日期回退 `0.5`。
    """
    if half_life_days <= 0.0:
        return 1.0
    eff = _parse_iso_date(effective_date)
    if eff is None:
        return 0.5
    ref = _parse_iso_date(reference_date) if reference_date else date.today()
    if ref is None:
        ref = date.today()

    delta_days = max(0, (ref - eff).days)
    lam = math.log(2.0) / float(half_life_days)
    return float(math.exp(-lam * delta_days))


def _has_historical_intent(query: str, ref_year: int) -> bool:
    """检测用户查询是否显式表达追溯历史/旧版/已废止文档的意图。"""
    q_low = (query or "").lower()
    if any(kw in q_low for kw in _HISTORICAL_KEYWORDS):
        return True
    for m in _YEAR_PATTERN.finditer(q_low):
        yr = int(m.group(1))
        if yr < ref_year:
            return True
    return False


def apply_time_authority_governance(
    hits: list[RetrievalHit],
    query: str,
    *,
    decay_weight: float = 0.25,
    authority_weight: float = 0.15,
    half_life_days: float = 180.0,
    deprecated_penalty: float = 0.45,
    reference_date: str | None = None,
) -> list[RetrievalHit]:
    """融合相关性分、指数时间新鲜度、RAGFlow 文档权威度与已废止状态软惩罚。

    特性：
    - 当 `query` 包含 `"2024"` / `"旧版"` / `"废止"` / `"历史"` 或早于基准年的显式年份时，
      自动触发历史追溯豁免（关闭时间衰减与废止惩罚），避免将用户主动查找的历史档案误压沉。
    """
    if not hits:
        return []

    ref_date = _parse_iso_date(reference_date) if reference_date else date.today()
    ref_year = ref_date.year if ref_date is not None else date.today().year
    exempt = _has_historical_intent(query, ref_year)

    raw_map = {h.chunk_id: float(h.score) for h in hits}
    raw_vals = list(raw_map.values())
    # 若上游分数已处于 [0, 1] 概率/余弦区间（例如已校准的 Top-K 短候选池），直接保留原值，
    # 防止在 2~5 条短池上套用 Min-Max 将 0.90 的现行新规强行压成 0.0 导致误判
    if raw_vals and min(raw_vals) >= 0.0 and max(raw_vals) <= 1.0:
        rel_norm = raw_map
    else:
        rel_norm = normalize_minmax(raw_map)
    rel_w = max(0.40, 1.0 - float(decay_weight) - float(authority_weight))

    scored: list[tuple[float, RetrievalHit, dict[str, Any]]] = []
    for hit in hits:
        doc = hit.document
        rel = rel_norm.get(hit.chunk_id, 0.0)
        if exempt:
            final_score = rel
            audit = {
                "governance_exempt": True,
                "raw_score": float(hit.score),
            }
        else:
            recency = compute_time_decay(
                doc.effective_date,
                reference_date=reference_date,
                half_life_days=half_life_days,
            )
            authority = max(0.0, min(1.0, float(doc.authority_score)))
            pen = float(deprecated_penalty) if str(doc.status).lower() == "deprecated" else 1.0
            final_score = (rel_w * rel + float(decay_weight) * recency + float(authority_weight) * authority) * pen
            audit = {
                "governance_exempt": False,
                "raw_score": float(hit.score),
                "rel_norm": round(rel, 4),
                "time_decay": round(recency, 4),
                "authority_score": round(authority, 4),
                "deprecated_penalty": pen,
            }
        scored.append((float(final_score), hit, audit))

    scored.sort(key=lambda item: item[0], reverse=True)
    governed: list[RetrievalHit] = []
    for idx, (sc, hit, audit) in enumerate(scored, start=1):
        src = hit.source if hit.source.endswith("+gov") else f"{hit.source}+gov"
        governed.append(
            RetrievalHit(
                document=hit.document,
                score=sc,
                source=src,
                rank=idx,
                metadata={**hit.metadata, **audit},
            )
        )
    return governed


# ==============================================================================
# 6. Parent-Child / Auto-Merging 父段上下文回溯
# ==============================================================================
def expand_parent_context(
    hits: list[RetrievalHit],
    *,
    max_parents: int | None = None,
) -> list[RetrievalHit]:
    """Parent-Child / Auto-Merging 父级上下文回溯。

    按原命中排序保留每个父节点（`parent_id`）的最高排名条目，并将正文无损升级为完整 `parent_text`；
    同一父节点下的多个兄弟子片自动去重合并，并在 `metadata["merged_children"]` 中保留合并轨迹，
    且绝不原地修改原底库 `RetrievalDocument` 对象。
    """
    if not hits:
        return []
    if max_parents is not None and max_parents <= 0:
        return []

    parent_index: dict[str, int] = {}
    expanded: list[RetrievalHit] = []

    for hit in hits:
        doc = hit.document
        pid = doc.parent_id or doc.chunk_id
        if pid in parent_index:
            # Auto-Merging：记录同父兄弟子片轨迹但不重复占位
            existing = expanded[parent_index[pid]]
            merged_children: list[str] = list(existing.metadata.get("merged_children", []))
            if doc.chunk_id not in merged_children:
                merged_children.append(doc.chunk_id)
                existing.metadata["merged_children"] = merged_children
            continue

        if max_parents is not None and len(expanded) >= max_parents:
            continue

        full_text = doc.parent_text or doc.text
        parent_doc = RetrievalDocument(
            chunk_id=doc.chunk_id,
            doc_id=doc.doc_id,
            text=full_text,
            clean_text=full_text,
            parent_id=pid,
            parent_text=doc.parent_text,
            section_path=doc.section_path,
            department=doc.department,
            effective_date=doc.effective_date,
            effective_year=doc.effective_year,
            status=doc.status,
            access_level=doc.access_level,
            authority_score=doc.authority_score,
            summary=doc.summary,
            metadata=dict(doc.metadata),
        )
        src = hit.source if hit.source.endswith("+parent") else f"{hit.source}+parent"
        parent_index[pid] = len(expanded)
        expanded.append(
            RetrievalHit(
                document=parent_doc,
                score=float(hit.score),
                source=src,
                rank=len(expanded) + 1,
                metadata={
                    **hit.metadata,
                    "parent_expanded": True,
                    "parent_id": pid,
                    "merged_children": [doc.chunk_id],
                },
            )
        )

    return expanded


__all__ = [
    "matches_filters",
    "normalize_minmax",
    "normalize_dbsf",
    "normalize_zscore_sigmoid",
    "fuse_rrf",
    "fuse_score_dicts",
    "fuse_hit_lists",
    "mmr_select",
    "compute_time_decay",
    "apply_time_authority_governance",
    "expand_parent_context",
]
