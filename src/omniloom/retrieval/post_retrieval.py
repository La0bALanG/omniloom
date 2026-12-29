# ==============================================================================
# omniloom/retrieval/post_retrieval.py
# OmniLoom 后检索优化子模块：
#   1. InstructionReranker：指令感知交叉编码精排 + RAGFlow 风格词法锚定加权融合
#   2. ReasoningListwiseReranker：Rank1 / ReasonRank 风格三阶段列表级推理重排（强制 JSON + 零崩溃回退）
#   3. CRAGConfidenceGate：CRAG（arXiv:2401.15884）三态置信度门控与保主体改写自救 / 零成本拒答
#   4. long_context_reorder：零算力成本（<0.05ms）U 型注意力首尾锚定重排
#   5. 结构感知单元切分（表格/代码块原子保护）、否定/例外守卫、同文档切片缝合与 ContextCompressor 五大压缩能力
#   6. ContextAssembler：置信门控 -> 跨版本新旧冲突隔离/并列对比 -> WeKnora MMR 去重
#                        -> 精确 TokenCounter 预算背包 -> 首尾锚定重排 -> 引用锚点 XML 封装
#   7. compute_mrr_at_k / compute_ndcg_at_k：标准排序质量离线评测工具
# ==============================================================================

from __future__ import annotations

import html
import json
import math
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, TypeVar

import numpy as np

from omniloom.chunking.base import TokenCounter
from omniloom.contracts import ModelClientProtocol, RerankItem
from omniloom.models.siliconflow import cosine_similarity
from omniloom.retrieval.schema import (
    ContextAssemblyResult,
    CRAGDecision,
    ListwiseRerankResult,
    RetrievalDocument,
    RetrievalHit,
)

T = TypeVar("T")

# ==============================================================================
# 全局默认指令与结构化守卫常量
# ==============================================================================

#: CRAG 实体锚定精排默认指令：彻底阻断仅含通用业务词（如“报销/制冷”）的域外问题产生假阳性漂移
DEFAULT_CRAG_ENTITY_INSTRUCTION: str = (
    "仅当文档明确包含并回答了提问中的全部核心主体与具体事件时才判定相关；"
    "若提问中的核心主体或产品型号在文档中完全不存在，必须严格判定不相关。"
)

#: Provence（ICLR 2025）风格交叉编码句级剪枝默认业务指令：保硬指标与否定例外，剪背景废话
DEFAULT_PROVENCE_PRUNE_INSTRUCTION: str = (
    "保留直接回答问题所需的全部精确数值、表格、座席/补贴标准与例外否定限制条款，仅剪除无关背景废话。"
)

#: 生产级否定词与例外限定词守卫正则：命中任意限定词的相邻句在上下文压缩时强制连带保留
NEGATION_GUARD_RE: re.Pattern[str] = re.compile(
    r"(除外|不适用|严禁|禁止|不得|取消|未满|例外|废止|不再|不予|必须|仅限|退回|高于|低于|超过)",
    re.IGNORECASE,
)

_CODE_FENCE_RE: re.Pattern[str] = re.compile(r"^\s*(`{3,}|~{3,})")
_JSON_FENCE_RE: re.Pattern[str] = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE: re.Pattern[str] = re.compile(
    r"(?<=[。！？；\n])|(?<=[!?])\s+|(?<!\d)\.(?=\s+[A-Z\u4e00-\u9fff]|$)"
)

__all__ = [
    "DEFAULT_CRAG_ENTITY_INSTRUCTION",
    "DEFAULT_PROVENCE_PRUNE_INSTRUCTION",
    "NEGATION_GUARD_RE",
    "InstructionReranker",
    "ReasoningListwiseReranker",
    "CRAGConfidenceGate",
    "long_context_reorder",
    "split_structure_aware_units",
    "merge_adjacent_chunks",
    "ContextCompressor",
    "ContextAssembler",
    "compute_mrr_at_k",
    "compute_ndcg_at_k",
]


# ==============================================================================
# 内部轻量辅助工具函数
# ==============================================================================


def _resolve_fast_model(
    model_client: ModelClientProtocol,
    explicit_model: str | None = None,
    default_fast_model: str | None = None,
) -> str | None:
    """按优先级解析轻量快速推理模型：显式参数 > 实例配置 fast_model > client.config.vlm_model > 默认 LLM。"""
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    if default_fast_model and default_fast_model.strip():
        return default_fast_model.strip()
    cfg = getattr(model_client, "config", None)
    vlm_model = getattr(cfg, "vlm_model", None) if cfg is not None else None
    if isinstance(vlm_model, str) and vlm_model.strip():
        return vlm_model.strip()
    return None


def _normalize_minmax(scores: Mapping[str, float]) -> dict[str, float]:
    """将任意实数得分字典执行 Min-Max 归一化到 [0.0, 1.0] 区间，供 RAGFlow 风格词法加权融合使用。"""
    if not scores:
        return {}
    vals = [float(v) for v in scores.values()]
    min_v = min(vals)
    max_v = max(vals)
    span = max_v - min_v
    if span <= 1e-12:
        fill = 1.0 if max_v > 0.0 else 0.0
        return {k: fill for k in scores}
    return {k: (float(v) - min_v) / span for k, v in scores.items()}


def _l2_normalize_vector(vec: np.ndarray) -> np.ndarray:
    """将单条向量在 float64 精度下安全 L2 单位归一化，避免外部自定义 embed_fn 未归一化导致余弦失真。"""
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-12)


def _l2_normalize_matrix(mat: np.ndarray) -> np.ndarray:
    """将二维向量矩阵在 float64 精度下逐行 L2 单位归一化。"""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        return _l2_normalize_vector(arr)[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-12, None)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """从模型文本回复中稳健提取并反序列化 JSON 对象（兼容 Markdown 代码围栏与前后说明文字）。"""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("模型返回内容为空，无法解析 JSON 对象。")
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not brace_match:
        raise ValueError("响应中未找到有效 JSON 对象边界。")
    parsed = json.loads(brace_match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("解析结果不是 JSON 对象字典。")
    return parsed


def _escape_xml_attr(value: Any) -> str:
    """转义 XML 标签属性值中的特殊字符，防止文档名或切片 ID 破坏证据标签闭合结构。"""
    return html.escape(str(value), quote=True)


# ==============================================================================
# 1. InstructionReranker：指令感知交叉编码精排 + RAGFlow 词法锚定融合
# ==============================================================================


class InstructionReranker:
    """基于统一模型客户端的指令感知交叉编码精排器。

    支持：
    - 透传业务规则指令（如 ``Qwen3-Reranker-8B`` 原生 ``instruction`` 字段）压制历史废止/草稿条款；
    - 可选 RAGFlow 风格“神经精排分 + Min-Max 归一化词法分”加权融合，防止纯神经模型遗漏精确编码/型号。
    """

    def __init__(
        self,
        model_client: ModelClientProtocol,
        *,
        default_instruction: str | None = None,
        model: str | None = None,
    ) -> None:
        self.model_client = model_client
        self.default_instruction = default_instruction
        self.model = model

    def rerank_texts(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int = 5,
        instruction: str | None = None,
        model: str | None = None,
        return_documents: bool = True,
    ) -> list[RerankItem]:
        """对纯文本候选列表执行交叉编码精排，返回按相关性降序排列的 ``list[RerankItem]``。"""
        if not documents or top_n <= 0:
            return []
        doc_list = [str(d) for d in documents]
        effective_instruction = instruction if instruction is not None else self.default_instruction
        effective_model = model or self.model
        capped_top_n = min(int(top_n), len(doc_list))

        raw_items = self.model_client.rerank(
            query,
            doc_list,
            top_n=capped_top_n,
            model=effective_model,
            return_documents=return_documents,
            instruction=effective_instruction,
        )
        normalized: list[RerankItem] = []
        for item in raw_items:
            idx = int(item.index)
            if not (0 <= idx < len(doc_list)):
                continue
            doc_text = item.document if (return_documents and item.document) else (doc_list[idx] if return_documents else "")
            normalized.append(RerankItem(index=idx, score=float(item.score), document=doc_text))
        normalized.sort(key=lambda it: -it.score)
        return normalized[:capped_top_n]

    def rerank_hits(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        top_n: int = 5,
        instruction: str | None = None,
        lexical_mix_weight: float = 0.0,
        lexical_scores: Mapping[str, float] | None = None,
        model: str | None = None,
        use_clean_text: bool = False,
    ) -> list[RetrievalHit]:
        """对检索命中候选执行交叉编码精排，并可选叠加 RAGFlow 风格词法锚定加权融合。

        参数说明：
        - ``lexical_mix_weight``: 词法分权重，取值范围 ``[0.0, 1.0]``（例如 RAGFlow 典型值 ``0.15``）；
        - ``lexical_scores``: 键为 ``chunk_id``（或回退 ``doc_id``）的原始词法得分映射，内部自动 Min-Max 归一化。
        """
        if not hits or top_n <= 0:
            return []
        if not (0.0 <= lexical_mix_weight <= 1.0):
            raise ValueError(f"lexical_mix_weight 必须位于 [0.0, 1.0] 区间内，当前收到：{lexical_mix_weight}")

        hit_list = list(hits)
        doc_texts = [
            (h.document.clean_text if use_clean_text else h.document.text)
            for h in hit_list
        ]
        effective_instruction = instruction if instruction is not None else self.default_instruction
        use_lexical_mix = lexical_mix_weight > 0.0 and lexical_scores is not None
        # 开启词法加权融合时先对完整候选池获取交叉编码得分，避免高词法分候选在融合前被过早截断
        rerank_top_n = len(hit_list) if use_lexical_mix else min(int(top_n), len(hit_list))

        rr_items = self.rerank_texts(
            query,
            doc_texts,
            top_n=rerank_top_n,
            instruction=effective_instruction,
            model=model,
            return_documents=False,
        )

        norm_lex_map: dict[str, float] = {}
        if use_lexical_mix and lexical_scores is not None:
            raw_pool_lex = {
                h.chunk_id: float(lexical_scores.get(h.chunk_id, lexical_scores.get(h.doc_id, 0.0)))
                for h in hit_list
            }
            norm_lex_map = _normalize_minmax(raw_pool_lex)

        neural_weight = 1.0 - lexical_mix_weight
        reranked_hits: list[RetrievalHit] = []
        for item in rr_items:
            orig = hit_list[item.index]
            meta = dict(orig.metadata)
            meta["rerank_score"] = float(item.score)
            meta["pre_rerank_score"] = float(orig.score)
            meta["pre_rerank_source"] = orig.source
            if effective_instruction:
                meta["rerank_instruction"] = effective_instruction

            if use_lexical_mix:
                lex_norm = float(norm_lex_map.get(orig.chunk_id, 0.0))
                final_score = neural_weight * float(item.score) + lexical_mix_weight * lex_norm
                meta["lexical_norm_score"] = lex_norm
                meta["lexical_mix_weight"] = float(lexical_mix_weight)
                source_tag = "rerank_lexical_mix"
            else:
                final_score = float(item.score)
                source_tag = "instruction_rerank" if effective_instruction else "rerank"

            reranked_hits.append(
                RetrievalHit(
                    document=orig.document,
                    score=final_score,
                    source=source_tag,
                    rank=0,
                    metadata=meta,
                )
            )

        reranked_hits.sort(key=lambda h: -h.score)
        final_hits = reranked_hits[: min(int(top_n), len(reranked_hits))]
        for pos, hit in enumerate(final_hits, start=1):
            hit.rank = pos
        return final_hits


# ==============================================================================
# 2. ReasoningListwiseReranker：三阶段按需级联推理列表重排（Rank1 / ReasonRank 风格）
# ==============================================================================


class ReasoningListwiseReranker:
    """借鉴 Rank1 / ReasonRank 的三阶段按需级联 Reasoning Listwise 重排器。

    将二阶段 Pointwise 输出的 Top-M 候选及其治理元数据（文档 ID、生效年份、状态、部门）一次性横向呈现给模型，
    先产出精简可审计推理链（CoT 比对否定例外、主客体方向与新旧版本），再输出全局相对最优排序下标列表；
    强制启用 ``response_format={"type": "json_object"}`` 与 ``max_tokens=480``，任何解析或调用异常均自动安全回退原序。
    """

    DEFAULT_SYSTEM_PROMPT: str = (
        "你是企业级 Reasoning Listwise 重排专家，擅长辨析否定例外、版本生效状态与主客体逻辑，"
        "请严格输出合法 JSON 对象。"
    )

    def __init__(
        self,
        model_client: ModelClientProtocol,
        *,
        fast_model: str | None = None,
        max_tokens: int = 480,
        system_prompt: str | None = None,
    ) -> None:
        self.model_client = model_client
        self.fast_model = fast_model
        self.max_tokens = max(int(max_tokens), 64)
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        top_n: int = 5,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> ListwiseRerankResult:
        """对候选命中执行一次性列表级推理重排，返回 ``ListwiseRerankResult``。"""
        if not hits or top_n <= 0:
            return ListwiseRerankResult(
                hits=[],
                order_indices=[],
                reason="候选列表为空，跳过列表重排",
                latency_ms=0.0,
                fallback_used=False,
            )

        candidates = list(hits)
        capped_top_n = min(int(top_n), len(candidates))

        # 单条候选无需横向比较，零 LLM 成本直接返回
        if len(candidates) == 1:
            sole = candidates[0]
            sole_meta = dict(sole.metadata)
            sole_meta["listwise_reason"] = "仅 1 条候选，无需跨文档列表比较"
            out_hit = RetrievalHit(
                document=sole.document,
                score=float(sole.score),
                source="reasoning_listwise",
                rank=1,
                metadata=sole_meta,
            )
            return ListwiseRerankResult(
                hits=[out_hit],
                order_indices=[1],
                reason="仅 1 条候选，无需跨文档列表比较",
                latency_ms=0.0,
                fallback_used=False,
            )

        cand_lines = [
            f"[{idx}] (doc={h.document.doc_id}, year={h.document.effective_year}, "
            f"status={h.document.status}, dept={h.document.department}) {h.document.text}"
            for idx, h in enumerate(candidates, start=1)
        ]
        user_prompt = (
            f"用户问题：{query}\n\n"
            "候选证据列表：\n"
            + "\n".join(cand_lines)
            + "\n\n请按以下步骤执行列表级推理重排：\n"
            "1. 先用 1~2 句话对比哪条证据真正满足问题中的全部条件、否定限制、主体方向与生效版本；\n"
            '2. 最后严格输出合法 JSON：{"reason": "...", "ranking": [最优编号, 次优编号, ...]}，'
            "包含全部候选编号（1 到 N）且不重复。"
        )

        target_model = _resolve_fast_model(self.model_client, model, self.fast_model)
        eff_max_tokens = int(max_tokens) if max_tokens is not None else self.max_tokens

        default_order = list(range(1, len(candidates) + 1))
        order: list[int] = list(default_order)
        reason = ""
        fallback_used = False

        t0 = time.perf_counter()
        latency_ms = 0.0
        try:
            resp = self.model_client.chat(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=target_model,
                temperature=0.0,
                max_tokens=eff_max_tokens,
                enable_thinking=False,
                response_format={"type": "json_object"},
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            resp_ms = float(getattr(resp, "latency_ms", 0.0) or 0.0)
            latency_ms = round(resp_ms if resp_ms > 0.0 else wall_ms, 2)

            parsed = _extract_json_object(resp.content)
            reason = str(parsed.get("reason", "")).strip()
            raw_ranking = parsed.get("ranking")
            if not isinstance(raw_ranking, list) or not raw_ranking:
                raise ValueError("JSON 响应缺少非空 ranking 列表。")

            valid_indices: list[int] = []
            for item in raw_ranking:
                try:
                    num = int(item)
                except (TypeError, ValueError):
                    continue
                if 1 <= num <= len(candidates):
                    valid_indices.append(num)

            if not valid_indices:
                raise ValueError("ranking 列表中不包含任何有效候选编号。")

            dedup_order = list(dict.fromkeys(valid_indices))
            # 补齐模型可能遗漏的尾部编号，保证全候选排列完整
            for idx in default_order:
                if idx not in dedup_order:
                    dedup_order.append(idx)
            order = dedup_order
        except Exception as exc:
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if latency_ms <= 0.0:
                latency_ms = round(wall_ms, 2)
            fallback_used = True
            order = list(default_order)
            reason = f"JSON解析或模型调用异常，已安全回退原序（{type(exc).__name__}: {exc}）"

        selected_order = order[:capped_top_n]
        reordered_hits: list[RetrievalHit] = []
        total_n = len(order)
        for pos, orig_idx in enumerate(selected_order):
            orig_hit = candidates[orig_idx - 1]
            meta = dict(orig_hit.metadata)
            meta["pre_listwise_score"] = float(orig_hit.score)
            meta["listwise_reason"] = reason
            meta["listwise_fallback"] = fallback_used
            new_score = float(orig_hit.score) if fallback_used else float(total_n - pos)
            reordered_hits.append(
                RetrievalHit(
                    document=orig_hit.document,
                    score=new_score,
                    source=orig_hit.source if fallback_used else "reasoning_listwise",
                    rank=pos + 1,
                    metadata=meta,
                )
            )

        return ListwiseRerankResult(
            hits=reordered_hits,
            order_indices=selected_order,
            reason=reason,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
        )


# ==============================================================================
# 3. CRAGConfidenceGate：CRAG（arXiv:2401.15884）三态置信度门控
# ==============================================================================


class CRAGConfidenceGate:
    """CRAG（Corrective Retrieval Augmented Generation, arXiv:2401.15884）三态置信度门控。

    三态流转协议：
    - ``correct``   (``score >= high_threshold``): 高置信命中，直接放行下游上下文组装与生成；
    - ``ambiguous`` (``low_threshold <= score < high_threshold``): 灰区置信度，自动执行
      “保核心主体改写 -> ``retriever_fn`` 二次检索 -> 实体锚定精排复核”；复核达标则放行自救结果，
      否则置 ``refused=True`` 走保守拒答或人工兜底；
    - ``incorrect`` (``score < low_threshold``): 知识库无相关依据，零 LLM 生成成本直接安全拒答。
    """

    REWRITE_SYSTEM_PROMPT: str = (
        "你是 CRAG 检索纠偏改写器，请保留原问题全部核心主体（绝不删去人名、产品型号或事件对象），"
        "将其改写为更规范、更贴近企业正式文档术语的单句检索问句（只输出改写后的一句话，不要解释）。"
    )

    def __init__(
        self,
        model_client: ModelClientProtocol,
        *,
        reranker: InstructionReranker | None = None,
        fast_model: str | None = None,
        default_entity_instruction: str = DEFAULT_CRAG_ENTITY_INSTRUCTION,
    ) -> None:
        self.model_client = model_client
        self.reranker = reranker or InstructionReranker(model_client)
        self.fast_model = fast_model
        self.default_entity_instruction = default_entity_instruction

    def _rewrite_query_preserving_entities(
        self,
        query: str,
        *,
        model: str | None = None,
    ) -> str:
        """在灰区触发保核心主体的单句检索改写，防止域外实体被“洗白”误召。"""
        target_model = _resolve_fast_model(self.model_client, model, self.fast_model)
        try:
            resp = self.model_client.chat(
                messages=[
                    {"role": "system", "content": self.REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": query},
                ],
                model=target_model,
                temperature=0.0,
                max_tokens=120,
                enable_thinking=False,
            )
            rewritten = resp.content.strip()
            return rewritten if rewritten else query
        except Exception:
            return query

    def evaluate(
        self,
        query: str,
        initial_hits: Sequence[RetrievalHit],
        *,
        retriever_fn: Callable[[str], Sequence[RetrievalHit]] | None = None,
        high_threshold: float = 0.60,
        low_threshold: float = 0.15,
        entity_instruction: str = DEFAULT_CRAG_ENTITY_INSTRUCTION,
        top_k: int = 5,
        rewrite_model: str | None = None,
    ) -> CRAGDecision:
        """执行 CRAG 三态置信度评估与灰区自救闭环，返回标准 ``CRAGDecision``。"""
        if low_threshold > high_threshold:
            raise ValueError(
                f"low_threshold ({low_threshold}) 不能大于 high_threshold ({high_threshold})。"
            )

        t0 = time.perf_counter()
        eff_instruction = entity_instruction or self.default_entity_instruction

        # 空召回兜底：零生成成本安全拒答
        if not initial_hits:
            return CRAGDecision(
                state="incorrect",
                action="安全拒答（初始候选为空，知识库无依据，0生成成本）",
                top_score=0.0,
                initial_score=0.0,
                hits=[],
                rewritten_query=None,
                refused=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 第一轮：使用严格实体锚定指令执行交叉编码打分
        reranked_r1 = self.reranker.rerank_hits(
            query,
            initial_hits,
            top_n=top_k,
            instruction=eff_instruction,
        )
        initial_score = float(reranked_r1[0].score) if reranked_r1 else 0.0

        # 状态 1：CORRECT 高置信直进生成
        if initial_score >= high_threshold:
            return CRAGDecision(
                state="correct",
                action="直进生成",
                top_score=round(initial_score, 6),
                initial_score=round(initial_score, 6),
                hits=reranked_r1,
                rewritten_query=None,
                refused=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 状态 3：INCORRECT 极低置信度，零 LLM 生成成本直接安全拒答
        if initial_score < low_threshold:
            return CRAGDecision(
                state="incorrect",
                action="安全拒答（知识库无依据，0生成成本）",
                top_score=round(initial_score, 6),
                initial_score=round(initial_score, 6),
                hits=[],
                rewritten_query=None,
                refused=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 状态 2：AMBIGUOUS 灰区置信度
        if retriever_fn is None:
            return CRAGDecision(
                state="ambiguous",
                action="灰区低置信（未提供二次检索 retriever_fn，需保守复核）",
                top_score=round(initial_score, 6),
                initial_score=round(initial_score, 6),
                hits=reranked_r1,
                rewritten_query=None,
                refused=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 触发保主体改写 + 二次召回 + 二次实体锚定精排复核
        rewritten_query = self._rewrite_query_preserving_entities(query, model=rewrite_model)
        second_candidates = list(retriever_fn(rewritten_query))
        reranked_r2 = (
            self.reranker.rerank_hits(
                rewritten_query,
                second_candidates,
                top_n=top_k,
                instruction=eff_instruction,
            )
            if second_candidates
            else []
        )
        final_score = float(reranked_r2[0].score) if reranked_r2 else 0.0
        final_top_cid = reranked_r2[0].chunk_id if reranked_r2 else ""

        if final_score >= high_threshold:
            return CRAGDecision(
                state="ambiguous",
                action=f"灰区纠偏自救成功->{final_top_cid}",
                top_score=round(final_score, 6),
                initial_score=round(initial_score, 6),
                hits=reranked_r2,
                rewritten_query=rewritten_query,
                refused=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 二次复核仍未越过高置信门槛：标记拒答（若高于低阈值则保留较优候选供人工审核，否则清空）
        fallback_hits: list[RetrievalHit] = []
        if max(final_score, initial_score) >= low_threshold:
            fallback_hits = reranked_r2 if final_score >= initial_score else reranked_r1
        return CRAGDecision(
            state="ambiguous",
            action="二次检索仍低置信->保守拒答/转人工",
            top_score=round(final_score, 6),
            initial_score=round(initial_score, 6),
            hits=fallback_hits,
            rewritten_query=rewritten_query,
            refused=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


# ==============================================================================
# 4. 零成本 U 型注意力首尾锚定重排（LongContextReorder）
# ==============================================================================


def long_context_reorder(items: Sequence[T]) -> list[T]:
    """零算力成本（<0.05ms）首尾锚定重排，对齐 TACL 2024《Lost in the Middle》U 型注意力分布。

    将按相关性降序排列的 ``[#1, #2, #3, #4, #5, #6, ...]`` 变换为 ``[#1, #3, #5, ..., #6, #4, #2]``：
    - 最高分 ``#1`` 锚定在最首端（Primacy 强注意区）；
    - 次高分 ``#2`` 锚定在最末端（Recency 强注意区，紧贴用户问题）；
    - 相关性最弱的尾部候选压入中段注意力低谷。
    """
    if len(items) <= 2:
        return list(items)
    head_part: list[T] = []
    tail_part: list[T] = []
    for idx, item in enumerate(items):
        if idx % 2 == 0:
            head_part.append(item)
        else:
            tail_part.append(item)
    tail_part.reverse()
    return head_part + tail_part


# ==============================================================================
# 5. 结构感知单元切分（表格/代码块原子保护）与同文档切片缝合
# ==============================================================================


def split_structure_aware_units(text: str) -> list[tuple[str, bool]]:
    """Markdown 表格与围栏代码块原子保护状态机切分器。

    返回 ``[(单元文本, is_atomic_protected)]`` 列表：
    - 围栏代码块（`` ``` `` / ``~~~``）与连续 Markdown 表格（``| ... |``）整块合并为原子单元（``is_atomic=True``），
      杜绝句级压缩撕碎财务预算表、SLA 指标表或配置代码；
    - 普通散文按中英双语句末标点安全拆分为细粒度句子单元（``is_atomic=False``），并保护小数点不被误切。
    """
    if not text or not text.strip():
        return []

    units: list[tuple[str, bool]] = []
    lines = text.splitlines()
    buf: list[str] = []
    mode = "text"  # text | code | table
    active_fence_char = ""
    active_fence_len = 0

    def flush_buf(cur_mode: str) -> None:
        if not buf:
            return
        block = "\n".join(buf).strip()
        buf.clear()
        if not block:
            return
        if cur_mode in ("code", "table"):
            units.append((block, True))
        else:
            for seg in _SENTENCE_SPLIT_RE.split(block):
                cleaned = seg.strip()
                if len(cleaned) >= 6:
                    units.append((cleaned, False))

    for ln in lines:
        stripped = ln.strip()
        fence_match = _CODE_FENCE_RE.match(ln)
        if fence_match:
            fence_token = fence_match.group(1)
            f_char = fence_token[0]
            f_len = len(fence_token)
            if mode == "code":
                buf.append(ln)
                # 仅当闭合围栏符号一致、长度不少于起始围栏且同行无额外代码标识时才闭合代码块
                if f_char == active_fence_char and f_len >= active_fence_len and stripped == fence_token:
                    flush_buf("code")
                    mode = "text"
                    active_fence_char = ""
                    active_fence_len = 0
            else:
                flush_buf(mode)
                mode = "code"
                active_fence_char = f_char
                active_fence_len = f_len
                buf.append(ln)
            continue

        if mode == "code":
            buf.append(ln)
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            if mode != "table":
                flush_buf(mode)
                mode = "table"
            buf.append(ln)
        else:
            if mode == "table":
                flush_buf("table")
                mode = "text"
            buf.append(ln)

    flush_buf(mode)
    return units or [(text.strip(), False)]


def merge_adjacent_chunks(hits_or_docs: Sequence[RetrievalHit | RetrievalDocument]) -> list[str]:
    """将同文档命中的多个切片去重后按原文章节顺序缝合，恢复跨段语境并消除冗余章节头。

    文档间保持输入（精排）决定的优先级顺序，文档内优先按 ``metadata["chunk_index"]``（若有）与 ``chunk_id`` 排序。
    """
    if not hits_or_docs:
        return []

    grouped: dict[str, list[RetrievalDocument]] = {}
    doc_order: list[str] = []

    for item in hits_or_docs:
        if isinstance(item, RetrievalHit):
            doc = item.document
        elif isinstance(item, RetrievalDocument):
            doc = item
        else:
            raise TypeError(
                f"merge_adjacent_chunks 仅支持 RetrievalHit 或 RetrievalDocument，收到：{type(item).__name__}"
            )
        if doc.doc_id not in grouped:
            grouped[doc.doc_id] = []
            doc_order.append(doc.doc_id)
        grouped[doc.doc_id].append(doc)

    def _sort_key(doc: RetrievalDocument) -> tuple[int, str]:
        raw_idx = doc.metadata.get("chunk_index")
        order_idx = raw_idx if isinstance(raw_idx, int) else 10**9
        return (order_idx, doc.chunk_id)

    merged_texts: list[str] = []
    for did in doc_order:
        sorted_docs = sorted(grouped[did], key=_sort_key)
        seen_ids: set[str] = set()
        pieces: list[str] = []
        for doc in sorted_docs:
            if doc.chunk_id in seen_ids:
                continue
            seen_ids.add(doc.chunk_id)
            body = (doc.clean_text or doc.text).strip()
            if body:
                pieces.append(body)
        if not pieces:
            continue
        rep = sorted_docs[0]
        header = f"[来源文档:{did} | 年份:{rep.effective_year} | 状态:{rep.status}]"
        merged_texts.append(header + "\n" + "\n".join(pieces))
    return merged_texts


# ==============================================================================
# 6. ContextCompressor：封装 5 大生产级上下文压缩能力
# ==============================================================================


class ContextCompressor:
    """生产级后检索上下文压缩工具箱（覆盖 5 大上下文处理方案）。

    内置能力：
    1. ``passthrough``：原始无压缩直通拼接（基线对照）；
    2. ``threshold_merge``：交叉编码置信度阈值截断 + 同文档相邻切片无缝合并（零生成式 LLM 开销）；
    3. ``extractive_compress``：结构感知向量句级抽取（表格/代码块原子保护 + 否定/例外限定句守卫）；
    4. ``provence_prune``：Provence（ICLR 2025）风格单批交叉编码一体化句级动态剪枝（零生成式 LLM 开销）；
    5. ``llm_selective_compress``：生成式大模型原文忠实摘录压缩（极高压缩率，保数字与否定条款）。
    """

    def __init__(
        self,
        model_client: ModelClientProtocol | None = None,
        *,
        reranker: InstructionReranker | None = None,
        token_counter: TokenCounter | None = None,
        fast_model: str | None = None,
        embedding_dimensions: int | None = 512,
    ) -> None:
        self.model_client = model_client
        self.reranker = reranker or (InstructionReranker(model_client) if model_client is not None else None)
        self.token_counter = token_counter or TokenCounter()
        self.fast_model = fast_model
        self.embedding_dimensions = embedding_dimensions

    def _require_model_client(self, feature: str) -> ModelClientProtocol:
        if self.model_client is None:
            raise ValueError(f"ContextCompressor 执行 `{feature}` 需要提供有效的 model_client。")
        return self.model_client

    def _require_reranker(self, feature: str) -> InstructionReranker:
        if self.reranker is None:
            client = self._require_model_client(feature)
            self.reranker = InstructionReranker(client)
        return self.reranker

    def count_tokens(self, text: str) -> int:
        """统一复用 ``TokenCounter`` 精确计量压缩前后文本的 Token 体积。"""
        return self.token_counter.count(text)

    def passthrough(self, hits_or_texts: Sequence[RetrievalHit | RetrievalDocument | str]) -> str:
        """方案 1（基线）：按原序直通拼接候选文本，用于 A/B 评测压缩率与准确率基线。"""
        parts: list[str] = []
        for item in hits_or_texts:
            if isinstance(item, RetrievalHit):
                txt = (item.document.text or item.document.clean_text).strip()
            elif isinstance(item, RetrievalDocument):
                txt = (item.text or item.clean_text).strip()
            else:
                txt = str(item).strip()
            if txt:
                parts.append(txt)
        return "\n\n".join(parts)

    def threshold_merge(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        *,
        score_threshold: float = 0.25,
        instruction: str | None = None,
    ) -> tuple[str, list[RetrievalHit]]:
        """方案 2：交叉编码置信度阈值过滤 + 同文档相邻切片缝合（零生成式 LLM 开销）。"""
        if not hits:
            return "", []
        reranker = self._require_reranker("threshold_merge")
        reranked = reranker.rerank_hits(
            query,
            hits,
            top_n=len(hits),
            instruction=instruction,
        )
        kept_hits = [h for h in reranked if h.score >= score_threshold]
        if not kept_hits and reranked:
            kept_hits = reranked[:1]
        merged_docs = merge_adjacent_chunks(kept_hits)
        return "\n\n".join(merged_docs), kept_hits

    def extractive_compress(
        self,
        query: str,
        texts: Sequence[str],
        *,
        keep_ratio: float = 0.45,
        enable_negation_guard: bool = True,
        protect_tables: bool = True,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> str:
        """方案 3：结构感知向量句级抽取压缩（支持自定义 ``embed_fn``、表格/代码块原子保护与否定守卫）。"""
        if keep_ratio <= 0.0:
            raise ValueError(f"keep_ratio 必须大于 0，当前收到：{keep_ratio}")
        eff_ratio = min(float(keep_ratio), 1.0)

        all_units: list[tuple[str, bool]] = []
        for raw in texts:
            if raw and raw.strip():
                all_units.extend(split_structure_aware_units(raw))
        if not all_units:
            return ""
        if len(all_units) == 1:
            return all_units[0][0]

        unit_texts = [u[0] for u in all_units]
        if embed_fn is not None:
            q_mat = _l2_normalize_matrix(np.asarray(embed_fn([query]), dtype=np.float64))
            u_mat = _l2_normalize_matrix(np.asarray(embed_fn(unit_texts), dtype=np.float64))
            q_vec = q_mat[0]
        else:
            client = self._require_model_client("extractive_compress")
            q_vec = client.embed_texts(
                [query],
                dimensions=self.embedding_dimensions,
                normalize=True,
                instruction="Retrieve key evidence sentences.",
            )[0]
            u_mat = client.embed_texts(
                unit_texts,
                batch_size=16,
                dimensions=self.embedding_dimensions,
                normalize=True,
            )

        sims = cosine_similarity(q_vec, u_mat)
        k_keep = max(1, int(round(len(all_units) * eff_ratio)))
        top_indices = set(np.argsort(-sims)[:k_keep].tolist())

        # 表格与代码块原子保护：相似度达到中位数容忍下界即整块豁免，防止表头/表体撕裂
        if protect_tables:
            median_sim = float(np.median(sims))
            for idx, (_, is_atomic) in enumerate(all_units):
                if is_atomic and float(sims[idx]) >= median_sim - 0.05:
                    top_indices.add(idx)

        # 否定与例外守卫：高分句紧邻前后句若含“除外/不适用/严禁/未满”等红线限定词则强制连带保留
        if enable_negation_guard:
            guarded = set(top_indices)
            for idx in list(top_indices):
                if idx + 1 < len(all_units) and NEGATION_GUARD_RE.search(all_units[idx + 1][0]):
                    guarded.add(idx + 1)
                if idx - 1 >= 0 and NEGATION_GUARD_RE.search(all_units[idx - 1][0]):
                    guarded.add(idx - 1)
            top_indices = guarded

        return "\n".join(all_units[i][0] for i in sorted(top_indices))

    def provence_prune(
        self,
        query: str,
        texts: Sequence[str],
        *,
        prune_threshold: float = 0.12,
        min_keep_top: int = 3,
        enable_negation_guard: bool = True,
        instruction: str | None = None,
    ) -> tuple[str, float]:
        """方案 4：Provence（Naver Labs Europe, ICLR 2025）风格交叉编码一体化句级动态剪枝。

        在单次批量精排请求中同时完成“结构单元相关度打分 + 阈值剪枝”，免去生成式 LLM 压缩成本，
        并内置多指标保底（``min_keep_top``）、表格原子块保护与否定/例外限定句守卫。
        """
        all_units: list[tuple[str, bool]] = []
        for raw in texts:
            if raw and raw.strip():
                all_units.extend(split_structure_aware_units(raw))
        if not all_units:
            return "", 0.0

        reranker = self._require_reranker("provence_prune")
        unit_texts = [u[0] for u in all_units]
        eff_instruction = instruction if instruction is not None else DEFAULT_PROVENCE_PRUNE_INSTRUCTION

        t0 = time.perf_counter()
        rr_items = reranker.rerank_texts(
            query,
            unit_texts,
            top_n=len(unit_texts),
            instruction=eff_instruction,
            return_documents=False,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        score_by_idx = {it.index: it.score for it in rr_items}
        kept_idx = {idx for idx, sc in score_by_idx.items() if sc >= prune_threshold}

        # 多指标保底：至少保留得分前 min_keep_top 且具备基础弱相关性的核心单元，防复合题漏指标
        keep_top_n = max(int(min_keep_top), 0)
        for it in rr_items[: min(keep_top_n, len(rr_items))]:
            if it.score >= 0.05:
                kept_idx.add(it.index)
        if not kept_idx and rr_items:
            fallback_n = min(max(keep_top_n, 2), len(rr_items))
            kept_idx = {it.index for it in rr_items[:fallback_n]}

        # 否定/例外守卫：连带保护紧邻高分句后的合规限制或例外说明句
        if enable_negation_guard:
            guarded = set(kept_idx)
            for idx in list(kept_idx):
                if idx + 1 < len(all_units) and NEGATION_GUARD_RE.search(all_units[idx + 1][0]):
                    guarded.add(idx + 1)
            kept_idx = guarded

        pruned_ctx = "\n".join(all_units[i][0] for i in sorted(kept_idx))
        return pruned_ctx, latency_ms

    def llm_selective_compress(
        self,
        query: str,
        raw_context: str,
        *,
        model: str | None = None,
        max_tokens: int = 360,
    ) -> str:
        """方案 5：生成式大模型原文忠实摘录压缩（极高压缩率，严格禁止篡改数值与删除否定条款）。"""
        if not raw_context or not raw_context.strip():
            return ""
        client = self._require_model_client("llm_selective_compress")
        target_model = _resolve_fast_model(client, model, self.fast_model)
        prompt = (
            f"用户问题：{query}\n\n"
            f"原始参考上下文：\n{raw_context}\n\n"
            "请只逐字摘录与回答该问题直接相关的数值、型号、表格行以及所有"
            "“除外/不适用/严禁/不得/废止”等例外否定限制条款，删除全部无关背景："
        )
        resp = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": "你是严谨的原文忠实摘录压缩器，绝不篡改数字，绝不删去否定与例外条件。",
                },
                {"role": "user", "content": prompt},
            ],
            model=target_model,
            temperature=0.0,
            max_tokens=max_tokens,
            enable_thinking=False,
        )
        return resp.content.strip()


# ==============================================================================
# 7. ContextAssembler：生产级后检索终极上下文组装器
# ==============================================================================


class ContextAssembler:
    """生产级后检索终极上下文组装闭环。

    严格按以下不可逆顺序执行：
    1. **置信度门控截断**：清理低于 ``min_score`` 的尾部噪声（至少保底 1 条防止空窗）；
    2. **先跨版本新旧冲突检测与隔离**：检测同业务域同时存在 ``active`` 现行版与 ``deprecated`` 废止版：
       - ``drop_superseded_deprecated=True``：自动隔离剔除已废止旧版，避免占用下游 MMR 与 Token 预算；
       - ``drop_superseded_deprecated=False``：进入“对比新旧版本”并列提示模式，保留旧版并注入清晰对比警示；
    3. **再 WeKnora 风格 MMR 语义去重**：调用 ``omniloom.retrieval.fusion.mmr_select`` 驱逐近重复周报/抄送件；
    4. **首尾锚定重排 + 精确 ``TokenCounter`` 预算背包打包**：按优先级装入预算并执行 U 型首尾锚定；
    5. **引用锚点 XML 封装**：输出带 ``<evidence id="E#" cite="..." date="..." status="..." score="...">``
       的可溯源上下文与完整 ``ContextAssemblyResult`` 审计账本。
    """

    def __init__(
        self,
        doc_embeddings: Mapping[str, np.ndarray] | None = None,
        *,
        max_budget_tokens: int = 520,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.doc_embeddings: dict[str, np.ndarray] = dict(doc_embeddings) if doc_embeddings is not None else {}
        self.max_budget_tokens = max(int(max_budget_tokens), 64)
        self.token_counter = token_counter or TokenCounter()

    def assemble(
        self,
        reranked_hits: Sequence[RetrievalHit],
        *,
        min_score: float = 0.20,
        mmr_lambda: float = 0.65,
        mmr_top_k: int | None = None,
        max_per_doc: int | None = None,
        drop_superseded_deprecated: bool = True,
        enable_mmr: bool = True,
        enable_reorder: bool = True,
        max_budget_tokens: int | None = None,
        doc_embeddings: Mapping[str, np.ndarray] | None = None,
    ) -> ContextAssemblyResult:
        """执行全链路后检索上下文治理与封装，返回 ``ContextAssemblyResult``。"""
        input_hits = list(reranked_hits)
        if not input_hits:
            return ContextAssemblyResult(
                context="",
                input_count=0,
                kept_count=0,
                used_tokens=0,
                kept_ids=[],
                conflicts_detected=[],
                evidence_map={},
            )

        budget_limit = max(int(max_budget_tokens), 1) if max_budget_tokens is not None else self.max_budget_tokens
        embeddings_map = dict(doc_embeddings) if doc_embeddings is not None else self.doc_embeddings

        # Step 1：置信度门控截断，清理长尾低分噪声（保底保留首条防止全空）
        valid_hits = [h for h in input_hits if h.score >= min_score]
        if not valid_hits:
            valid_hits = input_hits[:1]

        # Step 2：先执行跨版本新旧冲突检测与隔离（不误杀纯查历史废止版本的查询）
        active_depts = {h.document.department for h in valid_hits if h.document.status == "active"}
        conflicts_detected: list[dict[str, Any]] = []
        superseded_ids: set[str] = set()
        post_conflict_hits: list[RetrievalHit] = []

        for h in valid_hits:
            doc = h.document
            if doc.status == "deprecated" and doc.department in active_depts:
                superseded_ids.add(doc.chunk_id)
                conflicts_detected.append(
                    {
                        "deprecated_chunk": doc.chunk_id,
                        "doc_id": doc.doc_id,
                        "department": doc.department,
                        "effective_year": doc.effective_year,
                        "effective_date": doc.effective_date,
                        "resolution": (
                            "已自动隔离废止版本，防止新旧条款污染生成"
                            if drop_superseded_deprecated
                            else "保留并注入跨版本并列对比警示标签"
                        ),
                    }
                )
                if drop_superseded_deprecated:
                    continue
            post_conflict_hits.append(h)

        if not post_conflict_hits:
            post_conflict_hits = valid_hits[:1]

        # Step 3：再执行 WeKnora 风格 Rerank 后 MMR 语义去重（把名额留给跨主题真证据）
        target_mmr_k = (
            min(max(int(mmr_top_k), 1), len(post_conflict_hits))
            if mmr_top_k is not None
            else len(post_conflict_hits)
        )
        if enable_mmr and embeddings_map and len(post_conflict_hits) > 1:
            from omniloom.retrieval.fusion import mmr_select

            diverse_hits = mmr_select(
                post_conflict_hits,
                embeddings_map,
                top_k=target_mmr_k,
                lambda_mult=mmr_lambda,
                max_per_doc=max_per_doc,
            )
        else:
            diverse_hits = post_conflict_hits[:target_mmr_k]

        # 构造顶部冲突审计/并列对比提示，提前计入 Token 预算避免打包超支
        conflict_note = ""
        if conflicts_detected:
            dep_ids = ", ".join(str(c["deprecated_chunk"]) for c in conflicts_detected)
            if drop_superseded_deprecated:
                conflict_note = (
                    f"<!-- conflict_guard: 已自动过滤同领域已废止历史切片 [{dep_ids}]，仅保留现行有效证据 -->\n"
                )
            else:
                conflict_note = (
                    f"<!-- conflict_compare_mode: 同领域同时存在现行有效版本与已废止历史切片 [{dep_ids}]，"
                    "请严格依据每条 evidence 的 date 与 status 属性并列对比新旧版本差异，切勿将已废止条款当作当前生效标准 -->\n"
                )

        note_tokens = self.token_counter.count(conflict_note) if conflict_note else 0
        sep_tokens = self.token_counter.count("\n\n")

        # Step 4 & 5：按优先级构建 XML 证据块 -> 精确 TokenCounter 预算背包打包 -> 首尾锚定重排
        packed_items: list[tuple[RetrievalHit, str, str, str]] = []  # (hit, eid, cite, xml_block)
        used_budget = note_tokens

        for idx, h in enumerate(diverse_hits, start=1):
            doc = h.document
            eid = f"E{idx}"
            cite = f"{doc.doc_id}#{doc.chunk_id}"
            body = (doc.clean_text or doc.text).strip()
            conflict_attr = (
                ' conflict="superseded_deprecated"'
                if (not drop_superseded_deprecated and doc.chunk_id in superseded_ids)
                else ""
            )
            xml_block = (
                f'<evidence id="{eid}" cite="{_escape_xml_attr(cite)}" '
                f'date="{_escape_xml_attr(doc.effective_date)}" '
                f'status="{_escape_xml_attr(doc.status)}" '
                f'score="{h.score:.4f}"{conflict_attr}>\n'
                f"{body}\n"
                "</evidence>"
            )
            block_tokens = self.token_counter.count(xml_block)
            incremental_tokens = block_tokens + (sep_tokens if packed_items else 0)
            # 超出 Token 预算且已至少装入 1 条核心证据时立即早停
            if used_budget + incremental_tokens > budget_limit and packed_items:
                break
            packed_items.append((h, eid, cite, xml_block))
            used_budget += incremental_tokens

        # 对最终入选的高价值证据块执行零成本 U 型首尾锚定重排（E1 锁死最首，E2 锁死最尾）
        xml_blocks = [item[3] for item in packed_items]
        ordered_xml_blocks = long_context_reorder(xml_blocks) if enable_reorder else xml_blocks

        final_context = conflict_note + "\n\n".join(ordered_xml_blocks)
        final_tokens = self.token_counter.count(final_context)
        evidence_map = {eid: cite for _, eid, cite, _ in packed_items}
        kept_ids = [h.chunk_id for h, _, _, _ in packed_items]

        return ContextAssemblyResult(
            context=final_context,
            input_count=len(input_hits),
            kept_count=len(packed_items),
            used_tokens=final_tokens,
            kept_ids=kept_ids,
            conflicts_detected=conflicts_detected,
            evidence_map=evidence_map,
        )


# ==============================================================================
# 8. 离线排序质量指标工具函数（MRR@K & NDCG@K）
# ==============================================================================


def _extract_item_id(item: str | RetrievalHit) -> str:
    if isinstance(item, RetrievalHit):
        return item.chunk_id
    return str(item)


def compute_mrr_at_k(
    ranked_items: Sequence[str | RetrievalHit | int | float],
    relevant_ids: Collection[str] | Mapping[str, float] | None = None,
    k: int = 5,
) -> float:
    """计算单个查询的 MRR@K（Mean Reciprocal Rank at K）。

    支持三种常见调用方式：
    1. ``compute_mrr_at_k(["c1", "c2"], {"c2"}, k=5)``（ID 序列 + 二值相关集合）；
    2. ``compute_mrr_at_k(hits, {"c2": 2.0}, k=5)``（``RetrievalHit`` 序列 + 分级相关性字典，增益 > 0 视为相关）；
    3. ``compute_mrr_at_k([0, 1, 0], k=5)``（直接传入相关性增益序列，值 > 0 视为相关）。
    """
    if k <= 0 or not ranked_items:
        return 0.0
    top_slice = ranked_items[: int(k)]

    if relevant_ids is None:
        for pos, val in enumerate(top_slice, start=1):
            if float(val) > 0.0:  # type: ignore[arg-type]
                return 1.0 / pos
        return 0.0

    if isinstance(relevant_ids, Mapping):
        rel_set = {str(key) for key, grade in relevant_ids.items() if float(grade) > 0.0}
    else:
        rel_set = {str(x) for x in relevant_ids}

    if not rel_set:
        return 0.0

    for pos, item in enumerate(top_slice, start=1):
        if _extract_item_id(item) in rel_set:  # type: ignore[arg-type]
            return 1.0 / pos
    return 0.0


def compute_ndcg_at_k(
    ranked_items: Sequence[str | RetrievalHit | int | float],
    relevant_ids: Collection[str] | Mapping[str, float] | None = None,
    k: int = 5,
) -> float:
    """计算单个查询的 NDCG@K（Normalized Discounted Cumulative Gain at K）。

    遵循经典指数增益公式：``DCG@K = sum((2**rel_i - 1) / log2(i + 1))``，支持二值集合、分级字典与直接增益列表。
    """
    if k <= 0 or not ranked_items:
        return 0.0
    top_k = int(k)
    top_slice = ranked_items[:top_k]

    if relevant_ids is None:
        gains = [max(0.0, float(v)) for v in top_slice]  # type: ignore[arg-type]
        ideal_gains = sorted((max(0.0, float(v)) for v in ranked_items), reverse=True)[:top_k]  # type: ignore[arg-type]
    elif isinstance(relevant_ids, Mapping):
        grade_map = {str(key): max(0.0, float(grade)) for key, grade in relevant_ids.items()}
        gains = [grade_map.get(_extract_item_id(item), 0.0) for item in top_slice]  # type: ignore[arg-type]
        ideal_gains = sorted((g for g in grade_map.values() if g > 0.0), reverse=True)[:top_k]
    else:
        rel_set = {str(x) for x in relevant_ids}
        gains = [1.0 if _extract_item_id(item) in rel_set else 0.0 for item in top_slice]  # type: ignore[arg-type]
        ideal_gains = [1.0] * min(len(rel_set), top_k)

    if not ideal_gains:
        return 0.0

    dcg = sum((2.0**rel - 1.0) / math.log2(pos + 1) for pos, rel in enumerate(gains, start=1) if rel > 0.0)
    idcg = sum((2.0**rel - 1.0) / math.log2(pos + 1) for pos, rel in enumerate(ideal_gains, start=1) if rel > 0.0)
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg
