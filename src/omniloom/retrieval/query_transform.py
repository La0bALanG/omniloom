"""查询优化变换引擎（Pre-Retrieval Query Optimization Suite，完整覆盖 7+1 生产级策略）。

核心策略清单：
1. `enrich_context`：多轮对话指代消解与省略主语补全；
2. `expand_lexical`：零 LLM 延迟 RAGFlow 词性降权 + 一线黑话/同义词扩展；
3. `generate_multi_queries`：多视角互补查询改写（默认保留原句防语义漂移）；
4. `decompose`：跨文档多意图复合问句原子拆解；
5. `step_back`：退一步上位抽象（ICLR 2024，剥离个案噪声直击通用制度）；
6. `cot_expand`：BRIGHT（ICLR 2025）风格因果推理查询扩展（严格零私域编码/参数编造防线）；
7. `hyde`：假设性文档生成（ACL 2023，内置私域故障码/型号/接口路径正则检测护栏 `guard_private_codes=True`）；
8. `parse_self_query`：自然语言到结构化元数据过滤条件解析（强制服务端 `max_access_level` ACL 注入，剥离模型侧任何权限越权输出）。

工程约束：
- 零硬编码与零私有路径依赖，所有 LLM 调用通过依赖注入的 `model_client.chat(...)` 完成；
- 默认快模型优先读取显式 `model` 参数 -> 实例 `fast_model` -> `model_client.config.vlm_model`，并强制关闭深度思考与温度归零以压低在线检索延迟。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from typing import Any

from omniloom.retrieval.lexical import EXACT_ID_PATTERN, RAGFlowTermWeighter
from omniloom.retrieval.schema import QueryTransformResult

# 允许 Self-Query 解析的合法文档状态枚举
_ALLOWED_STATUSES: frozenset[str] = frozenset({"active", "deprecated", "draft"})

# 禁止由 LLM 生成或覆写的安全敏感过滤键（必须由服务端鉴权上下文硬注入）
_SECURITY_FILTER_KEYS: frozenset[str] = frozenset({"access_level", "max_access_level", "access_level_rank"})


def _parse_json_list(raw: str, fallback: list[str]) -> list[str]:
    """容错解析大模型输出的 JSON 字符串数组，格式异常时自动回退保障在线链路不断裂。"""
    if not raw:
        return list(fallback)
    try:
        match = re.search(r"\[.*\]", raw, flags=re.S)
        arr = json.loads(match.group(0) if match else raw)
        if not isinstance(arr, list):
            return list(fallback)
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in arr:
            text = str(item).strip()
            if text and text not in seen:
                seen.add(text)
                cleaned.append(text)
        return cleaned if cleaned else list(fallback)
    except Exception:
        return list(fallback)


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    """容错解析大模型输出的 JSON 对象，兼容 Markdown 代码围栏与前后解释文字。"""
    if not raw:
        return None
    try:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        data = json.loads(match.group(0) if match else raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _dedupe_queries(queries: Sequence[str]) -> list[str]:
    """保序去重并清理空白查询项。"""
    out: list[str] = []
    seen: set[str] = set()
    for q in queries:
        item = str(q).strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


class QueryTransformer:
    """OmniLoom 生产级查询优化变换器（集成 7+1 预检索改写与安全护栏）。"""

    def __init__(
        self,
        model_client: Any = None,
        term_weighter: RAGFlowTermWeighter | None = None,
        fast_model: str | None = None,
    ) -> None:
        self.model_client = model_client
        self.term_weighter = term_weighter or RAGFlowTermWeighter()
        self.fast_model = fast_model

    def _resolve_model(self, model: str | None = None) -> str | None:
        """按优先级解析轻量快模型：显式参数 > 构造 `fast_model` > `client.config.vlm_model` > `client.vlm_model`。"""
        if model:
            return model
        if self.fast_model:
            return self.fast_model
        cfg = getattr(self.model_client, "config", None)
        if cfg is not None:
            vlm = getattr(cfg, "vlm_model", None)
            if vlm:
                return str(vlm)
        direct_vlm = getattr(self.model_client, "vlm_model", None)
        return str(direct_vlm) if direct_vlm else None

    def _chat_fast(
        self,
        sys_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 360,
        model: str | None = None,
    ) -> tuple[str, float]:
        """封装低延迟轻量模型调用（`temperature=0.0` + `enable_thinking=False`），兼容 `OmniModelClient` 与测试桩。"""
        if self.model_client is None:
            raise ValueError("当前查询变换策略依赖大模型推理，请向 QueryTransformer 注入有效的 model_client。")

        target_model = self._resolve_model(model)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        t0 = time.perf_counter()
        resp = self.model_client.chat(
            messages=messages,
            model=target_model,
            temperature=0.0,
            max_tokens=max_tokens,
            enable_thinking=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(resp, str):
            return resp.strip(), round(elapsed_ms, 2)
        content = str(getattr(resp, "content", "") or "").strip()
        resp_ms = getattr(resp, "latency_ms", None)
        latency_ms = float(resp_ms) if isinstance(resp_ms, (int, float)) and resp_ms > 0 else elapsed_ms
        return content, round(latency_ms, 2)

    # --------------------------------------------------------------------------
    # 策略 1：Enrich 多轮对话指代补全
    # --------------------------------------------------------------------------
    def enrich_context(
        self,
        query: str,
        history: Sequence[tuple[str, str] | dict[str, str]],
        *,
        model: str | None = None,
    ) -> QueryTransformResult:
        """多轮指代消解与主语补全：结合历史轮次将省略主语/代词的追问改写为完整独立检索句。

        兼容两种历史格式：
        - `[(user_text, assistant_text), ...]` 二元组序列；
        - `[{"role": "user"|"assistant", "content": "..."}, ...]` OpenAI 消息字典序列。
        """
        if not history:
            return QueryTransformResult(
                original_query=query,
                strategy="enrich_context",
                queries=[query],
                latency_ms=0.0,
                notes="历史对话为空，跳过指代补全并保留原查询。",
            )

        hist_lines: list[str] = []
        for turn in history:
            if isinstance(turn, dict):
                role = "用户" if str(turn.get("role", "")).lower() == "user" else "助手"
                content = str(turn.get("content", "")).strip()
                if content:
                    hist_lines.append(f"{role}：{content}")
            elif isinstance(turn, (tuple, list)) and len(turn) >= 2:
                u_msg = str(turn[0]).strip()
                a_msg = str(turn[1]).strip()
                if u_msg:
                    hist_lines.append(f"用户：{u_msg}")
                if a_msg:
                    hist_lines.append(f"助手：{a_msg}")

        if not hist_lines:
            return QueryTransformResult(
                original_query=query,
                strategy="enrich_context",
                queries=[query],
                latency_ms=0.0,
                notes="历史对话无有效文本，保留原查询。",
            )

        prompt = (
            "【历史对话】\n"
            + "\n".join(hist_lines)
            + f"\n\n【最新追问】\n{query}\n\n"
            "请将其改写为一句主语完整、不依赖上下文的独立检索查询（只输出改写后的问句，不要解释）："
        )
        rewritten, ms = self._chat_fast(
            "你是企业多轮对话指代消解助手，仅输出改写后的一句完整检索查询。",
            prompt,
            max_tokens=160,
            model=model,
        )
        final_q = rewritten or query
        return QueryTransformResult(
            original_query=query,
            strategy="enrich_context",
            queries=[final_q],
            latency_ms=ms,
        )

    # --------------------------------------------------------------------------
    # 策略 2：零 LLM 延迟 RAGFlow 词性降权 + 同义词/黑话扩展
    # --------------------------------------------------------------------------
    def expand_lexical(
        self,
        query: str,
        *,
        synonym_decay: float = 0.25,
        max_expansion_terms: int = 12,
    ) -> QueryTransformResult:
        """零 LLM 延迟词法同义词与一线黑话扩展（亚毫秒级，无需任何网络调用）。"""
        t0 = time.perf_counter()
        base_terms = self.term_weighter.extract_weighted_terms(
            query,
            expand_synonyms=False,
        )
        expanded_terms = self.term_weighter.extract_weighted_terms(
            query,
            expand_synonyms=True,
            synonym_decay=synonym_decay,
        )
        # 提取由同义词/黑话词表新引入的标准术语，按增益权重降序保留
        added_pairs: list[tuple[str, float]] = []
        for term, weight in expanded_terms.items():
            delta = weight - base_terms.get(term, 0.0)
            if delta > 1e-9 and term not in query.lower():
                added_pairs.append((term, delta))
        added_pairs.sort(key=lambda item: item[1], reverse=True)
        added_terms = [t for t, _ in added_pairs[: max(0, max_expansion_terms)]]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if added_terms:
            expanded_query = f"{query} {' '.join(added_terms)}".strip()
            notes = f"命中零延迟同义词扩展 {len(added_terms)} 项：{', '.join(added_terms)}"
        else:
            expanded_query = query
            notes = "未触发黑话同义词扩展，保留原查询。"

        return QueryTransformResult(
            original_query=query,
            strategy="expand_lexical",
            queries=[expanded_query],
            latency_ms=elapsed_ms,
            notes=notes,
        )

    # --------------------------------------------------------------------------
    # 策略 3：Multi-Query 多视角互补改写
    # --------------------------------------------------------------------------
    def generate_multi_queries(
        self,
        query: str,
        *,
        num_queries: int = 3,
        include_original: bool = True,
        model: str | None = None,
    ) -> QueryTransformResult:
        """多视角查询扩展：将口语/模糊提问改写为多条互补规范检索句（默认保留原句防漂移）。"""
        n = max(1, int(num_queries))
        prompt = (
            f'原问题：“{query}”\n'
            f"请从技术规范、指标/合规条款、业务场景等不同角度生成 {n} 条互补的规范检索查询，"
            '仅输出合法 JSON 字符串数组，例如 ["...", "..."]。'
        )
        raw, ms = self._chat_fast(
            "你是检索查询多视角扩展器，只输出合法 JSON 字符串数组。",
            prompt,
            max_tokens=260,
            model=model,
        )
        variants = _parse_json_list(raw, [query])[:n]
        combined = _dedupe_queries([query, *variants] if include_original else variants)
        return QueryTransformResult(
            original_query=query,
            strategy="multi_query",
            queries=combined or [query],
            latency_ms=ms,
            notes=f"生成多视角变体 {len(variants)} 条（include_original={include_original}）。",
        )

    # --------------------------------------------------------------------------
    # 策略 4：Query Decomposition 复合问句原子拆解
    # --------------------------------------------------------------------------
    def decompose(
        self,
        query: str,
        *,
        max_sub_queries: int = 3,
        model: str | None = None,
    ) -> QueryTransformResult:
        """复合问句拆解：将跨文档多意图提问拆分为若干各自聚焦单一主题的原子子查询。"""
        limit = max(2, int(max_sub_queries))
        prompt = (
            f'复合问题：“{query}”\n'
            f"请拆解为 2 至 {limit} 条相互独立、各自聚焦单一文档主题的原子子查询，"
            "仅输出合法 JSON 字符串数组。"
        )
        raw, ms = self._chat_fast(
            f"你是复合问题原子拆解器，只输出包含 2~{limit} 条独立子查询的 JSON 字符串数组。",
            prompt,
            max_tokens=260,
            model=model,
        )
        sub_queries = _parse_json_list(raw, [query])[:limit]
        return QueryTransformResult(
            original_query=query,
            strategy="decompose",
            queries=sub_queries or [query],
            latency_ms=ms,
            notes=f"拆解出 {len(sub_queries)} 条原子子查询。",
        )

    # --------------------------------------------------------------------------
    # 策略 5：Step-Back 退一步上位抽象（ICLR 2024）
    # --------------------------------------------------------------------------
    def step_back(
        self,
        query: str,
        *,
        include_original: bool = False,
        model: str | None = None,
    ) -> QueryTransformResult:
        """Step-Back 上位抽象：剥离个案日期/人名/具体金额等细节，提炼通用制度/原理检索查询。"""
        prompt = (
            f'具体个案提问：“{query}”\n'
            "请剥离具体日期、人名、同行人数与具体个案金额，抽象成一句用于检索通用规章标准或上位原理的查询"
            "（只输出一句抽象查询，不要解释）："
        )
        abstract_q, ms = self._chat_fast(
            "你是 Step-Back 上位规则抽象助手，只输出一句高度概括的制度或原理检索查询。",
            prompt,
            max_tokens=150,
            model=model,
        )
        final_abs = abstract_q or query
        out_queries = _dedupe_queries([final_abs, query] if include_original else [final_abs])
        return QueryTransformResult(
            original_query=query,
            strategy="step_back",
            queries=out_queries or [query],
            latency_ms=ms,
        )

    # --------------------------------------------------------------------------
    # 策略 6：BRIGHT（ICLR 2025）风格 CoT 推理查询扩展（零私域编造防线）
    # --------------------------------------------------------------------------
    def cot_expand(
        self,
        query: str,
        *,
        append_to_query: bool = True,
        model: str | None = None,
    ) -> QueryTransformResult:
        """BRIGHT（ICLR 2025）风格 CoT 推理查询扩展：只推演通用机理与排查方向，严禁编造私域编号/参数。"""
        sys_prompt = (
            "你是工业与企业检索推理助手（BRIGHT CoT Query Expansion）。"
            "请基于工程物理与业务常识分析用户描述的现象，列出最可能的根因方向、排查对象和关联专业术语，"
            "组成一段不超过 75 字的紧凑检索扩展句。"
            "红线：绝对禁止猜测或编造任何公司内部具体故障码编号、具体参数阈值或虚构零件型号！"
        )
        cot_clue, ms = self._chat_fast(
            sys_prompt,
            f"现象与问题：{query}",
            max_tokens=180,
            model=model,
        )

        # 后置零私域编造校验：若模型仍臆造出原问句中不存在的精确编码，自动剥离防污染检索空间
        orig_codes = {m.group(0).lower() for m in EXACT_ID_PATTERN.finditer(query)}
        hallucinated: list[str] = []

        def _strip_invented_code(match: re.Match[str]) -> str:
            code = match.group(0)
            if code.lower() not in orig_codes:
                hallucinated.append(code)
                return ""
            return code

        sanitized_clue = re.sub(r"\s{2,}", " ", EXACT_ID_PATTERN.sub(_strip_invented_code, cot_clue)).strip()
        if not sanitized_clue:
            final_q = query
        elif append_to_query:
            final_q = f"{query}\n推理线索：{sanitized_clue}"
        else:
            final_q = sanitized_clue

        notes = sanitized_clue
        if hallucinated:
            notes = f"{sanitized_clue} | [护栏已清理臆造私域编码: {', '.join(hallucinated)}]"

        return QueryTransformResult(
            original_query=query,
            strategy="cot_expand",
            queries=[final_q],
            latency_ms=ms,
            guarded=bool(hallucinated),
            notes=notes,
        )

    # --------------------------------------------------------------------------
    # 策略 7：HyDE 假设性文档生成（内置私域编码/故障码防编造护栏）
    # --------------------------------------------------------------------------
    @staticmethod
    def detect_private_codes(query: str) -> list[str]:
        """检测问句中的企业私域编号、故障码、硬件型号、服务号或 API 路由路径。"""
        seen: set[str] = set()
        found: list[str] = []
        for match in EXACT_ID_PATTERN.finditer(query or ""):
            code = match.group(0).strip()
            low = code.lower()
            if code and low not in seen:
                seen.add(low)
                found.append(code)
        return found

    def hyde(
        self,
        query: str,
        *,
        guard_private_codes: bool = True,
        fallback_to_cot: bool = False,
        model: str | None = None,
    ) -> QueryTransformResult:
        """HyDE（ACL 2023）假设性文档生成，内置私域编号/故障码正则检测护栏。

        当 `guard_private_codes=True` 且问句含精确私域编号（如 `ERR-4093`、`NT-X800-Pro`、`/v1/rag/rerank`）时：
        - 主动触发护栏阻断 HyDE（防止大模型编造虚假阈值或参数误导向量检索）；
        - 若 `fallback_to_cot=True` 且已注入 `model_client`，自动平滑降级至零编造 `cot_expand`；
        - 否则零延迟原样回退 `queries=[query]` 并置 `guarded=True`。
        """
        private_codes = self.detect_private_codes(query) if guard_private_codes else []
        if private_codes:
            if fallback_to_cot and self.model_client is not None:
                cot_res = self.cot_expand(query, append_to_query=True, model=model)
                return QueryTransformResult(
                    original_query=query,
                    strategy="hyde_guarded_cot",
                    queries=cot_res.queries,
                    latency_ms=cot_res.latency_ms,
                    guarded=True,
                    notes=f"检测到私域编码 {private_codes}，触发 HyDE 护栏并自动降级为 BRIGHT CoT：{cot_res.notes}",
                )
            return QueryTransformResult(
                original_query=query,
                strategy="hyde",
                queries=[query],
                latency_ms=0.0,
                guarded=True,
                notes=f"检测到私域编码 {private_codes}，已触发 HyDE 防编造护栏并回退原查询。",
            )

        prompt = (
            f"问题：{query}\n"
            "请直接撰写一段约 90 字、像正式企业技术文档一样的详尽解答正文，用于文档对文档向量相似度检索："
        )
        hypo_doc, ms = self._chat_fast(
            "你是技术文档起草助手，直接输出假设性技术解答段落。",
            prompt,
            max_tokens=220,
            model=model,
        )
        return QueryTransformResult(
            original_query=query,
            strategy="hyde",
            queries=[hypo_doc or query],
            latency_ms=ms,
            guarded=False,
        )

    # --------------------------------------------------------------------------
    # 策略 8（+1）：Self-Query 结构化过滤器解析（服务端硬 ACL 强注入隔离）
    # --------------------------------------------------------------------------
    def parse_self_query(
        self,
        query: str,
        *,
        allowed_departments: Sequence[str] | None = None,
        max_access_level: str | None = None,
        enforced_filters: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> QueryTransformResult:
        """从自然语言查询中抽取纯净语义查询与结构化元数据过滤条件。

        安全隔离设计：
        1. 严禁采信 LLM 输出的任何 `access_level` / `max_access_level` 字段（阻断 Prompt Injection 越权）；
        2. 服务端通过 `max_access_level` 与 `enforced_filters` 硬注入权限及租户边界；
        3. 即使模型 JSON 解析失败，仍 100% 强制保留服务端注入的安全过滤条件。
        """
        dept_schema = (
            "null|" + "|".join(f'"{d}"' for d in allowed_departments)
            if allowed_departments
            else 'null|"finance"|"ops"|"hardware"|"rd"|"hr"|"legal"|"executive"|"general"'
        )
        sys_prompt = (
            "你是企业检索查询解析器。请从用户提问中提取结构化过滤条件，仅输出合法 JSON："
            f'{{"clean_query": "...", "filters": {{"department": {dept_schema}, '
            '"effective_year": null|整数年份, "status": null|"active"|"deprecated"|"draft"}}。'
            "规则：只有用户明确提到具体年份或旧版/废止/历史/现行/新版时才填写 effective_year 和 status；"
            "只有用户明确提到部门时才填写 department；未明确提及的字段一律填 null。"
            "绝不要输出 access_level 等权限字段。"
        )
        raw, ms = self._chat_fast(sys_prompt, query, max_tokens=240, model=model)
        data = _parse_json_object(raw)

        clean_query = query
        parsed_filters: dict[str, Any] = {}
        parse_ok = False

        if data is not None:
            parse_ok = True
            cq = str(data.get("clean_query") or "").strip()
            if cq:
                clean_query = cq
            raw_filters = data.get("filters")
            if isinstance(raw_filters, dict):
                for key, val in raw_filters.items():
                    if key in _SECURITY_FILTER_KEYS or val is None or val == "":
                        continue
                    if key == "effective_year":
                        try:
                            parsed_filters[key] = int(val)
                        except (TypeError, ValueError):
                            continue
                    elif key == "status":
                        st = str(val).strip().lower()
                        if st in _ALLOWED_STATUSES:
                            parsed_filters[key] = st
                    elif key == "department":
                        dept = str(val).strip()
                        if allowed_departments and dept not in allowed_departments:
                            continue
                        parsed_filters[key] = dept
                    else:
                        parsed_filters[key] = val

        # 服务端强注入安全隔离字段（无论模型输出如何，不可被覆盖）
        if enforced_filters:
            for k, v in enforced_filters.items():
                if v is not None and v != "":
                    parsed_filters[k] = v
        if max_access_level:
            parsed_filters["max_access_level"] = str(max_access_level).strip().lower()

        notes = "解析成功" if parse_ok else "JSON 解析异常，已安全回退原查询并保留服务端强注入过滤。"
        if max_access_level:
            notes += f"（已强制注入 max_access_level={parsed_filters['max_access_level']}）"

        return QueryTransformResult(
            original_query=query,
            strategy="self_query",
            queries=[clean_query],
            filters=parsed_filters,
            latency_ms=ms,
            guarded=bool(max_access_level or enforced_filters),
            notes=notes,
        )


__all__ = ["QueryTransformer"]
