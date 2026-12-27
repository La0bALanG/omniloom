# ==============================================================================
# omniloom/chunking/benchmark.py
# Layer 3 核心引擎：离线多配方双层自动基准选型器（ChunkStrategyBenchmarker）
# 面向“冷启动接入新知识库资产，科学选定最佳切片配方”场景：
#   - 第一轮（零 LLM / 毫秒级）：8 项结构质量门禁 + Python AST 合法率 + Embedding 越界/碎片体检 -> 0~100 结构分
#   - 第二轮（抽样跨模态检索对比）：支持人工 Golden QA 或 LLM/确定性分层合成跨模态评测题，
#     计算 Recall@1 / Recall@3 / MRR@5、分模态 Recall@3 与综合帕累托总分，自动输出最优 recipe.json
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法

import json  # 反序列化 LLM 合成评测题 JSON 与人工题集文件
import re  # 提取确定性锚点词、解析函数名/表格单元格/公式变量
import time  # 精确计量各配方切分耗时与总评测耗时
from collections import Counter, defaultdict  # 统计路由决策与分模态召回率
from collections.abc import Callable
from pathlib import Path  # 支持直接传入目录、文件列表或题集路径
from typing import TYPE_CHECKING, Any  # 回调与通用类型标注

import numpy as np  # 内存余弦相似度矩阵计算

from omniloom.chunking.base import (  # 共享记忆化 Token 计数器与模型回调解析工具
    TokenCounter,
    resolve_embed_fn,
    resolve_llm_chat_fn,
    resolve_llm_fn,
)
from omniloom.chunking.profiler import DocumentProfiler, get_builtin_recipe  # 复用 Layer 2 文档画像器与内置配方库
from omniloom.chunking.schema import (  # 导入基准选型全部强类型数据契约
    BenchmarkReport,  # 离线基准选型总报告
    Chunk,  # 标准切片实体
    ChunkDocument,  # 标准输入文档
    ChunkingRecipe,  # 可落盘切片配方
    RecipeEvalResult,  # 单配方双层评分成绩单
    SyntheticEvalQuery,  # 跨模态标准评测题
)
from omniloom.chunking.strategies.hybrid_modal import HybridModalChunker  # 旗舰全模态异构路由策略
from omniloom.chunking.strategies.ir_rechunker import IRRechunker  # 双轨解析与传统 IR 对照基线
from omniloom.chunking.validator import compute_structural_score, validate_chunks  # 8 项结构门禁 + 0~100 综合结构分

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

EmbedFn = Callable[[list[str]], np.ndarray]  # 向量编码回调类型别名
LLMTextFn = Callable[[str, str], str]  # 纯文本生成回调类型别名
LLMCachedChatFn = Callable[[str, str], dict[str, Any] | str]  # 带前缀缓存对话回调类型别名

# 用于确定性合成评测题时识别 Python/TS 函数名或类名
_CODE_DEF_RE = re.compile(r"(?:async\s+def|def|class|function|interface)\s+([A-Za-z_][A-Za-z0-9_]{2,})")
# 提取中英文较长实词作为离线兜底锚点
_CN_TERM_RE = re.compile(r"[\u4e00-\u9fff]{3,10}")
_EN_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.-]{4,28}\b")


def _norm_ws(text: str) -> str:  # 折叠所有空白字符用于容错锚点匹配（兼容 OCR 空格差异）
    """将文本小写并移除全部空白字符，用于防空白漂移的精确锚点复核。"""
    return re.sub(r"\s+", "", (text or "").lower())  # 去空白小写化


def _anchor_in_text(anchor: str, text: str) -> bool:  # 判定单个锚点词是否真实命中目标文本
    """同时支持原始大小写无关匹配与去空白兜底匹配。"""
    if not anchor:  # 空锚点直接返回 False
        return False  # 无效锚点
    low_a = anchor.lower().strip()  # 规范化锚点
    if low_a in (text or "").lower():  # 优先精确子串匹配
        return True  # 命中
    return _norm_ws(low_a) in _norm_ws(text)  # 容错处理中文数字与单位间的空格差异


def _is_chunk_hit_query(chunk: Chunk, query: SyntheticEvalQuery, parent_map: dict[str, Chunk] | None = None) -> bool:  # 判断切片是否命中评测题真值
    """检查候选切片（及其父块回查原文）是否归属目标文档且命中全部必需关键事实锚点。"""
    if query.source_doc_id and chunk.metadata.doc_id != query.source_doc_id:  # 跨文档时校验来源文档一致
        return False  # 文档不匹配直接判否
    if not query.must_contain:  # 无锚点时回退文档匹配
        return True  # 仅校验文档一致
    # 合并切片自身展示正文与（若有）父块回查原文进行事实覆盖校验
    search_pool = chunk.display_text or ""  # 基础展示正文
    if parent_map and chunk.metadata.parent_id and chunk.metadata.parent_id in parent_map:  # Small-to-Big 父块回查补充上下文
        search_pool = f"{search_pool}\n{parent_map[chunk.metadata.parent_id].display_text}"  # 联合检查
    elif chunk.metadata.window_context:  # 窗口扩展上下文补充
        search_pool = f"{search_pool}\n{chunk.metadata.window_context}"  # 联合检查
    return all(_anchor_in_text(anchor, search_pool) for anchor in query.must_contain)  # 全部锚点命中才算严格命中


class _CachedEmbedder:  # 轻量进程内文本向量缓存，多配方对比时避免重复编码相同片段
    """面向多配方离线对比的去重 Embedding 缓存代理：相同文本只调 1 次模型，显著提速降费。"""

    def __init__(self, embed_fn: EmbedFn) -> None:  # 封装底层向量编码函数
        self._embed_fn = embed_fn  # 原始向量编码回调
        self._cache: dict[str, np.ndarray] = {}  # 文本 -> L2 归一化向量缓存
        self.total_requests = 0  # 累计请求编码文本条数
        self.cache_hits = 0  # 命中缓存省下的编码条数

    def encode(self, texts: list[str]) -> np.ndarray:  # 批量编码并自动命中缓存
        """批量返回 L2 归一化二维浮点向量矩阵，自动复用已编码文本向量。"""
        if not texts:  # 空输入返回空矩阵
            return np.zeros((0, 0), dtype=np.float32)  # 空二维数组
        self.total_requests += len(texts)  # 累加总请求数
        missing: list[str] = []  # 收集未命中缓存的新文本
        seen_miss: set[str] = set()  # 批次内去重
        for t in texts:  # 检查缓存命中情况
            if t in self._cache:  # 缓存命中
                self.cache_hits += 1  # 累加命中数
            elif t not in seen_miss:  # 未命中且批次内首次出现
                missing.append(t)  # 加入待编码列表
                seen_miss.add(t)  # 批次内去重登记

        if missing:  # 仅对未缓存文本发起真实批量编码
            vecs = np.asarray(self._embed_fn(missing), dtype=np.float32)  # 调用真实 Embedding 模型
            if vecs.ndim == 1:  # 单条向量升维为二维矩阵
                vecs = vecs.reshape(1, -1)  # 统一二维形状
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)  # 计算 L2 范数
            norms = np.where(norms > 1e-12, norms, 1.0)  # 防止零向量除零
            vecs = vecs / norms  # 执行单位 L2 归一化以便直接矩阵点积算余弦相似度
            for txt, vec in zip(missing, vecs, strict=True):  # 写入去重缓存
                self._cache[txt] = vec  # 落入缓存字典

        return np.vstack([self._cache[t] for t in texts]).astype(np.float32)  # 按原顺序拼回向量矩阵


class ChunkStrategyBenchmarker:  # Layer 3 核心类：离线抽样多配方双层自动基准选型器
    """离线多配方自动基准选型器：第一轮结构门禁快筛 + 第二轮跨模态检索帕累托对比 -> 输出最优 recipe.json。"""

    def __init__(  # 注入可选向量回调、LLM 回调、统一模型客户端与 Embedding 窗口上限
        self,  # 当前基准选型器实例
        embed_fn: EmbedFn | None = None,  # 可选 Embedding 回调（提供时开启第二轮真实检索对比）
        llm_fn: LLMTextFn | None = None,  # 可选 LLM 回调（供自动合成跨模态评测题与摘要增强配方使用）
        llm_chat_fn: LLMCachedChatFn | None = None,  # 可选前缀缓存对话回调
        max_embed_tokens: int = 512,  # Embedding 模型安全上下文参考上限（用于量化超限截断风险）
        token_counter: TokenCounter | None = None,  # 可选共享 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端（自动绑定 embed / llm 回调）
    ) -> None:  # 构造函数无返回值
        self.model_client = model_client  # 可选统一模型客户端
        self.embed_fn = resolve_embed_fn(embed_fn, model_client)  # 向量编码回调
        self.llm_fn = resolve_llm_fn(llm_fn, model_client)  # LLM 纯文本回调
        self.llm_chat_fn = resolve_llm_chat_fn(llm_chat_fn, model_client)  # LLM 前缀缓存对话回调
        self.max_embed_tokens = max_embed_tokens  # Embedding 安全窗口阈值
        self.token_counter = token_counter or TokenCounter()  # 共享计数器
        self.profiler = DocumentProfiler(token_counter=self.token_counter, model_client=model_client)  # 内部复用 Layer 2 文档画像器

    def _load_documents(self, docs_or_paths: list[ChunkDocument | str | Path] | Path | str) -> list[ChunkDocument]:  # 统一加载单文件、目录或文档列表
        """加载样本知识资产：支持目录递归扫描（自动忽略 macOS ._* 文件）、文件路径列表或 ChunkDocument 列表。"""
        items: list[ChunkDocument | str | Path] = []  # 待加载输入列表
        if isinstance(docs_or_paths, (str, Path)):  # 单个路径（文件或目录）
            p = Path(docs_or_paths)  # 转为 Path 对象
            if p.is_dir():  # 目录模式自动扫描全部 .md 资产
                items = sorted(f for f in p.rglob("*.md") if f.is_file() and not f.name.startswith("._") and f.name.lower() != "readme.md")  # 过滤 macOS 隐藏文件
            else:  # 单文件
                items = [p]  # 封装为单元素列表
        else:  # 已是列表
            items = list(docs_or_paths)  # 浅拷贝列表

        loaded: list[ChunkDocument] = []  # 标准化后的 ChunkDocument 列表
        norm_helper = IRRechunker(token_counter=self.token_counter)  # 复用标准化工具吸收 Frontmatter 标签
        for item in items:  # 逐项加载
            if isinstance(item, Path) or (isinstance(item, str) and len(item) < 512 and Path(item).is_file()):  # 本地文件自动配对 .content_list.json
                doc = ChunkDocument.from_file(item)  # 自动双轨加载
            else:  # 已有文档对象或纯文本
                doc = norm_helper.normalize_document(item)  # 标准化
            loaded.append(norm_helper.normalize_document(doc))  # 统一规范标签与元数据
        return loaded  # 返回标准化样本集

    def synthesize_eval_queries(  # 按五类模态分层抽样自动合成零幻觉跨模态评测题（LLM 优先，离线确定性兜底）
        self,  # 当前基准选型器实例
        docs: list[ChunkDocument],  # 样本知识资产列表
        max_queries_per_modality: int = 2,  # 每个模态最多抽取的评测题数
        use_llm: bool = True,  # 是否在提供 llm_fn 时用 LLM 生成自然语言提问
    ) -> tuple[list[SyntheticEvalQuery], str]:  # 返回 (跨模态评测题集, 题集来源标识)
        """从样本集的 text / code / table / formula / visual 五类原始块分层抽样合成带原文锚点校验的评测题。"""
        # 1. 利用大预算双轨解析器按模态收集候选原始块（过滤参考文献、目录与极短块）
        parser = IRRechunker(max_tokens=100000, split_large_tables=False, reference_mode="skip", toc_mode="skip", token_counter=self.token_counter)  # 仅抽主体业务块
        modality_pools: dict[str, list[tuple[ChunkDocument, Any]]] = defaultdict(list)  # 模态 -> [(doc, part)]

        for doc in docs:  # 遍历样本集中的每篇文档
            _, parts, _ = parser.extract_ir_parts(doc)  # 零损耗提取原始 Part 流
            for p in parts:  # 按模态分池（跳过纯标题与极短块）
                if p.part_type == "title" or p.chunk_role != "standard":  # 跳过标题和辅助块
                    continue  # 跳过
                tok = self.token_counter.count(p.content)  # 统计块体积
                if tok < 25:  # 跳过信息量过低的极短段
                    continue  # 跳过
                mod = "visual" if p.part_type == "visual_compound" else p.part_type  # 统一视觉模态名
                if mod in {"text", "code", "table", "formula", "visual"}:  # 仅收录五大核心模态
                    modality_pools[mod].append((doc, p))  # 入对应模态候选池

        # 优先挑选信息密度更高、更有代表性的块（如超长代码块优先中后段函数、复杂公式/表格优先）
        selected_samples: list[tuple[str, ChunkDocument, Any]] = []  # 待出题的 (模态, 文档, Part) 样本
        for mod in ("code", "formula", "table", "visual", "text"):  # 按模态顺序均衡抽样
            pool = modality_pools.get(mod, [])  # 取出对应模态候选池
            if not pool:  # 文档集不含该模态则跳过
                continue  # 继续下一模态
            # 按 Token 长度降序优先挑选实质内容丰富的块，保证长代码/长公式/大表必被覆盖
            pool.sort(key=lambda pair: self.token_counter.count(pair[1].content), reverse=True)  # 降序选代表块
            for doc_item, part_item in pool[:max_queries_per_modality]:  # 每模态取前 K 个代表块
                selected_samples.append((mod, doc_item, part_item))  # 收录出题样本

        queries: list[SyntheticEvalQuery] = []  # 收集通过反幻觉校验的标准评测题
        used_llm_any = False  # 记录是否真实使用了 LLM 合成

        for idx, (mod, doc_item, part_item) in enumerate(selected_samples, start=1):  # 逐样本出题并校验原文锚点
            q_id = f"SYN_{idx:02d}"  # 生成顺序题号
            raw_content = part_item.content.strip()  # 完整原始块文本
            # 若代码块极长，重点截取后半段函数区出题，以真实检验“不拆巨型代码块会导致后半段检索盲区”！
            focus_snippet = raw_content  # 默认全文聚焦
            if mod == "code" and self.token_counter.count(raw_content) > 350:  # 巨型代码块聚焦中后段函数检验拆片价值
                lines = raw_content.splitlines()  # 按行切分
                mid = max(len(lines) // 2, 1)  # 定位中后段起点
                focus_snippet = "\n".join(lines[mid:])[:1500]  # 聚焦后半段实现出题
            else:  # 其余模态截断至前 1500 字供出题
                focus_snippet = raw_content[:1500]  # 控制提示词长度

            synth_q: SyntheticEvalQuery | None = None  # 初始化当前题对象
            if use_llm and self.llm_fn is not None:  # 路径 A：调用 LLM 生成贴近真实工程师口吻的跨模态问答
                synth_q = self._synthesize_single_query_llm(q_id, mod, doc_item, focus_snippet, raw_content)  # LLM 合成并校验真值锚点
                if synth_q is not None:  # LLM 合成并通过零幻觉反验
                    used_llm_any = True  # 标记已使用 LLM 合成
            if synth_q is None:  # 路径 B：离线零 LLM 确定性兜底合成（保证单测与无网模式稳定）
                synth_q = self._synthesize_single_query_deterministic(q_id, mod, doc_item, focus_snippet, raw_content)  # 确定性抽题
            if synth_q is not None:  # 仅收录合法有效评测题
                queries.append(synth_q)  # 追加至题集

        source_tag = "llm_synthesized" if used_llm_any else "deterministic_synthesized"  # 标明题集真实来源
        return queries, source_tag  # 返回跨模态标准评测题集与来源标签

    def _synthesize_single_query_llm(  # 单样本 LLM 跨模态出题 + 强制原文锚点反验（零幻觉门禁）
        self,
        q_id: str,
        modality: str,
        doc: ChunkDocument,
        focus_snippet: str,
        full_block_text: str,
    ) -> SyntheticEvalQuery | None:
        """调用 LLM 为单个模态块生成真实查询问句与 1~2 个原文精确锚点，并反验锚点确在原文中。"""
        assert self.llm_fn is not None  # 仅在存在 llm_fn 时调用
        sys_prompt = (
            "你是 RAG 检索评测集构建专家。请基于给定的文档片段，生成 1 道工程师/研究员会真实提出的检索问题，"
            "并给出 1~2 个**必须原字原样出现在片段中**的关键实体、函数名、参数值或数学符号作为命中判定锚点。\n"
            "只返回严格 JSON：{\"query\": \"...\", \"must_contain\": [\"锚点1\", \"锚点2\"]}"
        )
        user_prompt = (
            f"来源文档: {doc.source_name}\n考察模态: {modality}\n"
            f"请针对以下片段内容出 1 道具体事实/实现类检索题（不要泛泛问'这段讲了什么'）：\n\n{focus_snippet}"
        )
        try:  # 容错调用与反幻觉核验
            raw = str(self.llm_fn(sys_prompt, user_prompt)).strip()  # 调用 LLM
            m = re.search(r"\{.*\}", raw, flags=re.DOTALL)  # 提取 JSON 主体
            if not m:  # 未产出 JSON 时走兜底
                return None  # 返回 None 触发确定性兜底
            data = json.loads(m.group(0))  # 解析 JSON
            q_text = str(data.get("query") or "").strip()  # 提取问句
            raw_anchors = [str(a).strip() for a in (data.get("must_contain") or []) if str(a).strip()]  # 提取原始锚点
            # 零幻觉门禁：严格过滤掉未真实出现在原块中的锚点词！
            verified_anchors = [a for a in raw_anchors if len(a) >= 2 and _anchor_in_text(a, full_block_text)][:2]  # 至多保留 2 个精确锚点
            if not q_text or not verified_anchors:  # 问句空或所有锚点均未通过原文校验 -> 退回确定性抽题
                return None  # 拒绝幻觉题
            return SyntheticEvalQuery(  # 返回通过零幻觉门禁的评测题
                query_id=q_id,
                query=q_text,
                target_modality=modality,
                source_doc_id=doc.doc_id,
                source_name=doc.source_name,
                must_contain=verified_anchors,
                reference_excerpt=focus_snippet[:200],
            )
        except Exception:  # 任何解析或网络错误安全退回确定性抽题
            return None  # 触发确定性兜底

    @staticmethod  # 离线零 LLM 确定性跨模态出题兜底（保障单元测试与断网环境可用）
    def _synthesize_single_query_deterministic(
        q_id: str,
        modality: str,
        doc: ChunkDocument,
        focus_snippet: str,
        full_block_text: str,
    ) -> SyntheticEvalQuery | None:
        """基于模态正则特征确定性抽取真实函数名/单元格数值/公式符号/正文术语构造跨模态测试题。"""
        anchors: list[str] = []  # 待抽取的精确原文锚点
        q_text = ""  # 问句文案

        if modality == "code":  # 代码块：抽取具体函数或类名出题
            defs = _CODE_DEF_RE.findall(focus_snippet) or _CODE_DEF_RE.findall(full_block_text)  # 提取代码定义符号
            if defs:  # 命中函数/类名
                sym = defs[-1]  # 取后段典型函数名
                anchors = [sym]  # 符号作为必含锚点
                q_text = f"在 {doc.source_name} 的代码实现中，{sym} 的具体逻辑和参数处理是什么？"  # 生成工程问句
        elif modality == "table":  # 表格块：抽取具体单元格值出题
            rows = [ln.strip() for ln in focus_snippet.splitlines() if ln.strip().startswith("|") and not re.match(r"^\|\s*:?-{2,}", ln.strip())]  # 提取数据行
            if len(rows) >= 2:  # 含表头与至少 1 行数据
                cells = [c.strip() for c in rows[-1].strip("|").split("|") if len(c.strip()) >= 2]  # 取末行有效单元格
                if cells:  # 抽取关键单元格锚点
                    anchors = cells[:2]  # 取前两列作为联合锚点
                    q_text = f"在 {doc.source_name} 的配置或指标表中，{cells[0]} 对应的具体数值或规则是什么？"  # 生成表格问句
        elif modality == "formula":  # 公式块：抽取关键数学命令或变量名出题
            vars_found = re.findall(r"\\[a-zA-Z]{3,14}|[A-Za-z]_\{?[A-Za-z0-9]+\}?", focus_snippet)  # 提取数学符号
            if vars_found:  # 命中 LaTeX 符号
                sym = vars_found[0]  # 取代表符号
                anchors = [sym]  # 锚定核心符号
                q_text = f"在 {doc.source_name} 的数学推导公式中，包含 {sym} 的公式表达式和变量含义是什么？"  # 生成公式问句
        elif modality == "visual":  # 视觉块：抽取 VLM 摘要或图注中的核心术语出题
            cn_terms = _CN_TERM_RE.findall(focus_snippet)  # 提取中文术语
            en_terms = _EN_TERM_RE.findall(focus_snippet)  # 提取英文指标词
            cand = [t for t in (cn_terms + en_terms) if t not in {"视觉理解摘要", "图表理解摘要"}][:2]  # 过滤固定模板词
            if cand:  # 命中实质视觉描述词
                anchors = cand[:1]  # 取核心词
                q_text = f"文档 {doc.source_name} 中的图表展示了关于 {cand[0]} 的什么核心趋势或结构？"  # 生成图表问句

        if not anchors:  # 正文或上述模态未命中特定语法时走通用高信息量实词抽取
            cn_terms = _CN_TERM_RE.findall(focus_snippet)  # 中文术语
            en_terms = _EN_TERM_RE.findall(focus_snippet)  # 英文标识符
            picks = [t for t in (en_terms + cn_terms) if len(t) >= 3][:2]  # 取至多 2 个真实锚点
            if not picks:  # 无法提取锚点时跳过
                return None  # 跳过无实质文本块
            anchors = picks[:1]  # 取首锚点
            q_text = f"在 {doc.source_name} 中，关于 {anchors[0]} 的关键说明或配置要求是什么？"  # 生成通用问句

        return SyntheticEvalQuery(  # 返回确定性跨模态评测题
            query_id=q_id,
            query=q_text,
            target_modality=modality,
            source_doc_id=doc.doc_id,
            source_name=doc.source_name,
            must_contain=anchors,
            reference_excerpt=focus_snippet[:200],
        )

    def _run_recipe_on_doc(self, doc: ChunkDocument, recipe: ChunkingRecipe) -> tuple[list[Chunk], list[Chunk], dict[str, int], int]:  # 在单篇文档上执行指定配方
        """按指定 ChunkingRecipe 切分单篇文档，返回 (向量切片列表, 父块列表, 路由决策账本, LLM 调用次数)。"""
        if recipe.base_strategy == "hybrid_modal":  # 旗舰多模态块级异构路由路径
            chunker = HybridModalChunker(  # 一键按配方装配块级路由器与正交增强层
                recipe=recipe,  # 透传完整配方
                embed_fn=self.embed_fn,  # 透传向量回调（供 semantic 文本内核）
                llm_fn=self.llm_fn,  # 透传 LLM 回调（供 doc_summary 增强）
                llm_chat_fn=self.llm_chat_fn,  # 透传前缀缓存回调（供 contextual 增强）
                token_counter=self.token_counter,  # 共享计数器
            )
            if recipe.enhancement_mode == "parent_child":  # Small-to-Big 双层返回
                res = chunker.chunk_with_parents(doc)  # 同步生成父块与子块
                return res.children, res.parents, dict(chunker.last_stats.get("routing_decisions", {})), int(chunker.last_stats.get("llm_calls", 0))
            if recipe.enhancement_mode == "doc_summary":  # 文档摘要双层返回
                res = chunker.chunk_with_summary(doc)  # 生成宏观摘要与底层全模态片
                return [res.doc_summary] + res.section_chunks, [res.doc_summary], dict(chunker.last_stats.get("routing_decisions", {})), int(chunker.last_stats.get("llm_calls", 0))
            chunks = chunker.chunk(doc)  # 标准单层或语境增强返回
            return chunks, [], dict(chunker.last_stats.get("routing_decisions", {})), int(chunker.last_stats.get("llm_calls", 0))

        # 兼容非 hybrid_modal 的传统策略配方（如 baseline_ir_atomic -> ir_rechunk、recursive_char、parent_child 等）
        import inspect  # 检测构造形参

        from omniloom.chunking.ingestion import _adapt_strategy_kwargs  # 复用形参智能映射
        from omniloom.chunking.registry import DEFAULT_REGISTRY  # 按策略名查找类
        from omniloom.chunking.strategies.hierarchical import (  # 双层策略判断
            DocSummaryChunker,
            MultiRepresentationChunker,
            ParentChildChunker,
        )

        cls = DEFAULT_REGISTRY.get(recipe.base_strategy)  # 查找策略类
        params = inspect.signature(cls.__init__).parameters  # 检查构造参数
        raw_kw: dict[str, Any] = {"max_tokens": recipe.max_tokens, "overlap_tokens": recipe.overlap_tokens, **recipe.extra_kwargs}  # 组装超参
        kw = _adapt_strategy_kwargs(cls, raw_kw)  # 映射真实形参名
        if "token_counter" in params:  # 共享计数器
            kw["token_counter"] = self.token_counter
        if "embed_fn" in params and self.embed_fn is not None:  # 注入向量回调
            kw["embed_fn"] = self.embed_fn
        if "llm_fn" in params and self.llm_fn is not None:  # 注入 LLM 回调
            kw["llm_fn"] = self.llm_fn
        if "llm_chat_fn" in params and self.llm_chat_fn is not None:  # 注入前缀缓存回调
            kw["llm_chat_fn"] = self.llm_chat_fn
        chunker_obj = cls(**kw)  # 实例化策略对象

        if isinstance(chunker_obj, ParentChildChunker):  # 父子策略
            pc = chunker_obj.chunk_with_parents(doc)
            return pc.children, pc.parents, {}, 0
        if isinstance(chunker_obj, MultiRepresentationChunker):  # 多表征策略
            mr = chunker_obj.chunk_with_parents(doc)
            return mr.index_chunks, mr.parents, {}, int(getattr(chunker_obj, "last_stats", {}).get("llm_calls", 0))
        if isinstance(chunker_obj, DocSummaryChunker):  # 文档摘要策略
            ds = chunker_obj.chunk_with_summary(doc)
            return [ds.doc_summary] + ds.section_chunks, [ds.doc_summary], {}, int(getattr(chunker_obj, "last_stats", {}).get("llm_calls", 0))

        chunks = chunker_obj.chunk(doc)  # 其余单层策略统一切分
        llm_cnt = int(getattr(chunker_obj, "last_stats", {}).get("llm_calls", 0))  # 读取可选 LLM 计数
        return chunks, [], {}, llm_cnt  # 返回单层切片

    def benchmark(  # Layer 3 主入口：执行画像 -> 自动备选配方 -> 跨模态评测题 -> 双层基准对比 -> 选出最优配方
        self,  # 当前基准选型器实例
        docs_or_paths: list[ChunkDocument | str | Path] | Path | str,  # 样本知识资产（单文件、目录或文档列表）
        candidate_recipes: list[ChunkingRecipe | str] | None = None,  # 候选配方列表（为空时由 Layer 2 画像器自动生成）
        queries: list[SyntheticEvalQuery] | None = None,  # 可选人工标注 Golden QA（为空时自动分层合成跨模态题）
        max_queries_per_modality: int = 2,  # 自动合成时每类模态最多生成的题目数
        synthesize_with_llm: bool = True,  # 自动合成题集时是否启用 LLM（无 llm_fn 时自动回退确定性合成）
        use_llm_profiler: bool = False,  # 画像阶段是否启用单次文档级 LLM 体裁复核
        exclude_aux_roles: tuple[str, ...] = ("reference", "toc"),  # 检索评测时默认屏蔽隔离态参考文献与目录噪音
    ) -> BenchmarkReport:  # 返回含完整双层雷达表与胜出最优配方的 BenchmarkReport
        """运行完整离线双层基准选型（结构门禁快筛 + 跨模态检索帕累托对比），输出可直接落盘复用的最优配方。"""
        docs = self._load_documents(docs_or_paths)  # 加载并标准化样本资产集
        if not docs:  # 拦截空样本集
            raise ValueError("benchmark 样本资产列表为空，无法执行离线选型评测")  # 明确报错

        # 1. 运行 Layer 2 文档集画像，自动产出样本集结构画像与默认候选配方列表
        profiles, _, auto_candidates = self.profiler.profile_corpus(  # 批量分析样本多模态特征
            docs_or_paths=docs,  # 传入样本集
            use_llm=use_llm_profiler,  # 可选文档级 LLM 复核
            llm_fn=self.llm_fn,  # 传入 LLM 回调
        )

        # 解析最终参评候选配方列表（支持传内置配方名称字符串或自定义 ChunkingRecipe 对象）
        recipes: list[ChunkingRecipe] = []  # 标准化候选配方列表
        if candidate_recipes:  # 调用方显式指定候选配方
            for r in candidate_recipes:  # 统一转为 ChunkingRecipe 实例
                recipes.append(get_builtin_recipe(r) if isinstance(r, str) else r.model_copy(deep=True))  # 解析配方
        else:  # 默认使用 Layer 2 画像器自动派生的精选对照配方组
            recipes = auto_candidates  # 采用自动推荐候选组

        # 2. 准备第二轮跨模态评测题集（优先人工 Golden QA，否则按模态分层合成 + 零幻觉反验）
        if queries is not None:  # 使用人工标注评测集
            eval_queries = list(queries)  # 复制题集
            query_source = "provided"  # 标记为人工提供
        else:  # 自动按五模态分层合成跨模态评测题
            eval_queries, query_source = self.synthesize_eval_queries(  # 生成带原文锚点校验的跨模态评测题
                docs=docs,  # 样本集
                max_queries_per_modality=max_queries_per_modality,  # 每模态题数上限
                use_llm=synthesize_with_llm,  # 是否启用 LLM 合成
            )

        # 3. 若注入了 embed_fn，构造去重缓存编码器并预编码评测问句向量（所有配方共享同一批查询向量！）
        cached_embedder = _CachedEmbedder(self.embed_fn) if self.embed_fn is not None else None  # 初始化去重缓存编码器
        query_vecs: np.ndarray | None = None  # 查询向量矩阵占位
        if cached_embedder is not None and eval_queries:  # 仅在有向量回调与评测题时运行第二轮检索对比
            query_vecs = cached_embedder.encode([q.query for q in eval_queries])  # 一次编码全部评测问句

        # 4. 逐一评测每个候选配方（第一轮结构门禁 + 第二轮跨模态端到端检索）
        eval_results: list[RecipeEvalResult] = []  # 收集全部候选配方成绩单
        for recipe in recipes:  # 顺序运行各候选配方
            t_start = time.perf_counter()  # 记录切分开始时间
            all_vec_chunks: list[Chunk] = []  # 聚合全部样本的向量切片
            all_parents: list[Chunk] = []  # 聚合全部样本的父块
            agg_decisions: Counter[str] = Counter()  # 聚合全部样本的块级路由决策计数
            total_llm_calls = 0  # 累计 LLM 调用次数

            for doc in docs:  # 对样本集每篇文档应用当前配方切分
                v_chunks, p_chunks, decisions, llm_c = self._run_recipe_on_doc(doc, recipe)  # 执行配方切分
                all_vec_chunks.extend(v_chunks)  # 收集向量切片
                all_parents.extend(p_chunks)  # 收集父块
                agg_decisions.update(decisions)  # 累计路由决策账本
                total_llm_calls += llm_c  # 累计 LLM 调用数
            chunk_sec = round(time.perf_counter() - t_start, 3)  # 统计纯切分耗时

            # 第一轮：8 项结构质量门禁 + 0~100 综合结构健康分（含 Python AST 合法率与 Embedding 越界检测）
            val_report = validate_chunks(  # 执行 8 项自动化结构门禁
                chunks=all_vec_chunks,  # 受检切片集
                parent_chunks=all_parents if all_parents else None,  # 同步核验父块引用零断链
                strict_table_header=True,  # 严格校验表头完整性
                strict_orphan_heading=(recipe.base_strategy in {"hybrid_modal", "ir_rechunk"}),  # 结构化策略严查孤儿标题
                strict_visual_binding=(recipe.base_strategy in {"hybrid_modal", "ir_rechunk"}),  # 严查图文视觉绑定
            )
            struct_metrics = compute_structural_score(  # 计算 0~100 综合结构分及越界/AST 指标
                chunks=all_vec_chunks,  # 切片列表
                report=val_report,  # 门禁报告
                max_embed_tokens=self.max_embed_tokens,  # Embedding 安全窗口阈值
            )
            structural_score = float(struct_metrics["structural_score"])  # 提取结构总分

            # 第二轮：端到端跨模态检索基线评测（Recall@1 / Recall@3 / MRR@5 + 分模态 Recall@3）
            r1 = 0.0  # 初始化 Recall@1
            r3 = 0.0  # 初始化 Recall@3
            mrr5 = 0.0  # 初始化 MRR@5
            mod_r3: dict[str, float] = {}  # 初始化分模态 Recall@3
            if cached_embedder is not None and query_vecs is not None and eval_queries and all_vec_chunks:  # 运行真实稠密检索评测
                # 屏蔽隔离态参考文献/目录切片，真实还原生产检索过滤效果
                searchable_chunks = [c for c in all_vec_chunks if c.metadata.chunk_role not in exclude_aux_roles] or all_vec_chunks  # 过滤辅助噪音块
                doc_vecs = cached_embedder.encode([c.index_text for c in searchable_chunks])  # 批量编码切片（走去重缓存！）
                sim_mat = np.einsum("ik,jk->ij", query_vecs.astype(np.float64), doc_vecs.astype(np.float64))  # 爱因斯坦求和算余弦相似度，规避 macOS arm64 BLAS 误告警
                parent_map = {p.chunk_id: p for p in all_parents}  # 构建 O(1) 父块回查字典

                hit1_cnt = 0  # Top-1 命中数
                hit3_cnt = 0  # Top-3 命中数
                rr5_sum = 0.0  # Top-5 倒数排名累计和
                mod_hits: Counter[str] = Counter()  # 各模态 Top-3 命中数
                mod_totals: Counter[str] = Counter()  # 各模态总题数

                for qi, q_item in enumerate(eval_queries):  # 逐题评估 Top-5 排序命中表现
                    mod_totals[q_item.target_modality] += 1  # 累计模态总题数
                    scores = sim_mat[qi]  # 当前查询对全部切片的相似度向量
                    top_k_idx = np.argsort(-scores)[:5]  # 降序取前 5 名下标
                    first_rank: int | None = None  # 首个命中名次
                    for rank_pos, c_idx in enumerate(top_k_idx, start=1):  # 扫描 Top-5 定位首个真值命中
                        if _is_chunk_hit_query(searchable_chunks[int(c_idx)], q_item, parent_map=parent_map):  # 严格校验来源与全部锚点
                            first_rank = rank_pos  # 记录首命中名次
                            break  # 找到首命中即止
                    if first_rank is not None:  # 命中 Top-5
                        if first_rank == 1:  # Top-1 命中
                            hit1_cnt += 1  # 累加 R@1
                        if first_rank <= 3:  # Top-3 命中
                            hit3_cnt += 1  # 累加 R@3
                            mod_hits[q_item.target_modality] += 1  # 累加对应模态 R@3
                        rr5_sum += 1.0 / first_rank  # 累加倒数排名分

                q_total = len(eval_queries)  # 总评测题数
                r1 = round(hit1_cnt / q_total, 4)  # 计算 Recall@1
                r3 = round(hit3_cnt / q_total, 4)  # 计算 Recall@3
                mrr5 = round(rr5_sum / q_total, 4)  # 计算 MRR@5
                mod_r3 = {m: round(mod_hits[m] / tot, 4) for m, tot in sorted(mod_totals.items()) if tot > 0}  # 计算分模态 Recall@3
                # 综合帕累托得分：50% MRR@5 + 20% Recall@3 + 30% 结构健康分 - 轻量 LLM 成本惩罚
                cost_penalty = min(8.0, total_llm_calls * 0.4)  # 每多一次 LLM 轻扣 0.4 分体现性价比
                composite = round(max(0.0, 0.50 * (mrr5 * 100.0) + 0.20 * (r3 * 100.0) + 0.30 * structural_score - cost_penalty), 2)  # 合成帕累托总分
            else:  # 纯结构快筛模式（未传入 embed_fn 时仅以结构健康分排序）
                composite = structural_score  # 直接取结构健康分

            total_sec = round(time.perf_counter() - t_start, 3)  # 统计本配方全流程评测耗时
            eval_results.append(  # 收录本配方完整成绩单
                RecipeEvalResult(
                    recipe_name=recipe.recipe_name,
                    recipe=recipe,
                    total_chunks=len(all_vec_chunks),
                    structural_score=structural_score,
                    gate_passed=val_report.passed,
                    validation=val_report,
                    oversized_chunk_ratio=float(struct_metrics["oversized_chunk_ratio"]),
                    tiny_chunk_ratio=float(struct_metrics["tiny_chunk_ratio"]),
                    ast_valid_code_ratio=float(struct_metrics["ast_valid_code_ratio"]),
                    formula_bound_count=int(struct_metrics["formula_bound_count"]),
                    recall_at_1=r1,
                    recall_at_3=r3,
                    mrr_at_5=mrr5,
                    modality_recall_at_3=mod_r3,
                    composite_score=composite,
                    chunk_latency_sec=chunk_sec,
                    eval_latency_sec=total_sec,
                    llm_calls=total_llm_calls,
                    routing_decisions=dict(agg_decisions),
                )
            )

        # 按综合帕累托得分降序排列（同分时优先结构健康分更高、耗时更短的零 LLM 配方）
        eval_results.sort(key=lambda r: (r.composite_score, r.structural_score, -r.llm_calls, -r.chunk_latency_sec), reverse=True)  # 帕累托排序
        winner = eval_results[0]  # 综合第一名为胜出最优配方
        runner_up = eval_results[1] if len(eval_results) > 1 else None  # 第二名用于生成对比依据

        if query_vecs is not None:  # 双层评测模式下的量化胜出理由
            winner_reason = (
                f"配方 '{winner.recipe_name}' 以综合帕累托总分 {winner.composite_score:.2f} 胜出"
                f"（结构门禁分={winner.structural_score:.1f}, R@1={winner.recall_at_1:.1%}, "
                f"R@3={winner.recall_at_3:.1%}, MRR@5={winner.mrr_at_5:.4f}, AST合法率={winner.ast_valid_code_ratio:.1%}, "
                f"超512越界率={winner.oversized_chunk_ratio:.1%}, LLM调用={winner.llm_calls} 次）"
            )
        else:  # 纯结构快筛模式下的胜出理由
            winner_reason = (
                f"配方 '{winner.recipe_name}' 在第一轮结构门禁快筛中以 {winner.structural_score:.2f} 分胜出"
                f"（AST合法率={winner.ast_valid_code_ratio:.1%}, 超512越界率={winner.oversized_chunk_ratio:.1%}）"
            )
        if runner_up is not None:  # 附加与次优配方的领先差距说明
            delta = round(winner.composite_score - runner_up.composite_score, 2)  # 计算领先分差
            winner_reason += f"，领先第二名 '{runner_up.recipe_name}' (+{delta:.2f} 分)。"  # 补充对比分差

        dataset_summary = {  # 汇总样本知识资产与去重编码统计
            "doc_count": len(docs),  # 样本源文档数
            "source_names": [d.source_name for d in docs],  # 样本文件名清单
            "total_tokens": sum(p.total_tokens for p in profiles),  # 样本总 Token
            "candidate_recipe_count": len(eval_results),  # 参评候选配方数
            "eval_query_count": len(eval_queries),  # 评测题总数
            "retrieval_evaluated": query_vecs is not None,  # 是否完成了第二轮检索对比
            "embed_cache_requests": cached_embedder.total_requests if cached_embedder else 0,  # 累计编码请求数
            "embed_cache_hits": cached_embedder.cache_hits if cached_embedder else 0,  # 缓存命中节省编码次数
        }

        return BenchmarkReport(  # 返回完整双层离线选型报告
            dataset_summary=dataset_summary,
            profiles=profiles,
            queries=eval_queries,
            query_source=query_source,
            results=eval_results,
            winner_recipe=winner.recipe,
            winner_reason=winner_reason,
        )
