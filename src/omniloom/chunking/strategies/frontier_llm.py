# ==============================================================================
# omniloom/chunking/strategies/frontier_llm.py
# 第五代前沿 LLM 增强与长上下文后切分家族：
#   1) ContextualRetrievalChunker（Anthropic 上下文检索 + Prefix Caching 账本）
#   2) PropositionChunker（Dense X Retrieval arXiv:2312.06648 原子命题拆解）
#   3) AgenticMetaChunker（Meta-Chunking arXiv:2410.12788 + Slumber 逻辑断点决策）
#   4) LateChunkingApproximator（Jina AI Late Chunking arXiv:2409.04701 原理实现）
# ==============================================================================

from __future__ import annotations  # 启用延迟类型注解求值，支持新式联合类型语法

import json  # 解析 LLM 输出的命题数组与逻辑断点 JSON
import re  # 清理代码围栏与定位字符偏移
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any  # 回调函数与协议类型标注

import numpy as np  # 向量归一化与池化计算

from omniloom.chunking.base import (  # 导入基类、断句、清洗与模型回调解析工具
    BaseChunker,  # 切片器统一抽象基类
    TokenCounter,  # 统一 Token 计数器
    parse_governed_markdown,  # 同构治理 Markdown 解析器
    resolve_embed_fn,  # 按优先级解析 Embedding 回调
    resolve_llm_chat_fn,  # 按优先级解析前缀缓存对话回调
    resolve_llm_fn,  # 按优先级解析纯文本 LLM 回调
    split_sentences,  # 中英混合精准断句器
    strip_rag_comments,  # 剥离 <!-- rag:* --> 治理锚点注释的工具函数
)
from omniloom.chunking.registry import register_chunker  # 导入策略注册装饰器
from omniloom.chunking.schema import Chunk, ChunkDocument  # 导入标准契约
from omniloom.chunking.strategies.ir_rechunker import IRRechunker  # 当文档带 content_list 时直通 IR 保留坐标与图文绑定
from omniloom.chunking.strategies.semantic import EmbedFn, _l2_normalize_rows  # 复用安全 L2 归一化
from omniloom.chunking.strategies.structure_aware import MarkdownHierarchyChunker  # 基础结构切片器

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

# 普通文本 LLM 回调：(system_prompt, user_prompt) -> str
LLMTextFn = Callable[[str, str], str]  # 标准纯文本生成回调类型别名
# 带计费与缓存统计的 LLM 回调：(system_prompt, user_prompt) -> dict(content, prompt_tokens, cache_hit_tokens, ...)
LLMCachedChatFn = Callable[[str, str], dict[str, Any] | str]  # 兼容返回前缀缓存命中明细字典的对话回调别名
# 原生 Transformer Token 级隐藏态回调（用于本地 GPU 部署 jina-embeddings-v3 等长上下文编码器）
# 输入全文，返回 (token_char_spans: list[tuple[int, int]], hidden_states: np.ndarray[seq_len, dim])
TokenHiddenStatesFn = Callable[[str], tuple[list[tuple[int, int]], np.ndarray]]  # 原生 Late Chunking 隐藏态回调签名


def _parse_llm_json(raw_text: str, expected_type: type | None = None) -> Any:  # 从模型响应中稳健提取 JSON 对象或数组（修复外层字典被内部数组抢先截断的 Bug）
    """稳健提取 LLM 返回的 JSON 数组或对象：优先整体反序列化，再按 expected_type 或外层首个定界符安全截取。"""
    cleaned = re.sub(r"```(?:json)?\s*", "", raw_text or "", flags=re.IGNORECASE).replace("```", "").strip()  # 剥离 Markdown 代码围栏及首尾空白
    if not cleaned:  # 空响应直接返回 None
        return None  # 交由调用方触发安全降级

    # 1. 优先尝试整体解析（绝大多数合规 LLM 响应一步到位，彻底避免外层 dict 被内部 list 抢先截断）
    try:  # 捕获前后夹带说明文字导致的解析异常
        whole = json.loads(cleaned)  # 尝试直接反序列化整段清理后的文本
        if expected_type is None or isinstance(whole, expected_type):  # 类型匹配直接返回
            return whole  # 一步命中完整外层 JSON
    except Exception:  # 响应前后包含闲聊说明时转入定界符精准定位
        pass  # 继续走外层括号提取分支

    # 2. 按预期类型决定定界符匹配优先级；未指定预期类型时按文本中更靠前出现的外层括号排序
    if expected_type is dict:  # 明确期望 JSON 对象（如 AgenticMetaChunker）时优先匹配最外层 {...}
        pairs: tuple[tuple[str, str], ...] = (("{", "}"), ("[", "]"))  # 优先对象，杜绝内部列表抢先匹配
    elif expected_type is list:  # 明确期望 JSON 数组（如 PropositionChunker）时优先匹配 [...]
        pairs = (("[", "]"), ("{", "}"))  # 优先数组
    else:  # 未指定预期类型时比较 '{' 与 '[' 谁先作为最外层容器出现
        first_brace = cleaned.find("{")  # 查找首个左大括号位置
        first_bracket = cleaned.find("[")  # 查找首个左方括号位置
        if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):  # 外层是对象
            pairs = (("{", "}"), ("[", "]"))  # 先尝试对象再尝试数组
        else:  # 外层是数组
            pairs = (("[", "]"), ("{", "}"))  # 先尝试数组再尝试对象

    for open_ch, close_ch in pairs:  # 按确定好的外层优先级依次定位截取
        l_pos = cleaned.find(open_ch)  # 查找首个开括号下标
        r_pos = cleaned.rfind(close_ch)  # 查找末尾闭括号下标
        if l_pos != -1 and r_pos != -1 and r_pos > l_pos:  # 确认存在合法起止范围
            try:  # 捕获可能存在的局部语法错误
                parsed = json.loads(cleaned[l_pos : r_pos + 1])  # 反序列化核心 JSON 子串
                if expected_type is None or isinstance(parsed, expected_type):  # 核验目标容器类型
                    return parsed  # 返回期望类型的 JSON 结构
            except Exception:  # 当前括号对解析失败时尝试下一种容器类型
                continue  # 继续检查下一对起止定界符
    return None  # 均无法解析时返回 None 交由调用方触发降级逻辑


@register_chunker("contextual_retrieval")  # 将 Anthropic 上下文检索策略热注册至注册中心
class ContextualRetrievalChunker(BaseChunker):  # 基于 Prefix Caching 的上下文增强切片器
    """Anthropic Contextual Retrieval 切片器：固定全文作为 System 前缀触发 Prompt Caching，为每块生成语境导语。"""

    strategy_name = "contextual_retrieval"  # 策略注册唯一名
    strategy_family = "frontier_llm"  # 归属第五代前沿 LLM 增强家族
    description = "Anthropic 上下文检索：利用静态全文 System 前缀触发前缀缓存，为孤立切片补充实体与章节语境"  # 策略简介

    def __init__(  # 初始化上下文检索切片器参数
        self,
        llm_chat_fn: LLMCachedChatFn | None = None,  # 外部注入的支持缓存计量的对话回调
        base_max_tokens: int = 200,  # 底层基础结构切片 Token 上限
        max_doc_chars_in_prompt: int = 12000,  # 装入静态 System 前缀的最大全文字符截断阈值
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端（兼容 DeepSeek Prefix Caching）
        env_file: str | Path | None = None,  # 缺省懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类与 Token 计数器
        self.model_client = model_client  # 保存可选模型客户端
        self._env_file = env_file  # 延迟加载配置路径
        self.llm_chat_fn = resolve_llm_chat_fn(llm_chat_fn, model_client)  # 支持返回 usage/cache_hit_tokens 的对话回调
        self.base_max_tokens = base_max_tokens  # 底层基础结构切片的 Token 预算
        self.max_doc_chars_in_prompt = max_doc_chars_in_prompt  # 放入静态 System 前缀的最大字符数
        # 记录最近一次文档切片的完整前缀缓存命中账本，便于实验分析成本降幅
        self.last_cache_ledger: dict[str, Any] = {}  # 初始化空账本字典

    def _get_llm_chat_fn(self) -> LLMCachedChatFn:  # 运行时获取或按需懒加载前缀缓存对话回调
        if self.llm_chat_fn is None:
            self.llm_chat_fn = resolve_llm_chat_fn(None, self.model_client, required=True, env_file=self._env_file)
        assert self.llm_chat_fn is not None
        return self.llm_chat_fn

    def _invoke_cached_llm(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:  # 统一封装 LLM 调用与缓存统计结构
        """调用外部聊天接口并标准化返回结构（兼容纯字符串回调、字典回调与 ChatResponse）。"""
        chat_fn = self._get_llm_chat_fn()  # 获取有效前缀缓存对话回调
        resp = chat_fn(system_prompt, user_prompt)  # 执行带前缀缓存能力的模型推理调用
        if isinstance(resp, dict):  # 若调用方返回包含详细计费指标的字典
            return {  # 标准化提取文本内容与各项 Token/缓存/延迟统计
                "content": str(resp.get("content", "")).strip(),  # 生成的语境导语文本
                "prompt_tokens": int(resp.get("prompt_tokens", 0)),  # 本次输入总 Prompt Token 数
                "completion_tokens": int(resp.get("completion_tokens", 0)),  # 本次输出导语 Token 数
                "cache_hit_tokens": int(resp.get("cache_hit_tokens", 0)),  # 服务端命中 Prefix Cache 的 Token 数
                "cache_miss_tokens": int(resp.get("cache_miss_tokens", 0)),  # 未命中缓存需新计算的 Token 数
                "latency_ms": float(resp.get("latency_ms", 0.0)),  # 单次请求端到端耗时（毫秒）
            }
        if hasattr(resp, "content") and hasattr(resp, "cache_hit_tokens"):  # 兼容直接返回 ChatResponse 对象
            return {
                "content": str(getattr(resp, "content", "")).strip(),
                "prompt_tokens": int(getattr(resp, "prompt_tokens", 0)),
                "completion_tokens": int(getattr(resp, "completion_tokens", 0)),
                "cache_hit_tokens": int(getattr(resp, "cache_hit_tokens", 0)),
                "cache_miss_tokens": int(getattr(resp, "cache_miss_tokens", 0)),
                "latency_ms": float(getattr(resp, "latency_ms", 0.0)),
            }
        return {  # 兼容仅返回纯字符串的简易回调（计量字段安全归零）
            "content": str(resp).strip(),  # 清理生成文本首尾空白
            "prompt_tokens": 0,  # 无计量返回时占位 0
            "completion_tokens": 0,  # 无计量返回时占位 0
            "cache_hit_tokens": 0,  # 无计量返回时占位 0
            "cache_miss_tokens": 0,  # 无计量返回时占位 0
            "latency_ms": 0.0,  # 无计量返回时占位 0.0
        }

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 执行 Contextual Retrieval 切片与缓存账本统计
        self._get_llm_chat_fn()  # 确保前缀缓存对话回调已就绪

        # 1. 先以不带面包屑的干净结构切分产出基础片段（携带 content_list 时直通 IRRechunker 保留完整 PDF bbox）
        if doc.content_list:  # 携带 OmniLoom Governance / MinerU 结构化 IR 时自动走无损直通切分
            base_splitter: BaseChunker = IRRechunker(  # 使用旗舰 IR 切片器生成带完整双向 SourceMap 的底层块
                max_tokens=self.base_max_tokens,  # 设定底层切片 Token 预算
                inject_hierarchy=False,  # 关闭静态前缀，改由 LLM 生成语义级语境导语
                token_counter=self.token_counter,  # 复用实例 Token 计数器
            )
        else:  # 纯 Markdown 输入走经典结构感知切分器
            base_splitter = MarkdownHierarchyChunker(  # 使用结构感知切分器生成底层基础片段
                max_tokens=self.base_max_tokens,  # 设定底层切片 Token 预算
                inject_breadcrumb=False,  # 关闭静态面包屑，改由 LLM 生成语义级语境导语
                token_counter=self.token_counter,  # 复用实例 Token 计数器
            )
        base_chunks = base_splitter.chunk(doc)  # 切分得到所有基础切片
        if not base_chunks:  # 无基础切片时直接返回空列表
            return []  # 跳过后续 LLM 调用

        # 2. 构造【全篇字节级恒定不变】的 System Prompt，确保服务端 Prefix Caching 命中率最大化
        _, raw_body, _ = parse_governed_markdown(doc.content)  # 剥离 Frontmatter 获取原始正文
        clean_full_doc = strip_rag_comments(raw_body)[: self.max_doc_chars_in_prompt]  # 清除治理注释并按上限截断全文
        static_system_prompt = (  # 拼接所有切片共享的字节级恒定静态系统前缀
            "你是企业知识库上下文补全专家。下面是一份完整的企业文档原文：\n"  # 角色定义与上下文引入
            f"<document source=\"{doc.source_name}\">\n"  # 使用 XML 标签包裹文档元信息与边界
            f"{clean_full_doc}\n"  # 嵌入整篇文档原文，作为 KV Cache 复用主体
            "</document>\n"  # 文档闭合标签
            "任务要求：针对用户随后提供的某个局部文档切片，用 1~2 句精炼的中文（不超过 80 字）"  # 约束语境导语简洁长度
            "说明该切片所属的文档主题、章节位置、涉及的核心实体/型号/年份及与全文的关系，消解切片中的所有代词指代。"  # 明确要求补充实体与消解代词
            "仅输出上下文导语本身，不要重复切片原文，不要输出任何客套话。"  # 避免冗余复读拉高输出成本
        )

        enriched_chunks: list[Chunk] = []  # 收集注入上下文导语后的增强切片
        per_chunk_stats: list[dict[str, Any]] = []  # 记录逐片前缀缓存命中明细
        total_prompt = 0  # 累计整篇文档总输入 Token 数
        total_hit = 0  # 累计整篇文档前缀缓存命中 Token 数
        total_miss = 0  # 累计整篇文档未命中缓存 Token 数
        total_completion = 0  # 累计整篇文档输出导语总 Token 数

        # 3. 逐块发起请求：Chunk 0 冷启动写入 KV Prefix Cache，Chunk 1..N 复用缓存
        for idx, bc in enumerate(base_chunks):  # 顺序遍历每一个基础切片生成专属语境导语
            user_prompt = (  # 仅在 User Prompt 中放入变化的局部切片内容
                f"当前切片所在章节路径：{bc.metadata.section_path}\n"  # 辅助定位当前切片在全文的位置
                f"<chunk>\n{bc.display_text}\n</chunk>\n"  # 使用 XML 标签隔离待补全切片原文
                "请生成该切片的 1~2 句精准上下文导语："  # 触发导语生成指令
            )
            res = self._invoke_cached_llm(static_system_prompt, user_prompt)  # 复用恒定 System 前缀发起请求
            ctx_prefix = res["content"].replace("\n", " ").strip()  # 将多行导语压平为单行紧凑前缀

            p_tok = res["prompt_tokens"]  # 读取本次输入 Token 数
            h_tok = res["cache_hit_tokens"]  # 读取本次前缀缓存命中 Token 数
            m_tok = res["cache_miss_tokens"]  # 读取本次未命中缓存 Token 数
            c_tok = res["completion_tokens"]  # 读取本次生成输出 Token 数
            total_prompt += p_tok  # 累加文档级总输入 Token
            total_hit += h_tok  # 累加文档级总缓存命中 Token
            total_miss += m_tok  # 累加文档级总缓存未命中 Token
            total_completion += c_tok  # 累加文档级总输出 Token
            hit_rate = round((h_tok / p_tok) * 100.0, 2) if p_tok > 0 else 0.0  # 计算单片前缀缓存命中率（百分比）

            stat_row = {  # 组装单片计量记录供成本审计与可视化展示
                "chunk_index": idx,  # 切片顺序号
                "prompt_tokens": p_tok,  # 输入 Token 数
                "cache_hit_tokens": h_tok,  # 缓存命中 Token 数
                "cache_miss_tokens": m_tok,  # 缓存未命中 Token 数
                "completion_tokens": c_tok,  # 输出 Token 数
                "cache_hit_rate_pct": hit_rate,  # 单片缓存命中率（%）
                "latency_ms": round(res["latency_ms"], 1),  # 响应耗时（ms）
            }
            per_chunk_stats.append(stat_row)  # 追加至逐片统计列表

            # 将生成的语境导语前置拼接进 index_text，原文保留在 display_text
            index_body = f"[上下文语境] {ctx_prefix}\n{bc.display_text}" if ctx_prefix else bc.display_text  # 构造面向向量/BM25 检索的增强索引文本
            enriched_chunks.append(  # 封装上下文增强后的标准 Chunk
                self.build_chunk(  # 构建标准切片数据契约
                    doc=doc,  # 绑定源文档对象
                    chunk_index=idx,  # 写入切片序号
                    index_text=index_body,  # 索引文本携带 LLM 语境导语
                    display_text=bc.display_text,  # 展示文本保持干净原文不掺杂导语
                    section_path=bc.metadata.section_path,  # 保留原章节路径
                    page_num=bc.metadata.page_num,  # 保留原代表页码
                    page_nums=bc.metadata.page_nums,  # 透传完整页码集合
                    md_source_map=bc.metadata.md_source_map,  # 透传 Markdown 行号包络
                    pdf_source_map=bc.metadata.pdf_source_map,  # 透传多页 PDF bbox 坐标
                    asset_uris=bc.metadata.asset_uris,  # 透传关联视觉资产 URI
                    block_types=bc.metadata.block_types,  # 保留原元素类型标签
                    chunk_role=bc.metadata.chunk_role if bc.metadata.chunk_role in {"reference", "toc"} else "contextual",  # 保留隔离角色或标为 contextual
                    context_prefix=ctx_prefix,  # 独立落盘语境导语字段便于追溯审计
                    extra={  # 附带本片前缀缓存命中计量元数据
                        "cache_hit_tokens": h_tok,  # 本片命中缓存 Token 数
                        "prompt_tokens": p_tok,  # 本片总输入 Token 数
                        "cache_hit_rate_pct": hit_rate,  # 本片缓存命中率
                    },
                )
            )

        # 保存整份文档的前缀缓存收益总账本
        overall_hit_rate = round((total_hit / total_prompt) * 100.0, 2) if total_prompt > 0 else 0.0  # 计算整篇文档综合缓存命中率
        self.last_cache_ledger = {  # 落盘至实例属性供实验脚本读取汇总成本降幅
            "doc_id": doc.doc_id,  # 文档唯一 ID
            "source_name": doc.source_name,  # 源文件名
            "chunk_count": len(enriched_chunks),  # 总切片数量
            "total_prompt_tokens": total_prompt,  # 文档级总输入 Token
            "total_cache_hit_tokens": total_hit,  # 文档级总缓存命中 Token
            "total_cache_miss_tokens": total_miss,  # 文档级总缓存未命中 Token
            "total_completion_tokens": total_completion,  # 文档级总输出 Token
            "overall_cache_hit_rate_pct": overall_hit_rate,  # 文档级综合缓存命中率（%）
            "per_chunk": per_chunk_stats,  # 逐片详细命中轨迹
        }
        return enriched_chunks  # 返回所有上下文增强切片


@register_chunker("proposition")  # 将 Dense X 原子命题切片器注册至注册中心
class PropositionChunker(BaseChunker):  # 基于 Dense X Retrieval 的原子事实命题拆解切片器
    """原子命题切分器（实现 Dense X Retrieval arXiv:2312.06648）：拆解原子事实并显式消解所有代词。"""

    strategy_name = "proposition"  # 策略注册唯一名
    strategy_family = "frontier_llm"  # 归属第五代前沿 LLM 增强家族
    description = "Dense X Retrieval 命题级切分：将高密度复合段拆解为自包含、无代词歧义的原子事实陈述"  # 策略简介

    def __init__(  # 初始化原子命题切分器参数
        self,
        llm_fn: LLMTextFn | None = None,  # 外部注入的 LLM 命题拆解回调
        parent_max_tokens: int = 340,  # 送入模型拆解的父段落最大 Token 预算
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
        env_file: str | Path | None = None,  # 缺省懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及 Token 计数器
        self.model_client = model_client  # 保存可选模型客户端
        self._env_file = env_file  # 延迟加载配置路径
        self.llm_fn = resolve_llm_fn(llm_fn, model_client)  # 外部注入或绑定 model_client.llm_text
        self.parent_max_tokens = parent_max_tokens  # 记录单次喂给 LLM 的父段落长度上限

    def _get_llm_fn(self) -> LLMTextFn:  # 运行时获取或按需懒加载 LLM 回调
        if self.llm_fn is None:
            self.llm_fn = resolve_llm_fn(None, self.model_client, required=True, env_file=self._env_file)
        assert self.llm_fn is not None
        return self.llm_fn

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 将文档逐段拆解为自包含原子命题列表
        llm_fn = self._get_llm_fn()  # 确保 LLM 回调就绪

        if doc.content_list:  # 携带结构化 IR 时直通 IRRechunker 保留完整 PDF 坐标与降噪分流
            parent_splitter: BaseChunker = IRRechunker(  # 优先保留结构化坐标与图文绑定
                max_tokens=self.parent_max_tokens,  # 控制单次送入拆解的段落长度
                inject_hierarchy=True,  # 注入层级与业务标签辅助实体消歧
                token_counter=self.token_counter,  # 复用实例 Token 计数器
            )
        else:  # 纯 Markdown 走经典结构切分
            parent_splitter = MarkdownHierarchyChunker(  # 先按章节结构切分出语义完整的父段落
                max_tokens=self.parent_max_tokens,  # 控制单次送入拆解的段落长度
                inject_breadcrumb=True,  # 注入路径便于保留实体上下文
                token_counter=self.token_counter,  # 复用实例 Token 计数器
            )
        parents = parent_splitter.chunk(doc)  # 切分得到所有待拆解父段落
        chunks: list[Chunk] = []  # 收集全部拆解产出的原子命题 Chunk

        sys_prompt = (  # 构造遵循 Dense X Retrieval 论文规范的命题拆解系统提示词
            "你是 Dense X Retrieval 原子命题拆解器。请将输入文档片段拆解为若干条独立、完整、自包含的中文原子事实命题：\n"  # 角色定义与核心目标
            "1. 每条命题只表达一个核心事实、规则、数值或参数；\n"  # 原子化粒度约束
            "2. 必须彻底消解所有代词（将“它/该公司/该型号/本服务/前者”替换为完整实体名称）；\n"  # 强制指代消解规则
            "3. 绝不遗漏原句中的精确数值、百分比、错误码、时间与条件约束；\n"  # 防止数值与边界条件丢失
            '4. 严格输出 JSON 字符串数组，例如：["命题1", "命题2"]，不要输出其他任何文字。'  # 强制 JSON 数组契约
        )

        for parent in parents:  # 逐个父段落调用 LLM 拆解原子命题
            user_prompt = (  # 组装携带文档与章节元信息的待拆解提示词
                f"文档名：{doc.source_name}\n"  # 提供文件名作为实体补全线索
                f"章节路径：{parent.metadata.section_path}\n"  # 提供所属章节上下文
                f"待拆解正文：\n{parent.display_text}"  # 嵌入待拆解父段落原文
            )
            raw = llm_fn(sys_prompt, user_prompt)  # 调用 LLM 执行原子事实拆解
            parsed = _parse_llm_json(raw, expected_type=list)  # 容错解析模型输出的 JSON 数组
            if isinstance(parsed, list):  # 成功解析出列表结构
                propositions = [str(item).strip() for item in parsed if str(item).strip()]  # 过滤空字符串并收集所有命题
            else:  # 模型输出偏离 JSON 规范时触发安全降级
                # 容错降级：LLM 未返回合法 JSON 时退回按句拆分
                propositions = split_sentences(parent.display_text)  # 退回确定性断句确保零数据丢失

            for prop in propositions:  # 为每条原子命题封装标准 Chunk
                chunks.append(  # 加入最终输出列表
                    self.build_chunk(  # 构建标准命题切片对象
                        doc=doc,  # 绑定源文档对象
                        chunk_index=len(chunks),  # 写入顺序编号
                        index_text=prop,  # 原子命题本身作为高纯度检索文本
                        display_text=prop,  # 展示文本为原子命题本身
                        section_path=parent.metadata.section_path,  # 继承父段落章节路径
                        page_num=parent.metadata.page_num,  # 继承父段落页码
                        page_nums=parent.metadata.page_nums,  # 继承父段落完整页码集合
                        md_source_map=parent.metadata.md_source_map,  # 继承父段落 Markdown 行包络
                        pdf_source_map=parent.metadata.pdf_source_map,  # 继承父段落 PDF bbox 坐标
                        asset_uris=parent.metadata.asset_uris,  # 继承父段落关联视觉资产
                        block_types=["proposition"],  # 标记块类型为原子命题
                        chunk_role="proposition",  # 显式标记角色为命题单元
                        parent_id=parent.chunk_id,  # 关联原始父段落 ID 便于溯源
                        window_context=parent.display_text,  # 生成时可回溯父段落全貌
                        extra={"source_parent_id": parent.chunk_id},  # 在扩展字段中冗余记录源父块 ID
                    )
                )

        return chunks  # 返回整篇文档的原子命题切片集合


@register_chunker("agentic_meta")  # 将 Meta-Chunking 逻辑断点切分器注册至注册中心
class AgenticMetaChunker(BaseChunker):  # 基于 LLM 逻辑边界判定的零改写 Agentic 切片器
    """逻辑边界感知 / Agentic 切片器（融合 Meta-Chunking arXiv:2410.12788 与 Chonkie Slumber 思路）。"""

    strategy_name = "agentic_meta"  # 策略注册唯一名
    strategy_family = "frontier_llm"  # 归属第五代前沿 LLM 增强家族
    description = "LLM 逻辑断点决策切分：对编号句序列判定主题跃迁下标，100% 保留原文字符且杜绝改写幻觉"  # 策略简介

    def __init__(  # 初始化逻辑边界切分器参数
        self,
        llm_fn: LLMTextFn | None = None,  # 外部注入的逻辑边界决策模型回调
        max_tokens: int = 260,  # 单片最大 Token 硬性护栏
        batch_sentences: int = 24,  # 每批送给 LLM 联合判断逻辑断点的最大句数
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
        env_file: str | Path | None = None,  # 缺省懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化基类与 Token 计数器
        self.model_client = model_client  # 保存可选模型客户端
        self._env_file = env_file  # 延迟加载配置路径
        self.llm_fn = resolve_llm_fn(llm_fn, model_client)  # 外部注入或绑定 model_client.llm_text
        self.max_tokens = max_tokens  # 单片硬性 Token 上限护栏
        self.batch_sentences = max(6, batch_sentences)  # 每批送给 LLM 判定边界的句子数

    def _get_llm_fn(self) -> LLMTextFn:  # 运行时获取或按需懒加载 LLM 回调
        if self.llm_fn is None:
            self.llm_fn = resolve_llm_fn(None, self.model_client, required=True, env_file=self._env_file)
        assert self.llm_fn is not None
        return self.llm_fn

    def _decide_boundaries(self, sentences: list[str]) -> tuple[list[int], dict[str, str]]:  # 让 LLM 返回编号句序列的切分下标与理由
        """将编号句列表交给 LLM 判定语义与逻辑边界下标（返回切分点列表及简要理由）。"""
        llm_fn = self._get_llm_fn()  # 获取有效 LLM 回调
        numbered_lines = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))  # 为每句添加 [0]..[N-1] 显式行号锚点
        sys_prompt = (  # 构造严格只返回下标、严禁改写原文的系统提示词
            "你是 Meta-Chunking 逻辑切分决策器。输入是一组按顺序编号的句子 [0]..[N-1]。"  # 角色定义与输入格式说明
            "请识别其中发生【主题切换、章节跃迁或独立规则切换】的句子起点下标，使同一组内语义高度内聚。\n"  # 逻辑断点判定标准
            '严格返回 JSON 对象：{"split_before": [3, 7], "reasons": {"3": "切换到限流配置表"}}。\n'  # 强制 JSON 返回字段约定
            "注意：下标必须是严格大于 0 且小于句子总数的整数；严禁改写句子内容。"  # 约束合法下标范围并禁止改写幻觉
        )
        raw = llm_fn(sys_prompt, f"待划分句子列表：\n{numbered_lines}")  # 调用 LLM 决策主题跃迁下标
        parsed = _parse_llm_json(raw, expected_type=dict)  # 严格按 dict 优先级提取外层逻辑断点对象，杜绝内部列表抢先匹配 Bug
        if not isinstance(parsed, dict):  # 模型未返回合法 JSON 字典时安全降级为不切分
            return [], {}  # 返回空断点列表与空理由字典

        raw_splits = parsed.get("split_before") or []  # 读取原始切分起点下标数组
        valid_splits = sorted(  # 去重、过滤非法越界下标并按升序排列
            {int(x) for x in raw_splits if isinstance(x, (int, float, str)) and str(x).isdigit() and 0 < int(x) < len(sentences)}  # 严格限定为 (0, N) 内的整数下标
        )
        reasons = parsed.get("reasons") if isinstance(parsed.get("reasons"), dict) else {}  # 提取各断点切分理由映射
        return valid_splits, {str(k): str(v) for k, v in reasons.items()}  # 统一转为字符串键值字典返回

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 执行分批逻辑断点决策与零改写切分
        self._get_llm_fn()  # 确保 LLM 回调就绪

        _, body, _ = parse_governed_markdown(doc.content)  # 剥离 Frontmatter 提取正文
        sentences = split_sentences(body)  # 将正文拆分为有序句子列表
        if not sentences:  # 空正文直接返回空切片列表
            return []  # 无需调用 LLM

        chunks: list[Chunk] = []  # 收集全部逻辑内聚切片
        # 分批决策逻辑边界，避免超长文档超出单次判断窗口
        for offset in range(0, len(sentences), self.batch_sentences):  # 按 batch_sentences 步长滑动分批处理
            batch = sentences[offset : offset + self.batch_sentences]  # 切出当前批次句子序列
            if len(batch) <= 2:  # 仅剩 1~2 句时无需消耗 LLM 判定断点
                boundaries, reasons = [], {}  # 整批保留为单一语义段
            else:  # 句数足够时交由 LLM 识别主题跃迁点
                boundaries, reasons = self._decide_boundaries(batch)  # 获取合法升序切分下标与理由

            # 按 LLM 给出的逻辑断点原样切分原文句子（零改写、零幻觉）
            cut_points = [0] + boundaries + [len(batch)]  # 补齐首尾端点构造左闭右开切分区间
            for seg_idx in range(len(cut_points) - 1):  # 依次提取每一段逻辑内聚句组
                seg_sents = batch[cut_points[seg_idx] : cut_points[seg_idx + 1]]  # 切片取出原样句子列表
                if not seg_sents:  # 跳过空区间防御异常
                    continue  # 处理下一段
                # 套用 max_tokens 预算保护，防止单个逻辑块过长
                sub_buf: list[str] = []  # 当前子缓冲句列表
                for s in seg_sents:  # 逐句检查长度上限避免超窗
                    cand = "\n".join(sub_buf + [s])  # 预拼候选文本
                    if sub_buf and self.token_counter.count(cand) > self.max_tokens:  # 加入后超预算且缓冲非空
                        seg_text = "\n".join(sub_buf)  # 定型当前缓冲文本
                        chunks.append(  # 输出受预算护栏截断的逻辑块
                            self.build_chunk(  # 封装标准 Chunk 对象
                                doc=doc,  # 绑定源文档
                                chunk_index=len(chunks),  # 写入顺序编号
                                index_text=seg_text,  # 原样保留句子作为索引文本
                                display_text=seg_text,  # 原样保留句子作为展示文本
                                block_types=["agentic_meta"],  # 标记块类型为 agentic_meta
                                extra={  # 记录 LLM 给出的断点决策理由与句数
                                    "boundary_reason": reasons.get(str(cut_points[seg_idx]), "doc_start_or_guard"),  # 断点理由或长度护栏兜底标识
                                    "sentence_count": len(sub_buf),  # 当前片句数
                                },
                            )
                        )
                        sub_buf = [s]  # 用触发超窗的句子开启新缓冲
                    else:  # 未超预算继续累积
                        sub_buf.append(s)  # 追加当前句进缓冲
                if sub_buf:  # 将本逻辑段末尾剩余句子刷出落盘
                    seg_text = "\n".join(sub_buf)  # 拼接收尾逻辑块文本
                    chunks.append(  # 输出完整逻辑块
                        self.build_chunk(  # 封装标准 Chunk 对象
                            doc=doc,  # 绑定源文档
                            chunk_index=len(chunks),  # 写入顺序编号
                            index_text=seg_text,  # 索引文本保持 100% 原文
                            display_text=seg_text,  # 展示文本保持 100% 原文
                            block_types=["agentic_meta"],  # 标记块类型为 agentic_meta
                            extra={  # 附带逻辑边界决策依据
                                "boundary_reason": reasons.get(str(cut_points[seg_idx]), "doc_start"),  # 写入 LLM 给出的切分原因
                                "sentence_count": len(sub_buf),  # 记录包含句数
                            },
                        )
                    )
        return chunks  # 返回整篇文档零改写的逻辑切分结果


@register_chunker("late_chunking_approx")  # 将 Jina AI Late Chunking 原理实现注册至注册中心
class LateChunkingApproximator(BaseChunker):  # 先长上下文编码、后切片池化的双路径 Late Chunking 切片器
    """Late Chunking（arXiv:2409.04701）切片与上下文向量池化器：支持原生 Token 级后池化与 API 级上下文融合近似。"""

    strategy_name = "late_chunking_approx"  # 策略注册唯一名
    strategy_family = "frontier_embedding"  # 归属第五代前沿向量化范式家族
    description = "Jina AI Late Chunking 原理实现：记录全文精确跨度偏移，支持本地长上下文 Token 后池化与 API 上下文向量融合"  # 策略简介

    def __init__(  # 初始化 Late Chunking 跨度切分与融合权重参数
        self,
        max_tokens: int = 160,  # 每个后切分跨度片段的目标 Token 上限
        context_weight: float = 0.65,  # API 近似模式下局部语境向量所占插值权重
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端（供 encode_late_vectors 复用）
        env_file: str | Path | None = None,  # 缺省懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化基类与 Token 计数器
        self.max_tokens = max_tokens  # 每个后切分跨度的目标 Token 上限
        # API 近似模式下局部跨度上下文向量与全文锚点向量的插值权重（0~1）
        self.context_weight = float(min(max(context_weight, 0.1), 0.95))  # 裁剪权重至 [0.1, 0.95] 合理区间
        self.model_client = model_client  # 可选模型客户端
        self._env_file = env_file  # 可选 .env 路径

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 切分文档并标注全文精确字符跨度坐标
        """切分文档并精确记录每个片段在全文中的字符起止坐标 [span_start, span_end]，供后池化阶段使用。"""
        _, body, _ = parse_governed_markdown(doc.content)  # 剥离 Frontmatter 提取正文
        clean_full = strip_rag_comments(body)  # 剥离治理锚点确保偏移坐标基于纯净全文
        if not clean_full:  # 空正文直接返回空列表
            return []  # 无跨度可切分

        sentences = split_sentences(clean_full)  # 按句切分便于在句边界打包跨度
        # 按 max_tokens 将相邻句子打包为跨度片段
        spans: list[str] = []  # 存放打包后的文本跨度列表
        buf: list[str] = []  # 当前正在累积的句子缓冲
        for s in sentences:  # 逐句打包至目标 Token 上限
            cand = "\n".join(buf + [s])  # 预拼候选跨度文本
            if buf and self.token_counter.count(cand) > self.max_tokens:  # 加入后超预算且缓冲非空
                spans.append("\n".join(buf))  # 定型当前跨度
                buf = [s]  # 用当前句开启下一个跨度
            else:  # 仍在预算内
                buf.append(s)  # 追加当前句
        if buf:  # 刷新末尾残余句子缓冲
            spans.append("\n".join(buf))  # 写入最后一个跨度

        # 追踪每个跨度在 clean_full 中的精确字符坐标，用于原生 Late Chunking 的 Token 对齐
        cursor = 0  # 单调递增字符搜索游标，避免重复文本回退错位
        chunks: list[Chunk] = []  # 收集附带精确跨度偏移的标准切片
        for idx, span_text in enumerate(spans):  # 逐个跨度定位在全文中的 [span_start, span_end]
            first_line = span_text.splitlines()[0].strip()  # 取首行作为稳定子串锚点
            pos = clean_full.find(first_line, cursor)  # 从当前游标位置起向后查找精确起点
            span_start = pos if pos != -1 else cursor  # 未命中时退回当前游标防 -1 越界
            span_end = min(len(clean_full), span_start + len(span_text))  # 推算跨度结束坐标并截断于全文长度
            cursor = max(cursor, span_end)  # 单调推进游标至本跨度末尾

            chunks.append(  # 封装带跨度坐标的 Late Chunking 切片对象
                self.build_chunk(  # 构造标准化 Chunk
                    doc=doc,  # 绑定源文档对象
                    chunk_index=idx,  # 写入跨度顺序下标
                    index_text=span_text,  # 索引文本为跨度原文
                    display_text=span_text,  # 展示文本为跨度原文
                    block_types=["late_chunk_span"],  # 标记块类型为后切分跨度
                    extra={  # 写入后池化阶段必需的精确偏移元数据
                        "span_start": span_start,  # 跨度在纯净全文中的起始字符索引
                        "span_end": span_end,  # 跨度在纯净全文中的结束字符索引
                        "full_doc_len": len(clean_full),  # 全文总字符数
                        "full_doc_preview": clean_full[:320],  # 全文首部实体预览用于调试
                    },
                )
            )
        return chunks  # 返回带字符偏移坐标的跨度切片列表

    def encode_late_vectors(  # 双路径 Late Chunking 上下文向量生成入口
        self,
        doc: ChunkDocument | str,  # 原始整篇文档（用于全局注意力或全文锚点提取）
        chunks: list[Chunk],  # 由本切片器生成的带 span 偏移的切片列表
        embed_fn: EmbedFn | None = None,  # 远程句级 Embedding API 回调（路径 B 使用）
        token_hidden_states_fn: TokenHiddenStatesFn | None = None,  # 本地长上下文 Token 隐状态回调（路径 A 使用）
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
    ) -> tuple[np.ndarray, str]:  # 返回 (L2 归一化切片向量矩阵, 实际执行的路径标识)
        """为切片生成 Late Chunking 向量：
        - 路径 A（原生模式）：若提供 token_hidden_states_fn（如本地 jina-embeddings-v3 / bge-m3），
          先对全文执行一次双向 Self-Attention，再严格按 span_start..span_end 对 Token 隐状态做 Mean Pooling；
        - 路径 B（API 近似模式）：若仅有远程 Embedding API（仅返回句级池化向量），则通过
          “文档首部实体锚点 + 前置滑窗语境 + 片段本体”的上下文融合向量模拟全篇指代注入效果。
        """
        normalized = self.normalize_document(doc)  # 统一标准化源文档对象
        _, body, _ = parse_governed_markdown(normalized.content)  # 剥离 Frontmatter 提取正文
        clean_full = strip_rag_comments(body)  # 获取与跨度坐标完全对齐的纯净全文

        # ---------------- 路径 A：原生 Token 级后池化（严格对应 arXiv:2409.04701 公式） ----------------
        if token_hidden_states_fn is not None:  # 优先走原生全篇双向注意力 + 跨度后池化路径
            token_spans, hidden_states = token_hidden_states_fn(clean_full)  # 一次性编码全文获取全部 Token 字符区间与隐状态矩阵
            pooled_rows: list[np.ndarray] = []  # 存放逐个切片后池化得到的稠密向量
            for c in chunks:  # 遍历每个切片按字符跨度对齐对应 Token
                c_start = int(c.metadata.extra.get("span_start", 0))  # 读取切片起始字符偏移
                c_end = int(c.metadata.extra.get("span_end", len(clean_full)))  # 读取切片结束字符偏移
                # 筛选落入当前切片字符跨度内的所有全篇上下文 Token 隐状态
                in_span_idxs = [  # 判断 Token 区间 (ts, te) 与切片区间 [c_start, c_end) 是否存在交集
                    t_idx  # 收集落入跨度内的 Token 下标
                    for t_idx, (ts, te) in enumerate(token_spans)  # 遍历所有 Token 的字符起止区间
                    if te > c_start and ts < c_end  # 区间相交判定条件
                ]
                if not in_span_idxs:  # 极端边界下未对齐到任何 Token 时的安全兜底
                    pooled = np.mean(hidden_states, axis=0)  # 兜底取全篇均值
                else:  # 正常命切片跨度内的上下文化 Token 隐状态集合
                    pooled = np.mean(hidden_states[in_span_idxs], axis=0)  # 核心：先全文注意力，后切片均值池化
                pooled_rows.append(pooled)  # 追加当前切片的后池化向量
            return _l2_normalize_rows(np.vstack(pooled_rows)), "native_token_pooling"  # 堆叠为二维矩阵并 L2 归一化返回

        # ---------------- 路径 B：纯 API 环境下的上下文窗口融合近似 ----------------
        resolved_embed_fn = resolve_embed_fn(
            embed_fn,
            model_client or self.model_client,
            required=True,
            env_file=self._env_file,
        )
        assert resolved_embed_fn is not None

        # 1. 文档级全局锚点向量（捕捉主实体、标题与文档类型）
        doc_anchor_text = f"{normalized.source_name}\n{clean_full[:500]}"  # 取文件名加正文前 500 字符构建全文主题锚点
        anchor_vec = _l2_normalize_rows(resolved_embed_fn([doc_anchor_text]))[0]  # 编码并归一化得到文档全局锚点单位向量

        # 2. 为每个跨度构造“前置上下文滑窗 + 当前片段”的局部语境文本并批量向量化
        contextual_texts: list[str] = []  # 存放携带前文尾部线索的局部上下文文本列表
        for idx, c in enumerate(chunks):  # 逐片拼接前置滑窗以消解跨句代词
            prev_snippet = chunks[idx - 1].display_text[-160:] if idx > 0 else clean_full[:160]  # 非首片借前一片尾 160 字，首片借全文首 160 字
            contextual_texts.append(f"{prev_snippet}\n{c.display_text}")  # 将前文线索与本片正文拼接
        local_vecs = _l2_normalize_rows(resolved_embed_fn(contextual_texts))  # 批量调用 Embedding API 并按行 L2 归一化

        # 3. 线性加权融合并重新执行 L2 归一化：v_late = norm(w * v_local_ctx + (1 - w) * v_doc_anchor)
        w = self.context_weight  # 读取局部上下文权重系数 w
        fused = w * local_vecs + (1.0 - w) * anchor_vec.reshape(1, -1)  # 将局部语境向量与全局文档锚点线性插值融合
        return _l2_normalize_rows(fused), "api_contextual_pooling"  # 重新 L2 归一化后返回近似 Late Chunking 向量矩阵
