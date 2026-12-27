# ==============================================================================
# omniloom/chunking/strategies/hybrid_modal.py
# Layer 1 旗舰异构策略：HybridModalChunker（策略注册名：hybrid_modal）
# 彻底解耦两大正交维度：
#   1) 块级模态切分内核（BlockHandlerRouter）：同一文档内部按 Block 模态差异化路由
#      - code    : atomic_keep -> ast_code (tree-sitter + ast.parse 门禁) -> code_fallback
#      - formula : 紧邻“其中/where”变量说明段绑定 + 超长多步 aligned 按 \\ 拆分重包 $$
#      - table   : auto_complexity (复杂 HTML 保护 / 简单表重贴表头) | row_kv (键值展开)
#      - text    : recursive_char (11 级引号感知) | semantic (句向量断点) | sentence_window
#      - visual  : 图文 + VLM 摘要原子绑定
#   2) 文档级正交上下文增强层（enhancement_mode）：
#      - none / parent_child / doc_summary / contextual_retrieval
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any  # 回调函数与通用类型标注

import numpy as np  # 向量类型标注

from omniloom.chunking.base import (  # 导入基类、计数、链表与模型回调解析工具
    BaseChunker,
    TokenCounter,
    link_chunks_doubly,
    resolve_embed_fn,
    resolve_llm_chat_fn,
    resolve_llm_fn,
)
from omniloom.chunking.block_router import BlockHandlerRouter  # 导入 Layer 1 五模态块级异构路由器
from omniloom.chunking.registry import register_chunker  # 导入全局策略注册装饰器
from omniloom.chunking.schema import (  # 导入标准契约与配方模型
    BlockRoutingPolicy,  # 块级模态路由策略表
    Chunk,  # 统一切片实体
    ChunkDocument,  # 标准输入文档
    ChunkingRecipe,  # 可落盘切片配方
    DocSummaryResult,  # 文档级摘要结果容器
    ParentChildResult,  # 父子双层结果容器
)
from omniloom.chunking.strategies.ir_rechunker import IRRechunker  # 复用双轨 IR 解析与 ApeRAG 树层级装箱机

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

EmbedFn = Callable[[list[str]], np.ndarray]  # 向量编码回调类型别名
LLMTextFn = Callable[[str, str], str]  # 纯文本生成回调类型别名
LLMCachedChatFn = Callable[[str, str], dict[str, Any] | str]  # 带前缀缓存计量的对话回调别名


@register_chunker("hybrid_modal")  # 注册第 16 个内置策略：单文档内多模态块级异构路由旗舰策略
class HybridModalChunker(BaseChunker):  # 块级模态异构路由 + 可选正交增强层的统一生产策略
    """单文档多模态块级异构切片器：在单篇文档内对代码/公式/表格/正文/视觉块分别应用最佳子策略并统一树装箱。"""

    strategy_name = "hybrid_modal"  # 策略唯一注册标识名
    strategy_family = "structure_aware"  # 归属结构感知与异构路由旗舰家族
    description = "单文档五模态块级异构路由（代码 AST 级联回退、公式变量绑定+多步拆、宽表键值/重贴头、文本多内核）+ 正交增强层"  # 策略简介

    def __init__(  # 初始化块级模态路由策略、可选整套 Recipe 与正交增强层回调
        self,  # 当前切片器实例
        max_tokens: int = 260,  # 单片目标 Token 预算上限
        overlap_tokens: int = 30,  # 超长正文拆片重叠预算
        block_policy: BlockRoutingPolicy | dict[str, Any] | None = None,  # 块级五模态路由配置表
        recipe: ChunkingRecipe | None = None,  # 可选直接传入完整 ChunkingRecipe 一键驱动
        text_strategy: str | None = None,  # 快捷覆盖正文块切分策略
        code_strategy: str | None = None,  # 快捷覆盖代码块切分策略
        table_strategy: str | None = None,  # 快捷覆盖表格块处理策略
        formula_strategy: str | None = None,  # 快捷覆盖公式块处理策略
        enhancement_mode: str | None = None,  # 正交上下文增强层：none | parent_child | doc_summary | contextual_retrieval
        parent_max_tokens: int = 560,  # 当 enhancement_mode="parent_child" 时的父块预算
        embed_fn: EmbedFn | None = None,  # 可选 Embedding 回调（供 text_strategy="semantic" 使用）
        llm_fn: LLMTextFn | None = None,  # 可选 LLM 文本回调（供 doc_summary 增强层使用）
        llm_chat_fn: LLMCachedChatFn | None = None,  # 可选前缀缓存对话回调（供 contextual_retrieval 增强层使用）
        token_counter: TokenCounter | None = None,  # 可选共享 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端（OmniModelClient 或自定义实现）
        env_file: str | Path | None = None,  # 按需懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类与共享 Token 计数器
        if recipe is not None:  # 若传入完整 Recipe 则以配方参数为基线
            max_tokens = recipe.max_tokens  # 采用配方主 Token 预算
            overlap_tokens = recipe.overlap_tokens  # 采用配方重叠预算
            resolved_policy = recipe.block_policy.model_copy(deep=True)  # 深拷贝配方内块级路由表
            resolved_enhance = enhancement_mode or recipe.enhancement_mode  # 采用配方增强模式
            if "parent_max_tokens" in recipe.extra_kwargs:  # 透传可选父块预算
                parent_max_tokens = int(recipe.extra_kwargs["parent_max_tokens"])  # 覆盖父块预算
        else:  # 未使用完整配方时按显式参数构造块级路由表
            if isinstance(block_policy, dict):  # 兼容字典形式传入路由配置
                resolved_policy = BlockRoutingPolicy.model_validate(block_policy)  # 校验转换为强类型配置
            elif isinstance(block_policy, BlockRoutingPolicy):  # 已有强类型对象时拷贝避免外部串改
                resolved_policy = block_policy.model_copy(deep=True)  # 深拷贝配置对象
            else:  # 缺省使用全模态智能级联策略
                resolved_policy = BlockRoutingPolicy()  # 初始化默认全模态级联配置
            resolved_enhance = enhancement_mode or "none"  # 默认纯零 LLM 高速切片模式

        # 允许快捷构造参数覆写单个模态的子策略，便于 CLI 或快速实验调参
        if text_strategy is not None:  # 覆写正文模态内核
            resolved_policy.text_strategy = text_strategy  # 更新正文策略
        if code_strategy is not None:  # 覆写代码模态内核
            resolved_policy.code_strategy = code_strategy  # 更新代码策略
        if table_strategy is not None:  # 覆写表格模态内核
            resolved_policy.table_strategy = table_strategy  # 更新表格策略
        if formula_strategy is not None:  # 覆写公式模态内核
            resolved_policy.formula_strategy = formula_strategy  # 更新公式策略

        if resolved_enhance not in {"none", "parent_child", "doc_summary", "contextual_retrieval"}:  # 校验正交增强层合法性
            raise ValueError(f"不支持的 enhancement_mode: {resolved_enhance}")  # 拦截非法枚举

        self.max_tokens = max_tokens  # 主单片预算上限
        self.overlap_tokens = overlap_tokens  # 重叠预算
        self.block_policy = resolved_policy  # 生效的五模态块级路由策略表
        self.enhancement_mode = resolved_enhance  # 生效的正交上下文增强模式
        self.parent_max_tokens = max(parent_max_tokens, max_tokens + 120)  # 父子增强模式下保证父块大于子块
        self.model_client = model_client  # 可选统一模型客户端
        self._env_file = env_file  # 延迟加载配置路径
        self.embed_fn = resolve_embed_fn(embed_fn, model_client)  # 可选 Embedding 回调
        self.llm_fn = resolve_llm_fn(llm_fn, model_client)  # 可选 LLM 文本回调
        self.llm_chat_fn = resolve_llm_chat_fn(llm_chat_fn, model_client)  # 可选前缀缓存对话回调
        self.last_stats: dict[str, Any] = {}  # 保存最近一次执行的路由账本、降噪统计与 LLM 消耗

    def _build_ir_engine(self, max_tokens: int, overlap_tokens: int) -> tuple[IRRechunker, BlockHandlerRouter]:  # 构造挂载五模态路由器的 IRRechunker 实例
        """创建并绑定 BlockHandlerRouter 与 IRRechunker，统一驱动双轨解析、模态路由与树层级装箱。"""
        eff_embed_fn = self.embed_fn
        if eff_embed_fn is None and self.block_policy.text_strategy == "semantic":
            eff_embed_fn = resolve_embed_fn(None, self.model_client, required=True, env_file=self._env_file)
            self.embed_fn = eff_embed_fn
        router = BlockHandlerRouter(  # 初始化 Layer 1 五模态异构路由器
            policy=self.block_policy,  # 传入块级模态路由策略表
            token_counter=self.token_counter,  # 共享记忆化计数器
            embed_fn=eff_embed_fn,  # 注入可选向量回调供 semantic 文本内核使用
            model_client=self.model_client,  # 透传统一模型客户端
        )
        engine = IRRechunker(  # 初始化底层双轨 IR 解析与 ApeRAG 树层级装箱机
            max_tokens=max_tokens,  # 切片目标预算
            overlap_tokens=overlap_tokens,  # 拆片重叠预算
            inject_hierarchy=self.block_policy.inject_hierarchy,  # 双前缀开关
            prefix_style=self.block_policy.prefix_style,  # 双前缀风格
            split_large_tables=(self.block_policy.table_strategy in {"auto_complexity", "header_repeat"}),  # 简单表重贴头开关
            drop_noise_blocks=self.block_policy.drop_noise_blocks,  # 切前版面降噪开关
            reference_mode=self.block_policy.reference_mode,  # 参考文献隔离策略
            toc_mode=self.block_policy.toc_mode,  # 目录隔离策略
            bind_visual_blocks=(self.block_policy.visual_strategy == "compound_bind"),  # 图文原子绑定开关
            block_router=router,  # 挂载五模态异构路由器
            token_counter=self.token_counter,  # 共享计数器
        )
        return engine, router  # 返回装配完毕的引擎与路由器

    def _rebrand_chunks(self, chunks: list[Chunk]) -> list[Chunk]:  # 将底层 IRRechunker 产出的切片 strategy 与 chunk_id 规范标记为 hybrid_modal
        """统一将策略标识与 chunk_id 策略段更新为 hybrid_modal 并记录活跃增强模式，刷新双向链表保证零断链。"""
        out: list[Chunk] = []  # 收集标准化策略标识后的切片
        for idx, c in enumerate(chunks):  # 逐片更新策略标识与统一主键
            new_cid = f"{c.metadata.doc_id}:{self.strategy_name}:{idx:04d}"  # 统一采用 hybrid_modal 命名空间主键
            new_meta = c.metadata.model_copy(
                update={
                    "strategy": self.strategy_name,  # 统一标明来自 hybrid_modal 异构策略
                    "chunk_index": idx,  # 重排连续顺序编号
                    "extra": {
                        **c.metadata.extra,
                        "enhancement_mode": self.enhancement_mode,  # 记录正交增强层模式
                        "block_policy_summary": f"text={self.block_policy.text_strategy},code={self.block_policy.code_strategy},table={self.block_policy.table_strategy},formula={self.block_policy.formula_strategy}",  # 记录生效模态配方摘要
                    },
                }
            )
            out.append(c.model_copy(update={"chunk_id": new_cid, "metadata": new_meta}))  # 不可变更新切片实体
        return link_chunks_doubly(out)  # 刷新双向链表指针确保零断链

    def chunk_with_parents(self, doc_or_text: ChunkDocument | str) -> ParentChildResult:  # 支持 enhancement_mode="parent_child" 的全模态 Small-to-Big 输出
        """先按全模态异构路由切出大粒度完整父块，再以细粒度全模态路由生成子块并绑定 parent_id。"""
        doc = self.normalize_document(doc_or_text)  # 标准化文档与标签
        parent_engine, _ = self._build_ir_engine(max_tokens=self.parent_max_tokens, overlap_tokens=0)  # 构造大粒度父块引擎
        child_engine, _ = self._build_ir_engine(max_tokens=self.max_tokens, overlap_tokens=self.overlap_tokens)  # 构造细粒度子块引擎

        raw_parents = parent_engine.chunk(doc)  # 切出保留完整代码/公式/表格上下文的父块
        parents: list[Chunk] = []  # 定型父块列表
        children: list[Chunk] = []  # 定型子块列表

        for p_idx, p in enumerate(raw_parents):  # 逐个父块派生同模态受保护的子块
            p_id = f"{doc.doc_id}:{self.strategy_name}:p{p_idx:04d}"  # 生成确定性父块 ID
            sub_doc = ChunkDocument(  # 将父块展示正文包装为独立子文档供细粒度异构切分
                doc_id=f"{doc.doc_id}_p{p_idx:04d}",  # 临时子文档 ID
                content=p.display_text,  # 使用纯净父块正文避免双前缀叠加
                source_name=doc.source_name,  # 继承来源名
                doc_type=doc.doc_type,  # 继承文档格式
                labels=dict(doc.labels),  # 继承业务标签
            )
            raw_children = child_engine.chunk(sub_doc)  # 用全模态路由细拆子块（同样保护代码 AST 与公式！）
            if not raw_children:  # 兜底确保父块至少派生 1 个子块
                raw_children = [p]  # 复用父块自身

            child_ids: list[str] = []  # 收集归属本父块的全部子块 ID
            for sub in raw_children:  # 为每个子块继承父块的双向 SourceMap 并写入 parent_id
                c_idx = len(children)  # 全局子块顺序号
                c_id = f"{doc.doc_id}:{self.strategy_name}:c{c_idx:04d}"  # 生成唯一子块 ID
                child_ids.append(c_id)  # 登记子块 ID
                c_meta = sub.metadata.model_copy(
                    update={
                        "doc_id": doc.doc_id,  # 归属原文档 ID
                        "strategy": self.strategy_name,  # 策略名
                        "chunk_index": c_idx,  # 全局子块序号
                        "section_path": p.metadata.section_path or sub.metadata.section_path,  # 继承完整章节路径
                        "page_num": p.metadata.page_num,  # 继承页码
                        "page_nums": list(p.metadata.page_nums),  # 继承跨页集合
                        "md_source_map": p.metadata.md_source_map,  # 继承父块行包络
                        "pdf_source_map": list(p.metadata.pdf_source_map),  # 继承父块 PDF bbox
                        "asset_uris": list(p.metadata.asset_uris),  # 继承视觉资产
                        "chunk_role": "child" if p.metadata.chunk_role == "standard" else p.metadata.chunk_role,  # 保留参考/目录隔离角色
                        "parent_id": p_id,  # 绑定父块外键
                        "window_context": p.display_text,  # 内嵌完整父块生成上下文
                        "extra": {**sub.metadata.extra, "enhancement_mode": "parent_child"},  # 标注父子增强模式
                    }
                )
                children.append(sub.model_copy(update={"chunk_id": c_id, "metadata": c_meta}))  # 收录子块

            p_meta = p.metadata.model_copy(  # 封装父块元数据并挂载 child_ids
                update={
                    "strategy": self.strategy_name,  # 策略名
                    "chunk_index": p_idx,  # 父块序号
                    "chunk_role": "parent" if p.metadata.chunk_role == "standard" else p.metadata.chunk_role,  # 标记父块角色
                    "child_ids": child_ids,  # 登记下属子块列表
                    "extra": {**p.metadata.extra, "enhancement_mode": "parent_child"},  # 标注增强模式
                }
            )
            parents.append(p.model_copy(update={"chunk_id": p_id, "metadata": p_meta}))  # 收录父块

        parents = link_chunks_doubly(parents)  # 串联父块双向链表
        children = link_chunks_doubly(children)  # 串联子块双向链表
        self.last_stats = {  # 汇总完整统计账本
            **parent_engine.last_stats,
            "enhancement_mode": "parent_child",
            "parent_chunks": len(parents),
            "child_chunks": len(children),
            "llm_calls": 0,  # 父子增强零 LLM 调用
        }
        return ParentChildResult(parents=parents, children=children)  # 返回标准父子双集合结果

    def chunk_with_summary(self, doc_or_text: ChunkDocument | str) -> DocSummaryResult:  # 支持 enhancement_mode="doc_summary" 的文档摘要增强输出
        """在全模态异构路由切片之上叠加短文直出 / 长文 Map-Reduce 文档级宏观摘要块。"""
        from omniloom.chunking.strategies.hierarchical import DocSummaryChunker  # 按需延迟导入复用 Map-Reduce 归约能力

        doc = self.normalize_document(doc_or_text)  # 标准化文档
        engine, _ = self._build_ir_engine(max_tokens=self.max_tokens, overlap_tokens=self.overlap_tokens)  # 构造全模态基础引擎
        base_chunks = self._rebrand_chunks(engine.chunk(doc))  # 产出全模态底层章节切片

        sum_chunker = DocSummaryChunker(  # 借用 DocSummaryChunker 生成全篇宏观摘要
            llm_fn=self.llm_fn,  # 注入可选 LLM 回调（None 时自动离线抽提兜底）
            section_max_tokens=self.max_tokens,  # 对齐切片预算
            allow_extractive_fallback=True,  # 无密钥时安全降级
            token_counter=self.token_counter,  # 共享计数器
        )
        ds_res = sum_chunker.chunk_with_summary(doc)  # 生成宏观摘要块
        # 更新摘要块策略名并沿用高质量的全模态底层章节切片
        summary_chunk = ds_res.doc_summary.model_copy(
            update={
                "chunk_id": f"{doc.doc_id}:{self.strategy_name}:doc_summary",  # 唯一摘要主键
                "metadata": ds_res.doc_summary.metadata.model_copy(
                    update={
                        "strategy": self.strategy_name,  # 统一策略名
                        "extra": {**ds_res.doc_summary.metadata.extra, "enhancement_mode": "doc_summary"},  # 标明增强模式
                    }
                ),
            }
        )
        self.last_stats = {  # 汇总路由与 LLM 账本
            **engine.last_stats,
            "enhancement_mode": "doc_summary",
            "used_map_reduce": ds_res.used_map_reduce,
            "llm_calls": sum_chunker.last_stats.get("llm_calls", 0),  # 透传实际 LLM 调用次数
        }
        return DocSummaryResult(  # 返回全模态底层切片 + 宏观摘要双层结果
            doc_summary=summary_chunk,  # 宏观摘要块
            section_chunks=base_chunks,  # 全模态异构底层切片
            map_summaries=ds_res.map_summaries,  # 局部摘要审计记录
            used_map_reduce=ds_res.used_map_reduce,  # 是否触发 Map-Reduce
        )

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 统一单层切分入口（自动适配 enhancement_mode）
        """执行五模态块级异构路由与树层级装箱，并按 enhancement_mode 叠加可选正交上下文增强层。"""
        if self.enhancement_mode == "parent_child":  # 父子增强模式在单层调用时返回携带 window_context 的子块列表
            return self.chunk_with_parents(doc).children  # 返回子块列表

        if self.enhancement_mode == "doc_summary":  # 文档摘要增强模式返回 [宏观摘要] + 全模态底层切片
            res = self.chunk_with_summary(doc)  # 执行双层生成
            return link_chunks_doubly([res.doc_summary] + res.section_chunks)  # 合并串联链表

        engine, _ = self._build_ir_engine(max_tokens=self.max_tokens, overlap_tokens=self.overlap_tokens)  # 构造全模态引擎
        base_chunks = self._rebrand_chunks(engine.chunk(doc))  # 执行双轨解析 + 五模态块级路由 + 树装箱

        if self.enhancement_mode == "contextual_retrieval" and (self.llm_chat_fn is not None or self.llm_fn is not None):  # 正交叠加语境导语增强
            # 仅对标准正文/代码/公式/表格切片补充 1~2 句全局文档语境导语（跳过被隔离的 reference/toc 省成本）
            full_doc_ctx = doc.content[:14000]  # 限制前缀缓存系统背景长度防止爆窗
            sys_prompt = (
                "你是企业级 RAG 上下文检索专家。下面给出完整文档作为前缀缓存背景，"
                "请仅用 1~2 句凝练中文说明当前片段在文档中的位置、涉及实体或函数背景，严禁复述片段原文。\n\n"
                f"<document name=\"{doc.source_name}\">\n{full_doc_ctx}\n</document>"
            )
            enhanced: list[Chunk] = []  # 收集增强后的切片
            llm_calls = 0  # 记录实际 LLM 调用次数
            for c in base_chunks:  # 逐片决定是否叠加全局语境导语
                if c.metadata.chunk_role in {"reference", "toc"}:  # 隔离辅助块免调 LLM 节省预算
                    enhanced.append(c)  # 原样保留
                    continue  # 跳过辅助块
                user_msg = f"请为以下片段生成 1~2 句前置语境导语（不超过 60 字）：\n<chunk>\n{c.display_text[:1200]}\n</chunk>"  # 组装用户消息
                try:  # 容错调用带前缀缓存或普通 LLM 回调
                    if self.llm_chat_fn is not None:  # 优先走 Prefix Caching 对话回调
                        resp = self.llm_chat_fn(sys_prompt, user_msg)  # 发起调用
                        ctx_prefix = str(resp.get("content", "") if isinstance(resp, dict) else resp).strip()  # 提取文本
                    else:  # 回退纯文本生成回调
                        assert self.llm_fn is not None  # 类型收窄
                        ctx_prefix = str(self.llm_fn(sys_prompt, user_msg)).strip()  # 发起调用
                    llm_calls += 1  # 累加调用次数
                except Exception:  # 单片异常时保留原索引文本不中断整篇入库
                    ctx_prefix = ""  # 容错降级
                if ctx_prefix:  # 成功生成语境导语时注入 index_text 顶部，display_text 仍保持绝对纯净
                    new_index = f"[全局语境] {ctx_prefix}\n{c.index_text}"  # 合成增强检索文本
                    new_meta = c.metadata.model_copy(update={"context_prefix": ctx_prefix, "chunk_role": "contextual"})  # 记录导语元数据
                    enhanced.append(
                        c.model_copy(
                            update={
                                "index_text": new_index,
                                "token_count": self.token_counter.count(new_index),
                                "char_count": len(new_index),
                                "metadata": new_meta,
                            }
                        )
                    )
                else:  # 容错保留原片
                    enhanced.append(c)  # 原样收录
            self.last_stats = {**engine.last_stats, "enhancement_mode": "contextual_retrieval", "llm_calls": llm_calls}  # 更新账本
            return link_chunks_doubly(enhanced)  # 重新串接链表返回

        self.last_stats = {**engine.last_stats, "enhancement_mode": self.enhancement_mode, "llm_calls": 0}  # 记录纯零 LLM 路由账本
        return base_chunks  # 返回全模态异构路由切片
