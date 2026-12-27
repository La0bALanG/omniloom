# ==============================================================================
# omniloom/chunking/strategies/hierarchical.py
# 第四代层次与多表征切片家族（v0.3.0）：
#   1) ParentChildChunker（Small-to-Big 父子双层索引：小块检索、大块生成）
#   2) MultiRepresentationChunker（摘要 + 假设性问题轻索引 -> 回查原文父块）
#   3) DocSummaryChunker（借鉴 ApeRAG SummaryIndexer：短文直出 + 长文 Map-Reduce 文档级摘要）
# ==============================================================================

from __future__ import annotations  # 启用延迟类型注解求值，支持新式联合类型语法

import json  # 解析 LLM 返回的 JSON 格式摘要与假设性问题
import re  # 清理 LLM 输出中可能包裹的 ```json 围栏
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any  # 回调与类型标注

from omniloom.chunking.base import (  # 导入基类、坐标合并、清洗、链表与模型回调解析工具
    BaseChunker,  # 所有策略统一抽象基类
    TokenCounter,  # 带记忆化缓存的 Token 计数器
    format_metadata_prefix,  # 层级与业务标签双前缀格式化器
    link_chunks_doubly,  # 双向链表指针串接工具
    merge_md_source_maps,  # 合并多块 Markdown 行包络
    merge_pdf_source_maps,  # 合并多页 PDF bbox 并集
    parse_governed_markdown,  # 剥离 Frontmatter 提取正文
    resolve_llm_fn,  # 统一解析 llm_fn / model_client / OmniModelClient
    strip_rag_comments,  # 清除治理注释
)
from omniloom.chunking.registry import register_chunker  # 注册装饰器
from omniloom.chunking.schema import (  # 标准数据契约
    Chunk,  # 统一切片实体模型
    ChunkDocument,  # 统一输入文档模型
    DocSummaryResult,  # Map-Reduce 文档级摘要双层输出容器
    MultiRepResult,  # 多表征双层输出结果容器
    ParentChildResult,  # 父子双层输出结果容器
)
from omniloom.chunking.strategies.ir_rechunker import (
    IRRechunker,  # 当输入携带 content_list 时直通 IR 保留完整坐标与视觉绑定
)
from omniloom.chunking.strategies.rule_based import RecursiveCharChunker  # 子块细切引擎
from omniloom.chunking.strategies.structure_aware import MarkdownHierarchyChunker  # 父块结构切分引擎

if TYPE_CHECKING:
    from omniloom.contracts import ModelClientProtocol

# 标准 LLM 文本生成回调签名：(system_prompt, user_prompt) -> response_text
LLMTextFn = Callable[[str, str], str]  # 抽象文本生成模型调用接口，解耦具体厂商 SDK


def _extract_json_object(raw_text: str) -> dict[str, Any]:  # 从模型自由输出中稳健解析 JSON 字典
    """容错提取 LLM 输出中的 JSON 对象（自动剥离 Markdown 代码围栏与前后闲聊）。"""
    cleaned = re.sub(r"```(?:json)?\s*", "", raw_text or "", flags=re.IGNORECASE).replace("```", "").strip()  # 去除 ```json 代码块标记与首尾空白
    start = cleaned.find("{")  # 定位首个左大括号起点
    end = cleaned.rfind("}")  # 定位最后一个右大括号终点
    if start != -1 and end != -1 and end > start:  # 确认存在合法成对大括号区间
        try:  # 捕获可能出现的非规范 JSON 语法异常
            obj = json.loads(cleaned[start : end + 1])  # 解析截取出的核心 JSON 子串
            if isinstance(obj, dict):  # 确认反序列化结果确实是字典对象
                return obj  # 成功返回解析后的字典
        except Exception:  # 解析失败时静默降级而非中断批处理
            pass  # 交由下方兜底返回空字典
    return {}  # 未提取到合法 JSON 对象时返回空字典供调用方降级处理


@register_chunker("parent_child")  # 将父子双层切片策略注册到全局注册中心
class ParentChildChunker(BaseChunker):  # Small-to-Big 父子双层索引切片器
    """父子文档切分器（Small-to-Big 架构）：先结构化切大父块，再细切高信噪比子块并绑定 parent_id。"""

    strategy_name = "parent_child"  # 策略注册唯一名
    strategy_family = "hierarchical"  # 归属第四代层次与多表征家族
    description = "Small-to-Big 双层切分：小粒度子块进向量库提精准度，命中后按 parent_id 回查完整父块送 LLM"  # 策略说明

    def __init__(  # 初始化父子双层切片器参数
        self,
        parent_max_tokens: int = 420,  # 父块最大 Token 预算（送入 LLM 生成的完整语境）
        child_max_tokens: int = 110,  # 子块最大 Token 预算（送入向量库的高信噪比检索单元）
        child_overlap_tokens: int = 18,  # 子块滑动切分重叠 Token 数
        inject_breadcrumb: bool = True,  # 是否向子块 index_text 注入父级章节面包屑
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及 Token 计数器
        if child_max_tokens >= parent_max_tokens:  # 校验 Small-to-Big 粒度约束关系
            raise ValueError("child_max_tokens 必须小于 parent_max_tokens")  # 子块不小于父块时拒绝初始化
        self.parent_max_tokens = parent_max_tokens  # 面向 LLM 生成的大粒度父块预算
        self.child_max_tokens = child_max_tokens  # 面向向量检索的小粒度子块预算
        self.child_overlap_tokens = child_overlap_tokens  # 子块间重叠 Token 数
        self.inject_breadcrumb = inject_breadcrumb  # 子块检索文本是否携带父块章节面包屑

    def chunk_with_parents(  # 输出完整父块+子块双层结构的主方法
        self,
        doc: ChunkDocument | str,  # 输入文档对象或原始 Markdown 文本
        doc_id: str | None = None,  # 可选文档唯一 ID
        source_name: str | None = None,  # 可选源文件名
        doc_type: str | None = None,  # 可选文档类型
        metadata: dict[str, Any] | None = None,  # 可选业务附加元数据
    ) -> ParentChildResult:  # 返回封装 parents 与 children 双向链表的结构化结果
        """返回结构化 ParentChildResult(parents, children)，便于双存储（DocStore + VectorStore）入库。"""
        normalized = self.normalize_document(  # 将字符串或文档对象统一标准化为 ChunkDocument
            doc=doc,  # 透传原始输入
            doc_id=doc_id,  # 透传文档 ID
            source_name=source_name,  # 透传源文件名
            doc_type=doc_type,  # 透传文档类型
            metadata=metadata,  # 透传扩展元数据
        )

        # 阶段 1：携带 content_list 时直通 IRRechunker 保留完整 PDF bbox 与图文绑定，否则用 MarkdownHierarchyChunker
        if normalized.content_list:  # 具备结构化 IR 块流时优先走零损耗直通路径
            parent_splitter: BaseChunker = IRRechunker(  # 使用旗舰 IR 切片器生成带完整坐标与降噪分流的父块
                max_tokens=self.parent_max_tokens,  # 设定父块 Token 上限
                inject_hierarchy=self.inject_breadcrumb,  # 同步前缀注入开关
                split_large_tables=True,  # 简单超长表按行分片重贴表头
                token_counter=self.token_counter,  # 复用同一 Token 计数器
            )
        else:  # 纯 Markdown 输入走经典结构感知父块切分器
            parent_splitter = MarkdownHierarchyChunker(  # 实例化结构感知父块切分器
                max_tokens=self.parent_max_tokens,  # 设定父块 Token 上限
                inject_breadcrumb=self.inject_breadcrumb,  # 同步面包屑注入开关
                split_large_tables=True,  # 开启超长表格自动拆表并重贴表头
                token_counter=self.token_counter,  # 复用同一 Token 计数器保持口径一致
            )
        raw_parents = parent_splitter.chunk(normalized)  # 切分得到第一层原始父块列表

        # 阶段 2：用 RecursiveCharChunker 在每个父块内部切出紧凑子块
        child_splitter = RecursiveCharChunker(  # 实例化递归分隔符子块细切器
            max_tokens=self.child_max_tokens,  # 设定紧凑子块 Token 上限
            overlap_tokens=self.child_overlap_tokens,  # 设定子块重叠步长减少边界漏召回
            token_counter=self.token_counter,  # 复用同一 Token 计数器
        )

        parents: list[Chunk] = []  # 收集标准化父块（入库 DocStore）
        children: list[Chunk] = []  # 收集标准化子块（入库 VectorStore）

        for p_idx, rp in enumerate(raw_parents):  # 逐个父块生成其下属高信噪比子块
            parent_cid = f"{normalized.doc_id}__parent__{p_idx:04d}"  # 生成确定性父块全局唯一 ID
            # 构造子块临时文档对象（只切父块干净正文，不重复切面包屑）
            sub_doc = ChunkDocument(  # 将单个父块正文封装为临时子文档供递归细切
                doc_id=normalized.doc_id,  # 继承原文档 ID
                content=rp.display_text,  # 仅传入无面包屑的纯净正文
                source_name=normalized.source_name,  # 继承源文件名
                doc_type=normalized.doc_type,  # 继承文档类型
                metadata=normalized.metadata,  # 继承文档元数据
            )
            # 若父块本身是原子表格、代码块、公式或复合视觉块，则避免将其腰斩，直接生成一个指向父块的子索引块
            if any(bt in ("table", "code", "formula", "visual_compound") for bt in rp.metadata.block_types):  # 识别不可破坏的原子结构块
                raw_children_texts = [rp.display_text]  # 整块作为唯一子块保护结构完整
            else:  # 普通叙述段落父块
                raw_children_texts = [c.display_text for c in child_splitter.chunk(sub_doc)] or [rp.display_text]  # 细切为多个紧凑子块，空切时兜底回退父块正文

            cur_child_ids: list[str] = []  # 记录归属当前父块的全部子块 ID 列表
            child_role = rp.metadata.chunk_role if rp.metadata.chunk_role in {"reference", "toc"} else "child"  # 保留参考文献/目录隔离标记
            for c_text in raw_children_texts:  # 逐个子文本封装标准子 Chunk
                child_cid = f"{normalized.doc_id}__child__{len(children):04d}"  # 分配全局递增子块 ID
                cur_child_ids.append(child_cid)  # 登记至当前父块的子列表
                sec_path = rp.metadata.section_path or normalized.source_name  # 提取父块章节路径，缺失时退回文件名
                # 子块 index_text 注入父级章节面包屑与可选业务标签，兼顾细粒度匹配与路径消歧
                if self.inject_breadcrumb:  # 启用路径前缀注入
                    prefix = format_metadata_prefix(normalized.source_name, sec_path, labels=normalized.labels, style="compact")  # 构造紧凑面包屑+标签前缀
                    idx_text = f"{prefix}\n{c_text}"  # 拼接建索文本
                else:  # 关闭时保持纯子块文本
                    idx_text = c_text  # 原样建索
                children.append(  # 追加封装完毕的检索子块
                    self.build_chunk(  # 构造标准化子 Chunk 对象
                        doc=normalized,  # 绑定源文档
                        chunk_index=len(children),  # 写入子块顺序下标
                        index_text=idx_text,  # 写入带路径消歧的检索文本
                        display_text=c_text,  # 写入纯净子块展示文本
                        section_path=sec_path,  # 写入继承自父块的章节路径
                        page_num=rp.metadata.page_num,  # 继承父块代表页码
                        page_nums=rp.metadata.page_nums,  # 继承父块完整页码列表
                        md_source_map=rp.metadata.md_source_map,  # 继承父块 Markdown 行号包络
                        pdf_source_map=rp.metadata.pdf_source_map,  # 继承父块 PDF bbox 高亮坐标
                        asset_uris=rp.metadata.asset_uris,  # 继承父块关联视觉资产
                        block_types=rp.metadata.block_types,  # 继承父块元素类型标签
                        chunk_role=child_role,  # 显式标记角色（child / reference / toc）
                        parent_id=parent_cid,  # 绑定外键指针指向所属父块
                        window_context=rp.display_text,  # 生成时直接回填完整父块正文
                        extra={"parent_tokens": rp.token_count},  # 记录所属父块 Token 规模便于预算控制
                        chunk_id_override=child_cid,  # 使用确定性子块 ID 覆盖默认哈希 ID
                    )
                )

            # 组装标准父块对象，并反向记录下属 child_ids
            parents.append(  # 将当前父块加入父层存储列表
                self.build_chunk(  # 构造标准化父 Chunk 对象
                    doc=normalized,  # 绑定源文档
                    chunk_index=p_idx,  # 写入父块顺序编号
                    index_text=rp.index_text,  # 保留父块完整索引文本
                    display_text=rp.display_text,  # 保留父块完整展示正文
                    section_path=rp.metadata.section_path,  # 保留父块章节路径
                    page_num=rp.metadata.page_num,  # 保留代表页码
                    page_nums=rp.metadata.page_nums,  # 保留完整页码集合
                    md_source_map=rp.metadata.md_source_map,  # 保留 Markdown 行号包络
                    pdf_source_map=rp.metadata.pdf_source_map,  # 保留 PDF bbox 坐标
                    asset_uris=rp.metadata.asset_uris,  # 保留关联视觉资产
                    block_types=rp.metadata.block_types,  # 保留块类型标签
                    chunk_role="parent",  # 显式标记角色为父块
                    child_ids=cur_child_ids,  # 反向挂载全部下属子块 ID
                    extra={"child_count": len(cur_child_ids)},  # 记录分裂出的子块数量
                    chunk_id_override=parent_cid,  # 使用确定性父块 ID
                )
            )

        return ParentChildResult(  # 为父层与子层各自建立前后双向链表后封装返回
            parents=link_chunks_doubly(parents),  # 串联父块 prev/next 双向指针
            children=link_chunks_doubly(children),  # 串联子块 prev/next 双向指针
        )

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 实现基类抽象方法默认返回检索子块
        """标准 BaseChunker 接口默认返回待建索的子块列表（每个子块已挂接父块 window_context）。"""
        return self.chunk_with_parents(doc).children  # 委托双层切分并提取子块列表供向量库建索


@register_chunker("multi_representation")  # 将多表征索引切片策略注册至全局注册中心
class MultiRepresentationChunker(BaseChunker):  # Multi-Vector 摘要+假设性问题多表征切片器
    """多表征索引切片器：为每个父块生成“浓缩摘要 + 假设性用户提问”建索，命中后回查原文父块。"""

    strategy_name = "multi_representation"  # 策略注册唯一名
    strategy_family = "hierarchical"  # 归属第四代层次与多表征家族
    description = "Multi-Vector Indexing：以 LLM 生成的摘要与假设性问题作为检索代理，消除口语问法与文档术语鸿沟"  # 策略说明

    def __init__(  # 初始化多表征索引切片器参数
        self,
        llm_fn: LLMTextFn | None = None,  # 外部注入的 LLM 文本生成回调
        parent_max_tokens: int = 380,  # 底层父块最大 Token 预算
        num_questions: int = 2,  # 每个父块生成的假设性用户问题数量
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
        env_file: str | Path | None = None,  # 缺省懒加载 OmniModelClient 时使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化基类及 Token 计数器
        self.model_client = model_client  # 保存统一模型客户端引用
        self._env_file = env_file  # 延迟加载配置路径
        self.llm_fn = resolve_llm_fn(llm_fn, model_client)  # 优先外部回调，其次绑定 model_client.llm_text
        self.parent_max_tokens = parent_max_tokens  # 记录底层父块长度预算
        self.num_questions = max(1, min(num_questions, 5))  # 每个父块生成的假设性问题数

    def _get_llm_fn(self) -> LLMTextFn:  # 运行时获取 LLM 回调（支持懒加载 OmniModelClient）
        if self.llm_fn is None:
            self.llm_fn = resolve_llm_fn(None, self.model_client, required=True, env_file=self._env_file)
        assert self.llm_fn is not None
        return self.llm_fn

    def _generate_representations(self, parent: Chunk) -> tuple[str, list[str]]:  # 调用 LLM 为单个父块衍生轻量检索代理
        """调用 LLM 为单个父块生成 1 条核心摘要与 N 条典型用户检索提问。"""
        llm_fn = self._get_llm_fn()  # 解析或按需懒加载 LLM 回调
        sys_prompt = (  # 构造严格约束 JSON 输出结构的系统提示词
            "你是企业知识库检索索引工程师。请阅读给定文档片段，提炼 1 句信息密度极高的中文核心摘要"  # 角色设定与摘要任务指令
            f"（保留所有关键编号、指标、实体名），并构造 {self.num_questions} 个用户最可能用来检索该片段的中文问题。"  # 要求保留精确实体并生成 N 条口语检索问题
            '严格输出 JSON：{"summary": "...", "questions": ["...", "..."]}，不要输出多余说明。'  # 强制 JSON 契约防闲聊干扰解析
        )
        user_prompt = (  # 组装携带来源与路径上下文的用户提示词
            f"文档名：{parent.metadata.source_name}\n"  # 注入源文件名辅助消歧
            f"章节路径：{parent.metadata.section_path}\n"  # 注入层级标题路径
            f"原文片段：\n{parent.display_text}"  # 注入完整父块正文
        )
        raw = llm_fn(sys_prompt, user_prompt)  # 发起 LLM 生成请求
        parsed = _extract_json_object(raw)  # 容错提取响应中的 JSON 字典
        summary = str(parsed.get("summary") or "").strip()  # 读取并清理核心摘要文本
        questions = [str(q).strip() for q in (parsed.get("questions") or []) if str(q).strip()]  # 过滤空项并提取非空假设性问题列表
        # 容错兜底：若模型输出非标准 JSON，则退回原文首句摘要
        if not summary:  # 摘要缺失时的降级保护
            summary = parent.display_text.splitlines()[0][:120].strip()  # 截取原文首行前 120 字作为兜底摘要
        return summary, questions[: self.num_questions]  # 截断至配置的问题上限并返回

    def chunk_with_parents(  # 输出完整父块+多表征代理索引块的主方法
        self,
        doc: ChunkDocument | str,  # 输入文档对象或原始 Markdown 文本
        doc_id: str | None = None,  # 可选文档唯一 ID
        source_name: str | None = None,  # 可选源文件名
        doc_type: str | None = None,  # 可选文档类型
        metadata: dict[str, Any] | None = None,  # 可选业务附加元数据
    ) -> MultiRepResult:  # 返回隔离 DocStore(parents) 与 VectorStore(index_chunks) 的结果对象
        """产出 MultiRepResult(parents, index_chunks)，清晰隔离 DocStore 与 VectorStore。"""
        self._get_llm_fn()  # 确保外部回调、model_client 或懒加载 OmniModelClient 就绪

        normalized = self.normalize_document(  # 统一标准化输入文档
            doc=doc,  # 透传文档输入
            doc_id=doc_id,  # 透传文档 ID
            source_name=source_name,  # 透传源文件名
            doc_type=doc_type,  # 透传文档类型
            metadata=metadata,  # 透传扩展元数据
        )
        if normalized.content_list:  # 携带结构化 IR 时直通 IRRechunker 保留完整坐标与视觉绑定
            parent_splitter: BaseChunker = IRRechunker(  # 使用旗舰 IR 切片器产出带坐标的原文父块
                max_tokens=self.parent_max_tokens,  # 设定父块预算
                inject_hierarchy=True,  # 开启层级与业务标签双前缀
                token_counter=self.token_counter,  # 复用实例 Token 计数器
            )
        else:  # 纯 Markdown 走经典结构感知切分
            parent_splitter = MarkdownHierarchyChunker(  # 用结构感知切片器切分底层原文父块
                max_tokens=self.parent_max_tokens,  # 设定父块预算
                inject_breadcrumb=True,  # 开启父块面包屑路径注入
                token_counter=self.token_counter,  # 复用实例 Token 计数器
            )
        raw_parents = parent_splitter.chunk(normalized)  # 得到全部底层原文父块

        parents: list[Chunk] = []  # 存放写入 DocStore 的原文父块
        index_chunks: list[Chunk] = []  # 存放写入 VectorStore 的摘要与问题代理块

        for p_idx, rp in enumerate(raw_parents):  # 逐个父块调用 LLM 衍生多视角表征
            parent_cid = f"{normalized.doc_id}__mr_parent__{p_idx:04d}"  # 生成确定性多表征父块 ID
            summary, questions = self._generate_representations(rp)  # 生成 1 条摘要 + N 条假设性提问
            sec_path = rp.metadata.section_path or normalized.source_name  # 提取章节路径，缺失时退回源文件名
            rep_ids: list[str] = []  # 记录该父块衍生出的全部代理索引 ID

            # 1. 添加摘要表征切片（chunk_role="summary"）
            sum_cid = f"{normalized.doc_id}__mr_sum__{len(index_chunks):04d}"  # 生成摘要代理块唯一 ID
            rep_ids.append(sum_cid)  # 登记至当前父块代理 ID 列表
            index_chunks.append(  # 将摘要代理块加入待建索列表
                self.build_chunk(  # 构造标准化摘要 Chunk
                    doc=normalized,  # 绑定源文档
                    chunk_index=len(index_chunks),  # 写入索引块顺序下标
                    index_text=f"[摘要 | {normalized.source_name} | {sec_path}] {summary}",  # 拼接带文档与章节前缀的高密度摘要索引文本
                    display_text=summary,  # 展示文本为浓缩摘要本身
                    section_path=sec_path,  # 继承父块章节路径
                    page_num=rp.metadata.page_num,  # 继承父块代表页码
                    page_nums=rp.metadata.page_nums,  # 继承父块完整页码集合
                    md_source_map=rp.metadata.md_source_map,  # 继承父块 Markdown 行号包络
                    pdf_source_map=rp.metadata.pdf_source_map,  # 继承父块 PDF bbox 高亮坐标
                    asset_uris=rp.metadata.asset_uris,  # 继承父块关联视觉资产
                    block_types=["summary"],  # 标记块类型为摘要表征
                    chunk_role="summary",  # 显式标记切片角色为摘要代理
                    parent_id=parent_cid,  # 绑定外键指针指向原文父块
                    window_context=rp.display_text,  # 命中摘要后送给 LLM 的是完整原文父块
                    chunk_id_override=sum_cid,  # 使用确定性摘要 ID
                )
            )

            # 2. 添加假设性问题表征切片（chunk_role="hypothetical_question"）
            for q in questions:  # 为每条假设性用户提问创建独立向量检索代理
                q_cid = f"{normalized.doc_id}__mr_hypq__{len(index_chunks):04d}"  # 生成假设性问题代理唯一 ID
                rep_ids.append(q_cid)  # 登记至当前父块代理 ID 列表
                index_chunks.append(  # 将问题代理块加入待建索列表
                    self.build_chunk(  # 构造标准化假设性问题 Chunk
                        doc=normalized,  # 绑定源文档
                        chunk_index=len(index_chunks),  # 写入索引块顺序下标
                        index_text=f"[常见提问 | {normalized.source_name}] {q}",  # 拼接带文档标识的口语化提问索引文本
                        display_text=q,  # 展示文本为假设性问题本身
                        section_path=sec_path,  # 继承父块章节路径
                        page_num=rp.metadata.page_num,  # 继承父块代表页码
                        page_nums=rp.metadata.page_nums,  # 继承父块完整页码集合
                        md_source_map=rp.metadata.md_source_map,  # 继承父块 Markdown 行号包络
                        pdf_source_map=rp.metadata.pdf_source_map,  # 继承父块 PDF bbox 坐标
                        asset_uris=rp.metadata.asset_uris,  # 继承父块视觉资产
                        block_types=["hypothetical_question"],  # 标记块类型为假设性提问
                        chunk_role="hypothetical_question",  # 显式标记角色为假设性问题代理
                        parent_id=parent_cid,  # 绑定外键指针指向原文父块
                        window_context=rp.display_text,  # 命中问题后直接返回原文父块
                        chunk_id_override=q_cid,  # 使用确定性问题代理 ID
                    )
                )

            parents.append(  # 封装原文父块并反向绑定其衍生代理 ID 列表
                self.build_chunk(  # 构造标准化父 Chunk
                    doc=normalized,  # 绑定源文档
                    chunk_index=p_idx,  # 写入父块序号
                    index_text=rp.index_text,  # 保留原文父块索引文本
                    display_text=rp.display_text,  # 保留原文父块完整正文
                    section_path=sec_path,  # 保留章节路径
                    page_num=rp.metadata.page_num,  # 保留代表页码
                    page_nums=rp.metadata.page_nums,  # 保留完整页码集合
                    md_source_map=rp.metadata.md_source_map,  # 保留 Markdown 行号包络
                    pdf_source_map=rp.metadata.pdf_source_map,  # 保留 PDF bbox 坐标
                    asset_uris=rp.metadata.asset_uris,  # 保留关联视觉资产
                    block_types=rp.metadata.block_types,  # 保留元素类型标签
                    chunk_role="parent",  # 标记角色为原文父块
                    child_ids=rep_ids,  # 反向记录所有指向本父块的摘要/问题代理 ID
                    extra={"representation_count": len(rep_ids)},  # 记录本父块衍生的代理总数
                    chunk_id_override=parent_cid,  # 使用确定性父块 ID
                )
            )

        return MultiRepResult(  # 串联双向链表并封装双存储结果对象返回
            parents=link_chunks_doubly(parents),  # 串联原文父块双向链表
            index_chunks=link_chunks_doubly(index_chunks),  # 串联代理索引块双向链表
        )

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 实现基类抽象接口默认返回代理索引块列表
        return self.chunk_with_parents(doc).index_chunks  # 委托双层生成并提取用于向量库建索的多表征块


@register_chunker("doc_summary")  # 注册 P1 级联 Map-Reduce 文档级摘要切分器（借鉴 ApeRAG SummaryIndexer）
class DocSummaryChunker(BaseChunker):  # 专解跨章节宏观提问的文档级摘要切分器
    """文档级 Map-Reduce 摘要切分器（借鉴 ApeRAG SummaryIndexer）：短文直出摘要、长文先 Map 逐片摘要再 Reduce 全局归约。"""

    strategy_name = "doc_summary"  # 策略唯一注册名
    strategy_family = "hierarchical"  # 归属第四代层次与多表征家族
    description = "借鉴 ApeRAG SummaryIndexer：短文档单次摘要、长文档 Map-Reduce 归约全篇宏观摘要，补齐全局总结类检索盲区"  # 策略简介

    def __init__(  # 初始化文档级摘要切分器超参数
        self,  # 当前切片器实例
        llm_fn: LLMTextFn | None = None,  # 可选外部 LLM 文本生成回调（缺省允许确定性抽提降级）
        short_doc_chars: int = 4000,  # 触发两阶段 Map-Reduce 的字符阈值（对齐 ApeRAG 默认 4000 字符）
        section_max_tokens: int = 380,  # 底层章节切片的最大 Token 预算
        max_map_chunks: int = 12,  # Map 阶段参与归约的最大局部块数（控制长论文 API 成本与延迟）
        allow_extractive_fallback: bool = True,  # 未传 llm_fn 时是否自动启用零成本确定性抽提摘要兜底
        token_counter: TokenCounter | None = None,  # 可选共享 Token 计数器
        model_client: ModelClientProtocol | None = None,  # 可选统一模型客户端
        env_file: str | Path | None = None,  # 当禁止降级且缺回调时懒加载 OmniModelClient 使用的 .env 路径
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化基类与 Token 计数器
        self.model_client = model_client  # 保存可选统一模型客户端
        self._env_file = env_file  # 延迟加载配置路径
        self.llm_fn = resolve_llm_fn(llm_fn, model_client)  # 优先外部回调，其次绑定 model_client.llm_text
        self.short_doc_chars = max(500, short_doc_chars)  # 长短文档分流阈值
        self.section_max_tokens = max(120, section_max_tokens)  # 底层章节粒度上限
        self.max_map_chunks = max(2, max_map_chunks)  # 限制 Map 阶段批数上限以控制延迟与成本
        self.allow_extractive_fallback = allow_extractive_fallback  # 无模型回调时的抽提兜底开关

    @staticmethod  # 离线确定性抽提摘要辅助函数（供无外网或纯本地测试稳定运行）
    def _extractive_summary(text: str, max_chars: int = 240) -> str:  # 提取首段与关键标题行构造确定性摘要
        """零模型成本确定性抽提摘要：优先保留标题与核心首句，保障离线环境也可复现。"""
        lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip() and not ln.strip().startswith("<!--")]  # 过滤空行与注释
        picked: list[str] = []  # 收集提炼出的关键行
        total_len = 0  # 累计字符长度
        for ln in lines:  # 顺序挑选标题与关键首句
            clean_ln = re.sub(r"^#{1,6}\s+", "", ln).strip()  # 去除标题井号更紧凑
            if not clean_ln:  # 跳过空串
                continue  # 继续扫描
            picked.append(clean_ln)  # 收录关键句
            total_len += len(clean_ln)  # 累加长度
            if total_len >= max_chars or len(picked) >= 4:  # 达到目标长度或句数上限即止
                break  # 停止抽取
        return "；".join(picked)[:max_chars].strip()  # 拼接并裁剪至指定最大长度

    def _summarize_text(self, title: str, text: str, mode: str = "single") -> str:  # 统一执行单段摘要或 Reduce 归约
        """调用外部 LLM 生成高信息密度中文摘要；若未提供回调且允许降级，则执行确定性抽提摘要。"""
        if self.llm_fn is None:  # 未注入 LLM 回调分支
            if not self.allow_extractive_fallback:  # 禁止降级时尝试懒加载 OmniModelClient
                self.llm_fn = resolve_llm_fn(None, self.model_client, required=True, env_file=self._env_file)
            else:
                return self._extractive_summary(text, max_chars=280 if mode != "map" else 140)  # 执行确定性抽提摘要

        if mode == "map":  # 长文档 Map 阶段：提炼单个章节的核心事实要点
            sys_prompt = "你是企业知识库文档摘要专家。请用 2~3 句简洁中文（不超过 120 字）提炼该章节的核心结论、关键数据与专有实体，不废话。"
            user_prompt = f"来源文档：{title}\n章节正文：\n{text[:3000]}"  # 截断防超窗
        elif mode == "reduce":  # 长文档 Reduce 阶段：将多份局部摘要归约为全篇宏观总结
            sys_prompt = (
                "你是企业级文档架构师。下面是一份长文档各章节的局部摘要列表。"
                "请将它们去重整合为一段结构清晰的【全篇核心摘要】（150~260 字），覆盖文档主题、核心架构/方法、关键指标结论与适用范围。"
            )
            user_prompt = f"文档名称：{title}\n各章节局部摘要：\n{text[:6000]}"  # 汇总全部 Map 摘要
        else:  # 短文档单次直出模式
            sys_prompt = "你是企业知识库文档摘要专家。请用 150~240 字精炼总结这篇文档的核心目标、关键规则/结论与重要数据，保留所有核心型号/编号。"
            user_prompt = f"文档名称：{title}\n文档全文：\n{text[:4500]}"  # 短文档直接送全文

        out = (self.llm_fn(sys_prompt, user_prompt) or "").strip()  # 调用外部 LLM 生成摘要
        return out or self._extractive_summary(text, max_chars=260)  # 防止空响应的最后防线

    def chunk_with_summary(  # 输出结构化 DocSummaryResult（文档级摘要 + 底层章节切片）
        self,  # 当前切片器实例
        doc: ChunkDocument | str,  # 输入文档对象或原始文本
        doc_id: str | None = None,  # 可选文档 ID
        source_name: str | None = None,  # 可选源文件名
        doc_type: str | None = None,  # 可选格式类型
        metadata: dict[str, Any] | None = None,  # 可选扩展元数据
        labels: dict[str, str] | None = None,  # 可选业务标签
    ) -> DocSummaryResult:  # 返回封装 doc_summary、section_chunks 与 map_summaries 的结构化对象
        """执行短文直出或长文 Map-Reduce 摘要，同时返回文档级宏观摘要块与底层 IR 章节切片。"""
        normalized = self.normalize_document(  # 统一标准化输入文档并吸收业务标签
            doc=doc,  # 透传输入
            doc_id=doc_id,  # 透传文档 ID
            source_name=source_name,  # 透传源文件名
            doc_type=doc_type,  # 透传格式类型
            metadata=metadata,  # 透传业务元数据
            labels=labels,  # 透传业务标签
        )

        # 使用 IRRechunker 切分底层标准章节块（默认跳过参考文献与目录，避免污染宏观摘要）
        section_splitter = IRRechunker(  # 实例化旗舰 IR 切片器作为底层章节供给源
            max_tokens=self.section_max_tokens,  # 章节摘要底块粒度
            inject_hierarchy=True,  # 保留双前缀
            reference_mode="skip",  # 文档摘要阶段不把参考文献纳入总结
            toc_mode="skip",  # 文档摘要阶段不把目录纳入总结
            token_counter=self.token_counter,  # 共享计数器
        )
        section_chunks = section_splitter.chunk(normalized)  # 切出底层主体章节切片
        _, raw_body, _ = parse_governed_markdown(normalized.content)  # 提取纯净正文估算文档规模
        clean_body = strip_rag_comments(raw_body)  # 剥离治理注释

        map_summaries: list[str] = []  # 保存 Map 阶段中间局部摘要
        used_map_reduce = len(clean_body) > self.short_doc_chars and len(section_chunks) > 1  # 超过字符阈值且含多章节时启用 Map-Reduce

        if not used_map_reduce:  # 分支 A：短文档直接一次生成全篇摘要
            final_summary = self._summarize_text(normalized.source_name, clean_body, mode="single")  # 单次摘要生成
        else:  # 分支 B：长文档执行两阶段 Map-Reduce 归约
            # 若章节数过多则按均匀步长合并分组至 max_map_chunks 组，控制总调用数与耗时
            if len(section_chunks) <= self.max_map_chunks:  # 章节数在预算内逐章 Map
                map_groups = [[c] for c in section_chunks]  # 每章单独 Map
            else:  # 超出上限时等分合并章节批
                step = (len(section_chunks) + self.max_map_chunks - 1) // self.max_map_chunks  # 计算向上取整分组步长
                map_groups = [section_chunks[i : i + step] for i in range(0, len(section_chunks), step)]  # 分批归组

            for g_idx, grp in enumerate(map_groups, start=1):  # Map 阶段：逐批提炼局部章节摘要
                sec_title = grp[0].metadata.section_path or f"Part {g_idx}"  # 提取当前批次代表章节名
                grp_text = "\n\n".join(c.display_text for c in grp)  # 拼接批内正文
                part_sum = self._summarize_text(f"{normalized.source_name} / {sec_title}", grp_text, mode="map")  # 生成局部摘要
                map_summaries.append(f"[{sec_title}] {part_sum}")  # 附带章节路径记录局部摘要

            # Reduce 阶段：归约全部局部摘要产出全篇宏观总结
            final_summary = self._summarize_text(normalized.source_name, "\n".join(map_summaries), mode="reduce")  # 汇总归约全篇摘要

        # 汇总底层切片的页码、行号包络与代表 PDF 坐标
        all_pages = sorted({pg for c in section_chunks for pg in c.metadata.page_nums})  # 全篇跨页集合
        all_md_map = merge_md_source_maps([c.metadata.md_source_map for c in section_chunks])  # 全篇 Markdown 行区间包络
        first_pdf_map = merge_pdf_source_maps([c.metadata.pdf_source_map for c in section_chunks[:2]])  # 取首页/前两块坐标作为文档级定位锚点
        prefix = format_metadata_prefix(normalized.source_name, "文档全局摘要 (Document Summary)", labels=normalized.labels, style="aperag")  # 构造双前缀
        summary_cid = f"{normalized.doc_id}__doc_summary__0000"  # 确定性文档级摘要主键

        doc_summary_chunk = self.build_chunk(  # 封装文档级宏观摘要 Chunk
            doc=normalized,  # 关联源文档
            chunk_index=0,  # 置为 0 号宏观摘要块
            index_text=f"{prefix}\n[文档全局摘要] {final_summary}",  # 含双前缀的高召回宏观摘要文本
            display_text=final_summary,  # 干净的全篇宏观摘要正文
            section_path="文档全局摘要 (Document Summary)",  # 显式标明为宏观摘要视角
            page_num=all_pages[0] if all_pages else 1,  # 代表起始页
            page_nums=all_pages,  # 覆盖页码集合
            md_source_map=all_md_map,  # 全篇行区间包络
            pdf_source_map=first_pdf_map,  # 文档起始页定位框
            block_types=["doc_summary"],  # 标记为文档级摘要块
            chunk_role="doc_summary",  # 显式标记为 doc_summary 角色
            child_ids=[c.chunk_id for c in section_chunks],  # 反向关联底层全部章节切片 ID
            extra={  # 附带 Map-Reduce 过程诊断元数据
                "used_map_reduce": used_map_reduce,  # 是否触发了两阶段 Map-Reduce
                "map_stage_count": len(map_summaries),  # Map 阶段分组数量
                "source_char_count": len(clean_body),  # 源文档纯净总字符数
                "extractive_fallback": self.llm_fn is None,  # 是否使用了离线确定性抽提模式
            },
            chunk_id_override=summary_cid,  # 使用确定性摘要主键
        )

        return DocSummaryResult(  # 返回完整双层摘要结果对象
            doc_summary=doc_summary_chunk,  # 全局宏观摘要块
            section_chunks=section_chunks,  # 底层主体章节切片
            map_summaries=map_summaries,  # Map 阶段局部摘要清单
            used_map_reduce=used_map_reduce,  # 是否走 Map-Reduce
        )

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 实现标准 BaseChunker 接口：返回 [doc_summary] + section_chunks
        """标准接口返回 [文档全局摘要块] + 底层章节切片，同时满足宏观问答与细粒度检索需求。"""
        res = self.chunk_with_summary(doc)  # 执行文档级摘要与底层章节切分
        return [res.doc_summary] + res.section_chunks  # 将全局摘要置顶并拼入底层章节切片返回
