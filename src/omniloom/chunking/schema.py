# ==============================================================================
# omniloom/chunking/schema.py
# 定义 SDK 统一的 IR 结构块、输入文档、双向 SourceMap 元数据、切片实体、
# 多层/多索引结果、块级异构路由策略配方、文档画像、双层基准选型报告、
# 入库包、检索命中项及自动化质检报告数据契约（v0.4.0）
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法与前向引用

import hashlib  # 为无 doc_id 的文件输入生成稳定确定性内容哈希
import json  # 加载 OmniLoom Governance或 MinerU 导出的 .content_list.json 结构化 IR
from pathlib import Path  # 跨平台文件路径定位与伴生 JSON 自动探测
from typing import Any  # 通用扩展字典类型标注

from pydantic import AliasChoices, BaseModel, ConfigDict, Field  # 使用 Pydantic v2 保障生产级强类型校验与字段别名映射


class ContentBlock(BaseModel):  # 定义对齐 OmniLoom Governance content_list.json 与 MinerU V2 的结构化内容块 IR
    """对齐 OmniLoom Governance content_list.json 与 MinerU V2 的统一结构化内容块中间表示（IR）。"""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")  # 允许按字段名或别名反序列化，并忽略未知冗余键

    block_id: str = Field(default="", description="全局唯一内容块编号（如 p01_table_01）")  # 唯一块主键，用于精确溯源与去重
    block_type: str = Field(  # 块语义类型（兼容 OmniLoom Governance 与 MinerU JSON 中的键名 type）
        default="text",  # 缺失时默认按普通文本块处理
        validation_alias=AliasChoices("block_type", "type"),  # 同时接受 block_type 与 type 两种键名
        description="块语义类型：heading/text/paragraph/table/image/chart/vector_figure/formula/code/list/reference_list/index/page_header/page_footer/page_number/page_footnote",
    )
    text: str = Field(default="", description="规范化后的 Markdown 或 HTML 正文内容")  # 块主体文本内容
    page_num: int | None = Field(default=None, description="1-based 逻辑页码、幻灯片号或工作表序号")  # 面向人类阅读的 1-based 页码
    page_idx: int | None = Field(default=None, description="0-based 页索引（对齐 MinerU/ApeRAG 约定）")  # 面向 PDF 渲染器的 0-based 页索引
    bbox: list[float] = Field(default_factory=list, description="页面物理坐标 [x0, y0, x1, y1]")  # 单块物理外接矩形框
    section_path: str = Field(default="", description="所属标题层级面包屑路径")  # OmniLoom 治理阶段回填的章节路径
    heading_level: int = Field(default=0, ge=0, le=6, description="标题级别（1..6，非标题块为 0）")  # ATX 标题层级深度
    md_source_map: list[int] = Field(default_factory=list, description="在同构 Markdown 中的起止行号 [start, end]")  # 双向定位之 Markdown 行号区间
    pdf_source_map: list[dict[str, Any]] = Field(  # 双向定位之多页 PDF 物理坐标映射列表
        default_factory=list,  # 默认为空列表
        description="溯源回原始 PDF 的多页坐标列表 [{page_idx, bbox}, ...]",
    )
    img_path: str | None = Field(default=None, description="关联裁剪图片或图表的相对路径")  # 相对资源目录的图片路径
    asset_uri: str | None = Field(default=None, description="内容寻址资产逻辑 URI（asset://<md5>?mime_type=...）")  # ApeRAG 风格内容寻址视觉资产 URI
    md_nesting: int = Field(default=0, ge=0, description="Markdown 块级嵌套深度（如引用块/嵌套列表内部 > 0）")  # 嵌套深度防护标记（防止引用块内标题破坏大纲）
    metadata: dict[str, Any] = Field(default_factory=dict, description="块级扩展元数据（如 table_json/vlm_description/table_type）")  # 承载 VLM 摘要与表格结构信息


class ChunkDocument(BaseModel):  # 定义切片管线的标准输入文档模型（支持纯文本 + OmniLoom Governance同构 MD + content_list IR）
    """进入切片引擎的标准输入文档对象（兼容纯文本、OmniLoom 同构治理 Markdown、content_list.json 与源代码）。"""

    doc_id: str = Field(..., description="文档唯一标识（如 SHA-256 前 16 位或业务主键）")  # 必填文档主键，用于血缘追溯、幂等覆盖与 chunk_id 拼装
    content: str = Field(..., description="文档原始正文内容（可包含 YAML Frontmatter 或源码）")  # 必填文档正文内容
    source_name: str = Field(default="untitled.md", description="原始文件名或路径标识")  # 来源文件名，默认占位 untitled.md
    doc_type: str = Field(default="md", description="文档格式类型，如 md / pdf / py / docx / pptx / html / xml")  # 格式类型标识，供路由与元数据透传
    metadata: dict[str, Any] = Field(  # 附加业务元数据字段，承载部门、权限、版本等扩展信息
        default_factory=dict,  # 默认使用空字典工厂，避免可变默认值共享污染
        description="附加业务元数据（部门、密级、版本标签、解析统计等）",
    )
    labels: dict[str, str] = Field(  # 面向 ApeRAG 风格 `> Labels: key=value` 前缀注入与向量库过滤的结构化业务标签
        default_factory=dict,  # 默认初始化为空标签字典
        description="结构化业务标签（如 dept/version/product/security），用于索引前缀注入与元数据过滤",
    )
    content_list: list[ContentBlock] = Field(  # 可选的结构化 IR 内容块列表（直接承接 OmniLoom Governance或 MinerU 产物）
        default_factory=list,  # 未提供时为空，由切片器按 Markdown 自动解析
        description="可选的 OmniLoom Governance / MinerU 结构化 content_list 块流，提供精确坐标与块类型语义",
    )

    @classmethod  # 提供面向本地文件的开箱即用类工厂入口，自动配对伴生 content_list.json
    def from_file(  # 从本地治理 Markdown 或 content_list.json 文件构造标准 ChunkDocument
        cls,  # 当前类本身
        path: str | Path,  # 目标 .md 或 .content_list.json 文件路径
        auto_load_content_list: bool = True,  # 读取 .md 时是否自动探测同目录同名 .content_list.json
        content_list_path: str | Path | None = None,  # 可选显式指定伴生 .content_list.json 路径
        doc_id: str | None = None,  # 可选显式覆盖文档 ID
        labels: dict[str, str] | None = None,  # 可选显式注入的业务标签字典
    ) -> ChunkDocument:  # 返回自动融合正文、Frontmatter 与结构化 IR 的文档对象
        """从 OmniLoom 同构治理 Markdown（或直接从 .content_list.json）加载文档，并自动配对伴生结构化 IR。"""
        target = Path(path)  # 将字符串或 Path 统一转为 Path 对象
        if not target.is_file():  # 校验目标文件确实存在
            raise FileNotFoundError(f"输入文档不存在: {target}")  # 文件缺失时立即抛出标准异常

        loaded_blocks: list[ContentBlock] = []  # 初始化结构化块列表缓存
        cl_meta: dict[str, Any] = {}  # 初始化伴生 JSON 顶层元数据字典
        raw_content = ""  # 初始化原始 Markdown 正文字符串
        inferred_source = target.name  # 默认使用当前文件名作为来源名
        inferred_type = target.suffix.lstrip(".").lower() or "md"  # 从扩展名推断初始文档格式

        if target.name.endswith(".content_list.json") or target.suffix.lower() == ".json":  # 分支 A：直接传入结构化 content_list.json
            payload = json.loads(target.read_text(encoding="utf-8"))  # 读取并反序列化 JSON 文件
            raw_blocks = payload.get("blocks", payload) if isinstance(payload, dict) else payload  # 兼容字典包裹与纯列表两种结构
            if isinstance(payload, dict):  # 顶层为字典时提取文档级血缘元数据
                cl_meta = {k: v for k, v in payload.items() if k != "blocks"}  # 保留除 blocks 外的全部文档元信息
                inferred_source = str(payload.get("file_name") or inferred_source)  # 优先继承原始源文件名
                inferred_type = str(payload.get("doc_type") or inferred_type)  # 优先继承真实源格式类型
            loaded_blocks = [ContentBlock.model_validate(b) for b in (raw_blocks or []) if isinstance(b, dict)]  # 逐块校验转换为强类型 ContentBlock
            sibling_md = target.with_name(target.name.replace(".content_list.json", ".md"))  # 探测同目录对应的同构 Markdown 文件
            if sibling_md.is_file():  # 若存在伴生 Markdown 则读入完整正文
                raw_content = sibling_md.read_text(encoding="utf-8")  # 读取完整同构 Markdown 正文
            else:  # 若仅有 JSON 则按块文本顺次拼接兜底正文
                raw_content = "\n\n".join(b.text for b in loaded_blocks if b.text.strip())  # 由 IR 块文本拼装等价 Markdown 正文
        else:  # 分支 B：常规入口，传入同构 Markdown 或源代码文件
            raw_content = target.read_text(encoding="utf-8")  # 以 UTF-8 编码读入完整文件内容
            # 提前解析 Markdown 顶部 YAML Frontmatter 中的 doc_id / file_name / doc_type（对齐 OmniLoom 同构治理规范）
            if raw_content.startswith("---"):  # 检测可能存在的 YAML Frontmatter 块
                try:  # 容错解析 Frontmatter
                    import re as _re  # 局部导入正则匹配 Frontmatter 边界

                    import yaml as _yaml  # 局部导入 PyYAML 解析头部元数据

                    m_fm = _re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?", raw_content, flags=_re.DOTALL)  # 提取首段 YAML 块
                    if m_fm:  # 成功命中 YAML Frontmatter
                        fm_obj = _yaml.safe_load(m_fm.group(1)) or {}  # 反序列化元数据字典
                        if isinstance(fm_obj, dict):  # 合法字典时优先补齐元数据
                            if fm_obj.get("doc_id") and not cl_meta.get("doc_id"):  # 继承 Frontmatter 声明的 doc_id
                                cl_meta["doc_id"] = str(fm_obj["doc_id"]).strip()  # 保留规范业务文档 ID
                            if fm_obj.get("file_name"):  # 继承 Frontmatter 声明的源文件名
                                inferred_source = str(fm_obj["file_name"]).strip()  # 更新来源名
                            if fm_obj.get("doc_type"):  # 继承 Frontmatter 声明的文档格式
                                inferred_type = str(fm_obj["doc_type"]).strip()  # 更新格式类型
                except Exception:  # YAML 语法异常时静默兜底
                    pass  # 交由下游容错处理
            cl_candidate = Path(content_list_path) if content_list_path else target.with_suffix(".content_list.json")  # 优先使用显式路径，否则探测同名伴生 JSON
            if auto_load_content_list and cl_candidate.is_file():  # 若探测到伴生 content_list.json 则自动加载
                payload = json.loads(cl_candidate.read_text(encoding="utf-8"))  # 反序列化伴生结构化 IR 文件
                raw_blocks = payload.get("blocks", payload) if isinstance(payload, dict) else payload  # 提取块列表
                if isinstance(payload, dict):  # 提取伴生 JSON 顶层血缘元数据
                    cl_meta = {k: v for k, v in payload.items() if k != "blocks"}  # 记录 parser_version 等治理元数据
                    if payload.get("file_name"):  # 伴生 JSON 记录原始文件名时优先回填
                        inferred_source = str(payload["file_name"])  # 保留原始文件名便于前端展示
                    if payload.get("doc_type"):  # 伴生 JSON 记录真实格式时优先回填
                        inferred_type = str(payload["doc_type"])  # 保留原始文档格式
                loaded_blocks = [ContentBlock.model_validate(b) for b in (raw_blocks or []) if isinstance(b, dict)]  # 校验并加载全部 IR 块

        final_doc_id = (  # 确定最终 doc_id：显式参数 > content_list 顶层 doc_id > 内容 SHA-256 前 16 位
            doc_id
            or (str(cl_meta["doc_id"]) if cl_meta.get("doc_id") else None)
            or hashlib.sha256(raw_content.encode("utf-8")).hexdigest()[:16]
        )
        merged_meta = dict(cl_meta)  # 以伴生元数据为底稿构建文档元数据字典
        merged_meta["source_file_path"] = str(target)  # 记录加载路径便于排查审计
        merged_labels = {str(k): str(v) for k, v in (labels or {}).items() if str(k).strip() and str(v).strip()}  # 规整外部显式传入的业务标签
        return cls(  # 返回标准化输入文档实例
            doc_id=final_doc_id,  # 写入确定性文档 ID
            content=raw_content,  # 写入完整文档正文
            source_name=inferred_source,  # 写入原始文件名
            doc_type=inferred_type,  # 写入文档格式类型
            metadata=merged_meta,  # 写入聚合元数据
            labels=merged_labels,  # 写入显式业务标签（其余将在 normalize_document 中从 Frontmatter 自动补充）
            content_list=loaded_blocks,  # 挂载伴生结构化 IR 块流
        )


class ChunkMetadata(BaseModel):  # 定义单个切片的结构化血缘、双向坐标溯源与上下文元数据模型
    """单个切片的结构化血缘、双向 SourceMap 溯源、业务标签与上下文元数据。"""

    doc_id: str = Field(..., description="所属文档唯一 ID")  # 关联上游源文档唯一标识
    source_name: str = Field(default="untitled.md", description="原始文档名称")  # 记录来源文件名用于引用展示
    doc_type: str = Field(default="md", description="来源格式类型")  # 透传源文档格式类型
    strategy: str = Field(..., description="产出该切片的策略注册名")  # 记录产出本切片的策略名称，便于 A/B 评估
    chunk_index: int = Field(..., ge=0, description="在当前文档中的顺序编号（从 0 开始）")  # 非负顺序下标，保证文档内有序排列
    section_path: str = Field(default="", description="标题层级或代码作用域面包屑路径")  # 记录如 H1 > H2 或 类.方法 的层级定位路径
    page_num: int | None = Field(default=None, description="来源代表页码或幻灯片编号（若有）")  # 首个有效页码，兼容旧版接口
    page_nums: list[int] = Field(default_factory=list, description="本切片跨越的全部有序去重页码列表")  # 跨页合并时保留完整页码集合
    md_source_map: list[int] | None = Field(  # 同构 Markdown 行号包络区间 [start_line, end_line]
        default=None,  # 纯文本无行号映射时为 None
        description="在同构 Markdown 中的合并行号区间 [start_line, end_line]（对齐 ApeRAG）",
    )
    pdf_source_map: list[dict[str, Any]] = Field(  # PDF 多页物理坐标框并集列表（前端高亮核心数据）
        default_factory=list,  # 非版面型文档默认为空列表
        description="合并后的多页 PDF 物理坐标框并集 [{page_idx, bbox}, ...]（对齐 ApeRAG/MinerU）",
    )
    asset_uris: list[str] = Field(  # 本切片关联的内容寻址视觉资产逻辑 URI 或相对图片路径集合
        default_factory=list,  # 纯文本切片为空列表
        description="关联的内容寻址图片/图表资产 URI 列表（供多模态索引与前端渲染）",
    )
    labels: dict[str, str] = Field(  # 透传至向量库 Payload 供租户/版本/密级过滤的业务标签
        default_factory=dict,  # 默认为空字典
        description="结构化业务标签键值映射（如 dept/version/security）",
    )
    block_types: list[str] = Field(  # 切片内包含的语义块类型标签列表
        default_factory=list,  # 默认初始化为空列表
        description="切片包含的块类型标签，如 paragraph / table / visual_compound / code / formula / proposition",
    )
    chunk_role: str = Field(  # 标识切片在层次、代理或降噪隔离架构中的角色定位
        default="standard",  # 默认为普通标准切片角色
        description="切片角色：standard / parent / child / sentence / summary / doc_summary / hypothetical_question / proposition / contextual / reference / toc",
    )
    parent_id: str | None = Field(default=None, description="父块 chunk_id（用于 Small-to-Big 或多表征回查）")  # 指向所属父块 ID，支撑检索后回查大上下文
    child_ids: list[str] = Field(default_factory=list, description="下属子块 chunk_id 列表")  # 记录父块关联的全部子块或代理索引块 ID
    prev_chunk_id: str | None = Field(default=None, description="双向链表前驱切片 ID")  # 指向同文档前一个相邻切片，支撑上下文邻域扩展
    next_chunk_id: str | None = Field(default=None, description="双向链表后继切片 ID")  # 指向同文档后一个相邻切片，支撑顺序拼装阅读
    window_context: str | None = Field(  # 可选扩展上下文文本字段
        default=None,  # 默认不挂载扩展上下文
        description="句子窗口策略或父子策略挂载的扩展生成上下文",
    )
    context_prefix: str | None = Field(  # 可选全局语境前置导语字段
        default=None,  # 默认为空，仅 Contextual Retrieval 策略填充
        description="Contextual Retrieval 由 LLM 生成的前置语境导语",
    )
    extra: dict[str, Any] = Field(  # 策略专属扩展元数据容器
        default_factory=dict,  # 默认使用独立空字典实例
        description="策略专属扩展字段（如 table_header_repeated、table_complexity、ast_backend、cache_hit_tokens 等）",
    )


class Chunk(BaseModel):  # 定义企业级 RAG 切片标准实体模型
    """企业级 RAG 切片标准实体：严格解耦检索索引文本（index_text）与原文展示文本（display_text）。"""

    chunk_id: str = Field(..., description="全局唯一切片 ID")  # 全局唯一主键，供向量库与文档库跨库对齐
    index_text: str = Field(  # 面向检索引擎建索的文本字段
        ...,  # 必填字段，不允许缺省
        description="送入 Embedding / BM25 建索的文本（可含层级/标签前缀或上下文导语，严禁含治理注释）",
    )
    display_text: str = Field(  # 面向终端展示与 LLM 默认生成的干净正文
        ...,  # 必填字段，与 index_text 解耦
        description="返回给 LLM 生成或前端引用溯源的干净正文（可为原文或窗口/父块内容）",
    )
    token_count: int = Field(..., ge=0, description="index_text 的 Token 数")  # 索引文本的非负 Token 计数，用于上下文窗口预算核算
    char_count: int = Field(..., ge=0, description="index_text 的总字符数")  # 索引文本总字符数，便于粗粒度长度监控
    non_ws_chars: int = Field(..., ge=0, description="剔除空白后的有效字符数（cAST 预算度量）")  # 剔除空白后的实质信息量，规避缩进干扰
    metadata: ChunkMetadata = Field(..., description="结构化血缘、双向坐标、层级与链表元数据")  # 嵌套绑定强类型切片元数据对象

    def generation_text(self) -> str:  # 提取最适合送入 LLM 生成阶段的上下文文本
        """获取送入生成模型（LLM）的最佳上下文：优先使用扩展窗口上下文，否则回退 display_text。"""
        if self.metadata.window_context:  # 若元数据挂载了句子窗口或父块扩展上下文则优先采用
            return self.metadata.window_context  # 句子窗口/父子策略直接提供富上下文
        return self.display_text  # 标准策略直接返回干净正文


class ParentChildResult(BaseModel):  # 定义父子双层切片（Small-to-Big）的输出容器
    """父子双层切片（Small-to-Big）的标准双集合输出结构。"""

    parents: list[Chunk] = Field(default_factory=list, description="面向 LLM 生成的大粒度父块列表")  # 存入 DocStore 供生成阶段回查的完整父块
    children: list[Chunk] = Field(default_factory=list, description="面向向量库检索的小粒度子块列表")  # 存入 VectorStore 提升召回精准度的细粒度子块

    def parent_map(self) -> dict[str, Chunk]:  # 构建按父块 ID 快速定位父块实体的哈希索引
        """构造 parent_id -> Parent Chunk 的 O(1) 回查字典。"""
        return {p.chunk_id: p for p in self.parents}  # 以 chunk_id 为键生成 O(1) 查询字典


class MultiRepResult(BaseModel):  # 定义多表征索引策略的双集合输出容器
    """多表征索引（摘要 + 假设性问题 -> 原文父块）的标准输出结构。"""

    parents: list[Chunk] = Field(default_factory=list, description="原始文档父块列表（存入 DocStore）")  # 保留原始完整正文用于最终回答生成
    index_chunks: list[Chunk] = Field(  # 存放多视角检索代理切片的列表
        default_factory=list,  # 默认初始化为空列表
        description="用于向量检索的摘要与假设性问题切片列表（存入 VectorStore）",
    )

    def parent_map(self) -> dict[str, Chunk]:  # 构建父块 ID 到原文父块实体的映射表
        """构造 parent_id -> 原文父块的映射字典。"""
        return {p.chunk_id: p for p in self.parents}  # 遍历父块列表生成 O(1) 映射字典


class DocSummaryResult(BaseModel):  # 定义 Map-Reduce 文档级摘要切分器的双层输出容器（借鉴 ApeRAG SummaryIndexer）
    """Map-Reduce 文档级摘要结果：包含全局宏观摘要块与底层章节基础切片。"""

    doc_summary: Chunk = Field(..., description="经单次摘要或 Map-Reduce 归约生成的全篇宏观摘要切片")  # 专供“整篇报告核心结论是什么”等宏观问题检索
    section_chunks: list[Chunk] = Field(default_factory=list, description="支撑摘要生成的底层章节/结构切片")  # 底层细粒度切片集合
    map_summaries: list[str] = Field(default_factory=list, description="Map 阶段产出的逐片局部摘要清单")  # 记录中间 Map 阶段产物便于审计
    used_map_reduce: bool = Field(default=False, description="是否触发长文档两阶段 Map-Reduce 流程")  # 区分短文档直出与长文档 Map-Reduce


class ValidationReport(BaseModel):  # 定义切片自动化结构质量门禁的量化报告模型
    """切片上线前自动化结构质检报告（含围栏、公式、表头、注释、链表、孤儿标题与图文绑定诊断）。"""

    passed: bool = Field(..., description="是否全部通过生产质检门禁")  # 布尔总开关：仅当所有阻断性异常计数均为 0 时为 True
    total_chunks: int = Field(..., ge=0, description="受检切片总数")  # 本次参与质量扫描的切片总条数
    empty_chunks: int = Field(default=0, description="空白或极短异常切片数")  # 有效非空白字符不足阈值的废片计数
    unbalanced_code_fences: int = Field(default=0, description="围栏代码块 ``` 未成对闭合的切片数")  # 代码块被拦腰截断的切片计数
    unbalanced_math_blocks: int = Field(default=0, description="块级公式 $$ 未成对闭合的切片数")  # LaTeX 块级公式未闭合的切片计数
    leaked_rag_comments: int = Field(default=0, description="泄露原始 <!-- rag:* --> 治理注释的切片数")  # 索引文本中残留内部治理锚点的切片计数
    broken_links: int = Field(default=0, description="prev/next/parent 指针悬空断链数量")  # 前驱、后继或父块 ID 指向不存在切片的断链计数
    broken_table_headers: int = Field(default=0, description="包含表格数据行但丢失表头分隔线的切片数")  # 表格被切碎导致缺失表头的无头残表计数
    orphan_headings: int = Field(default=0, description="仅包含标题而缺失正文的孤儿标题切片数")  # 借鉴 ApeRAG：统计并拦截空壳孤儿标题废片
    broken_visual_bindings: int = Field(default=0, description="图片链接与 VLM 视觉摘要被拆散的孤立视觉片段数")  # 借鉴 MinerU：监测图文与视觉摘要是否被切散
    min_tokens: int = Field(default=0, description="最小切片 Token 数")  # 切片长度分布下界，用于发现碎片切片
    p50_tokens: float = Field(default=0.0, description="切片 Token 数中位数（P50）")  # 典型切片长度中位值，反映主体粒度
    p90_tokens: float = Field(default=0.0, description="切片 Token 数 P90 分位")  # 90 分位切片长度，用于监控长尾超预算风险
    max_tokens: int = Field(default=0, description="最大切片 Token 数")  # 切片长度分布上界，用于校验是否超过 Embedding 上限
    issues: list[str] = Field(default_factory=list, description="具体的告警或失败明细列表")  # 逐条记录缺陷切片 ID 与原因，便于 CI 快速定位修复


class IngestionBundle(BaseModel):  # 定义任意策略切分完成后的统一标准化入库包（桥接切片与多存储落盘）
    """统一入库数据包：把任意单层、父子、多表征或文档摘要策略规整为 VectorStore + DocStore 写入契约。"""

    doc_id: str = Field(..., description="来源文档唯一标识")  # 供向量库与文档库按 doc_id 执行幂等删除重插
    source_name: str = Field(..., description="来源文件名")  # 原始文档名称
    strategy: str = Field(..., description="执行本次切分的策略注册名")  # 策略名称记录
    vector_chunks: list[Chunk] = Field(default_factory=list, description="待编码向量化并写入 VectorStore 的索引切片")  # 进入向量库的切片列表
    docstore_parents: list[Chunk] = Field(default_factory=list, description="待写入持久化 DocStore 的父块或原文块")  # 进入 SQLite DocStore 的父块列表
    doc_summary_chunk: Chunk | None = Field(default=None, description="可选的文档级宏观摘要切片")  # 文档级摘要切片
    vision_assets: list[dict[str, Any]] = Field(default_factory=list, description="旁路提取的视觉资产清单（对接 多模态检索多模态）")  # 图片/图表内容寻址清单
    use_late_vectors: bool = Field(default=False, description="是否需要调用 LateChunkingApproximator.encode_late_vectors 编码")  # 标记是否走 Late Chunking 特殊编码路径
    skipped_noise_blocks: int = Field(default=0, description="切前自动过滤的页眉/页脚/页码等噪声块数")  # 降噪过滤统计
    isolated_aux_chunks: int = Field(default=0, description="隔离标注为 reference/toc 角色的辅助切片数")  # 参考文献与目录隔离统计
    validation: ValidationReport = Field(..., description="入库前自动化结构质检门禁报告")  # 强制附带质检报告


class SearchHit(BaseModel):  # 定义持久化检索返回的标准化命中结果（含自动父块回查与 PDF bbox 溯源）
    """端到端知识库检索命中对象：自动完成 Small-to-Big 父块回查并保留双向 SourceMap 溯源坐标。"""

    rank: int = Field(..., ge=1, description="检索相关性排序名次（从 1 开始）")  # 1-based 排序名次
    chunk_id: str = Field(..., description="命中的索引切片 ID")  # 向量库命中的主键
    score: float = Field(..., description="相似度得分（越高越相关）")  # 归一化余弦相似度得分
    doc_id: str = Field(..., description="所属文档唯一 ID")  # 来源文档主键
    source_name: str = Field(default="", description="原始文件名")  # 来源文档名
    strategy: str = Field(default="", description="建索使用的切片策略名")  # 建索策略标识
    chunk_role: str = Field(default="standard", description="命中的切片角色")  # 如 standard / child / summary / doc_summary
    section_path: str = Field(default="", description="章节层级面包屑路径")  # 所属章节路径
    page_num: int | None = Field(default=None, description="代表来源页码")  # 首页页码
    page_nums: list[int] = Field(default_factory=list, description="命中的全部页码集合")  # 跨页集合
    md_source_map: list[int] | None = Field(default=None, description="同构 Markdown 精确行号区间 [start, end]")  # Markdown 溯源行区间
    pdf_source_map: list[dict[str, Any]] = Field(default_factory=list, description="PDF 物理高亮坐标框列表 [{page_idx, bbox}]")  # 前端高亮坐标
    asset_uris: list[str] = Field(default_factory=list, description="关联图片/图表资产 URI 列表")  # 关联视觉资产
    labels: dict[str, str] = Field(default_factory=dict, description="业务元数据标签")  # 业务过滤标签
    parent_id: str | None = Field(default=None, description="若已回查父块，记录对应父块 chunk_id")  # 父块主键
    resolved_from_docstore: bool = Field(default=False, description="generation_text 是否来自 DocStore 父块回查")  # 标识是否成功触发 Small-to-Big 回查
    matched_text: str = Field(..., description="向量库实际命中的索引文本（index_text）")  # 建索检索文本
    display_text: str = Field(..., description="切片自身干净展示正文")  # 当前切片展示正文
    generation_text: str = Field(..., description="最终送入 LLM 生成回答的完整上下文（自动回查父块/窗口）")  # 最终生成上下文


class MultiIndexResult(BaseModel):  # 定义 P2 多索引异构切分路由编排器的统一输出（对齐 ApeRAG 四通道索引）
    """同一份治理 IR 一次编排产出的四通道多索引切片视图（Vector/BM25 对齐 + GraphRAG 大窗 + 摘要 + 视觉旁路）。"""

    doc_id: str = Field(..., description="源文档唯一 ID")  # 文档主键
    source_name: str = Field(..., description="源文件名")  # 源文档名
    vector_bm25_chunks: list[Chunk] = Field(default_factory=list, description="Vector 与 BM25/ES 1:1 共享的 IRRechunker 精细切片")  # 混合检索对齐切片
    graph_chunks: list[Chunk] = Field(default_factory=list, description="面向 GraphRAG 实体关系抽取的 1024-Token 大窗口切片")  # 图谱构建大窗切片
    doc_summary_chunk: Chunk | None = Field(default=None, description="面向宏观跨章提问的 Map-Reduce 文档级摘要切片")  # 文档级摘要通道
    vision_assets: list[dict[str, Any]] = Field(default_factory=list, description="面向 多模态检索索引的去重视觉资产旁路记录")  # 视觉资产旁路通道


class BlockRoutingPolicy(BaseModel):  # Layer 1：定义单篇混排文档内部按 Block 模态分发子策略的可插拔配置
    """单文档块级异构路由策略表：针对正文、代码、表格、公式与视觉五类 Block 分别声明处理内核。"""

    text_strategy: str = Field(  # 正文段落超预算时的切分内核
        default="recursive_char",  # 默认 11 级引号感知 + 二分重叠切分
        description="超长正文块切分策略：recursive_char | semantic | sentence_window",
    )
    code_strategy: str = Field(  # 围栏代码块路由策略
        default="auto_cascade",  # 默认三级确定性级联：atomic_keep -> ast_code -> code_fallback
        description="代码块切分策略：auto_cascade | ast_code | code_fallback | atomic_keep",
    )
    code_max_tokens: int | None = Field(  # 代码块独立预算上限（为 None 时复用文档级 max_tokens）
        default=None,  # 默认与 max_tokens 对齐
        description="代码块独立 Token 上限（为空时复用配方主 max_tokens）",
    )
    table_strategy: str = Field(  # 表格块路由策略
        default="auto_complexity",  # 默认按 MinerU 复杂度分级：复杂 HTML 整表保护，简单 GFM 重贴表头
        description="表格块处理策略：auto_complexity | header_repeat | row_kv | atomic_keep",
    )
    formula_strategy: str = Field(  # 数学公式块路由策略
        default="bind_and_split",  # 默认先绑定紧邻变量解释段，超长多步推导按 \\ 安全拆分重包 $$
        description="数学公式块处理策略：bind_and_split | bind_context | atomic_keep",
    )
    visual_strategy: str = Field(  # 图表/图片视觉块路由策略
        default="compound_bind",  # 默认图文与 VLM 摘要/图注强原子绑定
        description="视觉块处理策略：compound_bind | atomic_keep",
    )
    reference_mode: str = Field(default="isolate", description="参考文献块分流模式：isolate | skip | keep")  # 默认打标隔离防污染
    toc_mode: str = Field(default="isolate", description="目录块分流模式：isolate | skip | keep")  # 默认打标隔离防污染
    drop_noise_blocks: bool = Field(default=True, description="切前是否自动丢弃页眉/页脚/页码等版面噪声块")  # 默认开启切前降噪
    inject_hierarchy: bool = Field(default=True, description="是否在 index_text 顶部注入 > Hierarchy 与 > Labels 双前缀")  # 默认开启双前缀
    prefix_style: str = Field(default="aperag", description="双前缀样式：aperag | compact")  # 默认 ApeRAG 风格


class ChunkingRecipe(BaseModel):  # Layer 2/3 衔接契约：可 JSON 序列化落盘并在生产入库中一键复用的切片配方
    """可持久化复用的文档切片配方（recipe.json）：将块级模态路由与文档级增强解耦封装。"""

    recipe_name: str = Field(..., description="配方唯一标识名（如 tech_code_doc / academic_paper / multimodal_hybrid）")  # 配方名称
    description: str = Field(default="", description="配方适用场景与设计取舍说明")  # 人类可读说明
    base_strategy: str = Field(default="hybrid_modal", description="主切分策略注册名（默认 hybrid_modal）")  # 顶层策略注册名
    max_tokens: int = Field(default=260, gt=0, description="单片目标 Token 预算上限")  # 核心粒度上限
    overlap_tokens: int = Field(default=30, ge=0, description="超长块拆片时的精确重叠 Token 预算")  # 邻片重叠预算
    block_policy: BlockRoutingPolicy = Field(  # 嵌套块级模态路由配置表
        default_factory=BlockRoutingPolicy,  # 默认全模态智能级联配置
        description="单文档内部五类模态 Block 的差异化子切片策略表",
    )
    enhancement_mode: str = Field(  # 正交上下文增强层（与块级切分内核解耦，避免组合爆炸）
        default="none",  # 默认纯零 LLM 高速切分
        description="正交上下文增强层：none | parent_child | doc_summary | contextual_retrieval",
    )
    extra_kwargs: dict[str, Any] = Field(  # 透传给顶层策略或增强层的扩展参数字典
        default_factory=dict,  # 默认为空字典
        description="附加给策略或增强层的额外超参数（如 parent_max_tokens / semantic_percentile）",
    )

    def to_json_file(self, path: str | Path) -> Path:  # 将配方序列化保存为标准 recipe.json 供生产入库复用
        """将当前切片配方导出为格式化 JSON 文件，供 `omniloom.chunking ingest --recipe` 直接复用。"""
        out = Path(path)  # 转为 Path 对象
        out.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")  # 写出 UTF-8 JSON 文件
        return out  # 返回写入路径

    @classmethod  # 从本地 recipe.json 文件反序列化加载切片配方
    def from_json_file(cls, path: str | Path) -> ChunkingRecipe:  # 加载持久化配方文件
        """从本地 JSON 文件加载并强类型校验 ChunkingRecipe 对象。"""
        src = Path(path)  # 转为 Path 对象
        if not src.is_file():  # 校验配方文件存在
            raise FileNotFoundError(f"切片配方文件不存在: {src}")  # 文件缺失时抛出标准异常
        return cls.model_validate_json(src.read_text(encoding="utf-8"))  # 反序列化并校验字段


class DocumentProfile(BaseModel):  # Layer 2：文档多模态结构静态画像与配方推荐结果
    """单篇文档的结构化多模态特征画像与白盒配方推荐报告。"""

    doc_id: str = Field(..., description="文档唯一标识")  # 文档主键
    source_name: str = Field(..., description="来源文件名")  # 文件名
    doc_type: str = Field(default="md", description="文档格式类型")  # 源格式
    input_track: str = Field(default="markdown_ast", description="解析轨道：content_list_ir | markdown_ast")  # 实际解析轨道
    total_tokens: int = Field(default=0, ge=0, description="文档正文总 Token 数")  # 总 Token
    total_blocks: int = Field(default=0, ge=0, description="解析出的结构化 Block 总数")  # 总块数
    heading_count: int = Field(default=0, ge=0, description="顶层大纲标题数量")  # 标题数
    heading_density_per_1k_tokens: float = Field(default=0.0, ge=0.0, description="每千 Token 包含的顶层标题数")  # 标题密度
    block_counts: dict[str, int] = Field(default_factory=dict, description="各模态 Block 计数映射")  # 分模态数量
    block_token_ratios: dict[str, float] = Field(default_factory=dict, description="各模态 Token 占比映射")  # 分模态占比
    max_code_tokens: int = Field(default=0, ge=0, description="单个代码块的最大 Token 数")  # 最大代码块长度
    code_languages: list[str] = Field(default_factory=list, description="检测到的代码块编程语言清单")  # 语言列表
    oversized_code_blocks: int = Field(default=0, ge=0, description="超过常规预算的巨型代码块数量")  # 超长代码数
    max_table_tokens: int = Field(default=0, ge=0, description="单个表格块的最大 Token 数")  # 最大表格长度
    simple_md_tables: int = Field(default=0, ge=0, description="简单 Markdown 管道表数量")  # 简单表数
    complex_html_tables: int = Field(default=0, ge=0, description="含合并单元格或嵌套结构的复杂 HTML 表数量")  # 复杂表数
    max_formula_tokens: int = Field(default=0, ge=0, description="单个数学公式块的最大 Token 数")  # 最大公式长度
    oversized_formula_blocks: int = Field(default=0, ge=0, description="超长多步推导公式块数量")  # 超长公式数
    visual_blocks: int = Field(default=0, ge=0, description="图片/图表等视觉复合块数量")  # 视觉块数
    avg_paragraph_tokens: float = Field(default=0.0, ge=0.0, description="普通文本段落平均 Token 长度")  # 平均段长
    pronoun_density: float = Field(default=0.0, ge=0.0, description="指代代词密度（用于判断是否需语境增强）")  # 代词密度
    detected_archetype: str = Field(..., description="识别出的文档体裁原型")  # 如 tech_code_doc / academic_paper / multimodal_hybrid
    diagnosis_source: str = Field(default="heuristic", description="诊断来源：heuristic | llm_refined")  # 标记是否经过 LLM 复核
    recommended_recipe: ChunkingRecipe = Field(..., description="基于画像自动推荐的切片配方")  # 推荐配方
    rationale: list[str] = Field(default_factory=list, description="白盒可审计的逐条路由推荐依据")  # 决策依据列表


class SyntheticEvalQuery(BaseModel):  # Layer 3：离线多配方对比评测使用的跨模态标准评测题契约
    """跨模态检索基线评测题（支持人工标注 Golden QA 或 LLM/规则自动从样本资产分层合成）。"""

    query_id: str = Field(..., description="评测题唯一编号（如 Q01）")  # 题目编号
    query: str = Field(..., description="自然语言查询问句")  # 检索问题
    target_modality: str = Field(default="text", description="目标考察模态：text | code | table | formula | visual")  # 考察模态标签
    source_doc_id: str = Field(default="", description="期望命中的来源文档 ID（为空时不限文档）")  # 来源文档主键
    source_name: str = Field(default="", description="期望命中的来源文件名")  # 来源文件名
    must_contain: list[str] = Field(default_factory=list, description="命中切片必须包含的关键事实/符号锚点列表")  # 命中判定锚点
    reference_excerpt: str = Field(default="", description="用于人工复核的原文证据摘录")  # 原文摘录


class RecipeEvalResult(BaseModel):  # Layer 3：单个候选切片配方在双层基准评测中的量化成绩单
    """单个候选配方在第一轮结构质量门禁 + 第二轮跨模态检索基准中的完整得分明细。"""

    recipe_name: str = Field(..., description="候选配方名称")  # 配方名
    recipe: ChunkingRecipe = Field(..., description="完整候选配方配置快照")  # 配方配置对象
    total_chunks: int = Field(default=0, ge=0, description="样本集产出的向量切片总数")  # 总片数
    structural_score: float = Field(default=0.0, description="第一轮结构质量门禁综合得分（0~100）")  # 结构体检分
    gate_passed: bool = Field(default=False, description="是否通过结构质量门禁")  # 门禁开关
    validation: ValidationReport = Field(..., description="完整 8 项自动化结构门禁报告")  # 质检明细
    oversized_chunk_ratio: float = Field(default=0.0, description="超过 Embedding 安全上限（如 512 Token）的切片占比")  # 越界率
    tiny_chunk_ratio: float = Field(default=0.0, description="过短碎片切片（<25 Token）占比")  # 碎片率
    ast_valid_code_ratio: float = Field(default=1.0, description="含 Python 围栏代码块切片的 AST 语法合法率（0~1）")  # 代码语法合法率
    formula_bound_count: int = Field(default=0, description="触发公式与变量说明上下文绑定的切片数")  # 公式绑定数
    recall_at_1: float = Field(default=0.0, description="第二轮端到端跨模态检索 Recall@1")  # R@1
    recall_at_3: float = Field(default=0.0, description="第二轮端到端跨模态检索 Recall@3")  # R@3
    mrr_at_5: float = Field(default=0.0, description="第二轮端到端跨模态检索 MRR@5")  # MRR@5
    modality_recall_at_3: dict[str, float] = Field(default_factory=dict, description="各考察模态的细分 Recall@3")  # 分模态召回
    composite_score: float = Field(default=0.0, description="综合结构质量、检索精度与成本的帕累托总分（0~100）")  # 综合总分
    chunk_latency_sec: float = Field(default=0.0, description="样本集切分耗时（秒）")  # 切分耗时
    eval_latency_sec: float = Field(default=0.0, description="含向量编码与评测的总耗时（秒）")  # 评测总耗时
    llm_calls: int = Field(default=0, description="该配方执行过程中消耗的 LLM 调用次数")  # LLM 成本账本
    routing_decisions: dict[str, int] = Field(default_factory=dict, description="块级路由器触发的各模态决策计数")  # 路由审计账本


class BenchmarkReport(BaseModel):  # Layer 3：离线多配方自动基准选型总报告（支持一键导出最优 recipe.json）
    """离线双层基准选型总报告：汇总文档画像、跨模态评测题、全部候选配方雷达表及胜出配方。"""

    dataset_summary: dict[str, Any] = Field(default_factory=dict, description="样本知识资产概览统计")  # 样本集摘要
    profiles: list[DocumentProfile] = Field(default_factory=list, description="各样本源文档的 Layer 2 结构画像列表")  # 文档画像
    queries: list[SyntheticEvalQuery] = Field(default_factory=list, description="本次评测使用的跨模态查询题集")  # 评测题集
    query_source: str = Field(default="provided", description="题集来源：provided | llm_synthesized | deterministic_synthesized")  # 题集来源
    results: list[RecipeEvalResult] = Field(default_factory=list, description="按综合得分降序排列的候选配方评测榜")  # 评测榜单
    winner_recipe: ChunkingRecipe = Field(..., description="综合帕累托排名第一的胜出最优配方")  # 最优配方
    winner_reason: str = Field(default="", description="选择该配方胜出的量化理由说明")  # 胜出依据
