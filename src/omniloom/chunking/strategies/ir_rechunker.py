# ==============================================================================
# omniloom/chunking/strategies/ir_rechunker.py
# 第二代旗舰生产级切片器：IRRechunker（策略注册名：ir_rechunk）
# 深度融合两大高星开源项目核心设计：
#   1) ApeRAG：Part 流直通 Rechunker、连续纯标题吞并（零孤儿标题）、仅允许向下合并、
#      超长拆片后防污染隔离、md_nesting 引用块防误判、双向 SourceMap 包络/并集传播、
#      > Hierarchy + > Labels 双前缀注入；
#   2) MinerU V2：content_list.json 零损耗直通、图文+VLM摘要/图注/脚注原子绑定、
#      页眉/页脚/目录/参考文献块级分流降噪、HTML 复杂合并单元格表复杂度分级保护。
# ==============================================================================

from __future__ import annotations  # 启用延迟求值类型注解，支持 PEP 604 联合语法

import json  # 解析 Markdown 中内嵌的 <!-- rag:page / block --> 锚点注释
import re  # 识别标题、HTML 表格、参考文献/目录章节名及图片/图注语法
from collections import Counter  # 记录可选块级异构路由器的决策审计账本
from dataclasses import dataclass, field  # 内部轻量 Part 与 Group 状态容器
from typing import Any  # 通用类型标注

from omniloom.chunking.base import (  # 导入基类、Token 计数、SourceMap 合并与前缀格式化工具
    BaseChunker,  # 所有切片策略的统一抽象基类
    TokenCounter,  # 带记忆化缓存的统一 Token 计数器
    format_metadata_prefix,  # 组装 > Hierarchy: 与 > Labels: 双前缀
    merge_md_source_maps,  # 计算合并后的 Markdown 行号区间包络 [min, max]
    merge_pdf_source_maps,  # 计算合并后的多页 PDF bbox 坐标并集
    parse_governed_markdown,  # 分离同构 Markdown 的 YAML Frontmatter 与正文
    strip_rag_comments,  # 清洗 <!-- rag:* --> 治理注释防止泄露至索引文本
)
from omniloom.chunking.registry import register_chunker  # 导入全局策略注册装饰器
from omniloom.chunking.schema import Chunk, ChunkDocument  # 导入统一数据契约
from omniloom.chunking.strategies.rule_based import (
    SimpleSemanticTextSplitter,  # 复用 ApeRAG 11 级引号感知 + 二分重叠切分内核
)

# 匹配标准 Markdown ATX 标题行（H1~H6）
_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# 匹配 Markdown 表格行与表头分隔线
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
# 匹配内嵌图片 Markdown 语法 ![alt](path)
_IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
# 匹配 OmniLoom 治理产出的 VLM 视觉理解摘要或图注/脚注标识行
_VISUAL_CAPTION_RE = re.compile(
    r"^\s*(?:>\s*)?(?:\*\*\[?(?:视觉理解摘要|图表理解摘要|ImageCaption|TableCaption|ImageFootnote|TableFootnote|图注|表注)|(?:Figure|Fig\.|Table|图|表)\s*\d+[\.:：\-])",
    re.IGNORECASE,
)
# 匹配页码/块级治理锚点注释
_RAG_ANCHOR_LINE_RE = re.compile(r"<!--\s*rag:(page|block|section)\s*(\{.*?\})\s*-->")
# 匹配科研论文与企业规范中的参考文献章节标题（自动驱动块级隔离）
_REFERENCE_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+)\s*[\.、]?\s*)?(?:references|bibliography|参考文献|引用文献|参考资料)\s*$",
    re.IGNORECASE,
)
# 匹配目录（TOC）章节标题（自动驱动块级隔离）
_TOC_HEADING_RE = re.compile(
    r"^(?:table\s+of\s+contents|contents|目\s*录)\s*$",
    re.IGNORECASE,
)
# 匹配 HTML 表格起止标记与合并单元格属性
_HTML_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
_HTML_TABLE_CLOSE_RE = re.compile(r"</table>", re.IGNORECASE)
_HTML_SPAN_ATTR_RE = re.compile(r"\b(?:rowspan|colspan)\s*=\s*['\"]?([2-9]|\d{2,})", re.IGNORECASE)

# MinerU V2 定义的纯版面噪声块类型集合（切前默认直接丢弃）
NOISE_BLOCK_TYPES: frozenset[str] = frozenset(
    {"page_header", "page_footer", "page_number", "page_aside_text", "discarded"}
)
# MinerU V2 定义的视觉复合主体块类型集合（需与紧邻图注/VLM 摘要强绑定）
VISUAL_BLOCK_TYPES: frozenset[str] = frozenset({"image", "chart", "vector_figure", "figure"})


def classify_table_complexity(table_text: str) -> dict[str, Any]:  # 借鉴 MinerU V2 classify_table 判定表格结构复杂度
    """判定表格复杂度分级：区分简单 GFM 管道表、简单 HTML 表与含合并单元格/嵌套结构的复杂 HTML 表。"""
    raw = (table_text or "").strip()  # 清理首尾空白便于检测语法特征
    has_html_table = bool(_HTML_TABLE_OPEN_RE.search(raw))  # 检测是否包含 HTML <table> 标签
    if not has_html_table:  # 非 HTML 表格按标准 GFM 管道表处理
        rows = [ln for ln in raw.splitlines() if _TABLE_ROW_RE.match(ln)]  # 统计管道表行数
        has_sep = any(_TABLE_SEP_RE.match(ln) for ln in rows)  # 检查是否包含标准表头分隔线
        return {  # 返回简单管道表分级结果
            "table_format": "markdown",  # 表格格式为 Markdown
            "table_type": "simple_markdown" if has_sep else "plain_markdown",  # 是否含规范表头分隔线
            "table_nest_level": 1 if rows else 0,  # Markdown 管道表不存在多层嵌套
            "has_merged_cells": False,  # GFM 管道表不支持合并单元格
            "is_complex": False,  # 简单表可安全按行拆片重贴表头
        }

    # HTML 表格解析：统计嵌套层级与是否含 rowspan/colspan >= 2
    open_count = len(_HTML_TABLE_OPEN_RE.findall(raw))  # 统计 <table> 出现次数估算嵌套深度
    has_span = bool(_HTML_SPAN_ATTR_RE.search(raw))  # 检测是否存在跨行或跨列合并单元格
    is_complex = has_span or open_count > 1  # 含合并单元格或嵌套子表即判定为复杂表，严禁拦腰切行
    return {  # 返回 HTML 表格复杂度诊断字典
        "table_format": "html",  # 表格格式为 HTML
        "table_type": "complex_html" if is_complex else "simple_html",  # 复杂表 vs 简单表分级
        "table_nest_level": open_count,  # 表格嵌套层数（对齐 MinerU table_nest_level）
        "has_merged_cells": has_span,  # 是否包含合并单元格属性
        "is_complex": is_complex,  # True 时下游强制整表原子保护，防止拆坏行列映射
    }


def _extract_html_table_summary(html_text: str, max_cells: int = 12) -> str:  # 为超长复杂 HTML 表生成零 LLM 成本结构化摘要前缀
    """从复杂 HTML 表格中提取表头与维度摘要，用于复杂表超预算时的检索增强代理前缀。"""
    headers = re.findall(r"<th\b[^>]*>(.*?)</th>", html_text, flags=re.IGNORECASE | re.DOTALL)  # 提取所有表头单元格内容
    clean_headers = [re.sub(r"<[^>]+>", "", h).strip() for h in headers]  # 剥离内联 HTML 标签
    clean_headers = [h for h in clean_headers if h][:max_cells]  # 过滤空值并限制前 max_cells 个字段名
    row_count = len(re.findall(r"<tr\b", html_text, flags=re.IGNORECASE))  # 统计总行数
    if clean_headers:  # 提取到表头时拼装结构化表字段摘要
        return f"[复杂合并单元格表格 | 共 {row_count} 行 | 表头列: {', '.join(clean_headers)}]"  # 返回可读字段概览
    return f"[复杂合并单元格 HTML 表格 | 共 {row_count} 行 | 原子完整保留]"  # 无 <th> 标签时返回兜底维度摘要


@dataclass  # 内部 IR Part 容器（对齐 ApeRAG Part 抽象，统一承接 content_list 与 Markdown AST）
class _IRPart:  # 代表 Rechunker 流中的一个类型化语义原子块
    """Rechunker 流中的标准类型化 Part，携带正文、层级、嵌套深度、双向 SourceMap 与视觉资产。"""

    part_type: str  # 块类型：title / text / table / code / formula / visual_compound / reference / toc / footnote
    content: str  # 规范化且已清除治理注释的正文文本
    title_level: int = 0  # 标题级别（1..6，非标题块为 0）
    md_nesting: int = 0  # Markdown 引用块/嵌套列表深度（仅 md_nesting == 0 的标题触发新 Group）
    chunk_role: str = "standard"  # 语义角色：standard / reference / toc
    section_path: str = ""  # 所属标题路径面包屑
    page_nums: list[int] = field(default_factory=list)  # 跨越的全部 1-based 页码列表
    md_source_map: list[int] | None = None  # Markdown 行号区间 [start, end]
    pdf_source_map: list[dict[str, Any]] = field(default_factory=list)  # 多页 PDF bbox 坐标列表
    asset_uris: list[str] = field(default_factory=list)  # 关联的视觉资产 URI 或相对图片路径
    splitted: bool = False  # 借鉴 ApeRAG：标记是否由超长 Part 拆分而来，用于防污染隔离
    atomic: bool = False  # True 表示结构上禁止内部拆散（如代码、公式、复合视觉块、复杂 HTML 表）
    extra: dict[str, Any] = field(default_factory=dict)  # 策略观测元数据（如 table_complexity 等）
    _tokens_cache: int | None = None  # 借鉴 ApeRAG Part.metadata["tokens"] 缓存，内容变更时清空


@dataclass  # 内部章节 Group 容器（对齐 ApeRAG _Group）
class _IRGroup:  # 由一个顶层标题（可选）与其直属内容 Part 组成的树层级装箱单元
    """树层级装箱基本单元：承载同一顶层标题下的标题 Part 与直属正文 Part 序列。"""

    title_level: int = 0  # 本组所属标题级别（0 表示无标题前缀组或纯正文组）
    chunk_role: str = "standard"  # 本组语义角色（standard / reference / toc），禁止跨角色合并
    parts: list[_IRPart] = field(default_factory=list)  # 组内有序 Part 列表
    _tokens_cache: int | None = None  # 缓存整组 Token 总数避免反复重算

    def invalidate_tokens(self) -> None:  # 组内增删 Part 时主动失效 Token 缓存
        """组内容变更后清空 Token 缓存。"""
        self._tokens_cache = None  # 置空缓存触发下次按需重算

    def is_pure_title(self) -> bool:  # 判断当前组是否仅包含标题而无正文（即潜在孤儿标题组）
        """检查本组是否全部由 title 类型 Part 组成。"""
        return bool(self.parts) and all(p.part_type == "title" for p in self.parts)  # 全为标题即判定为纯标题组


@register_chunker("ir_rechunk")  # 将旗舰生产级切片器注册至全局策略中心
class IRRechunker(BaseChunker):  # 融合 MinerU V2 + ApeRAG Rechunker 的旗舰结构化 IR 切片器
    """旗舰结构化 IR 切片器（融合 MinerU V2 + ApeRAG）：双轨 IR 直通、树层级装箱、图文原子绑定、降噪分流与双向溯源。"""

    strategy_name = "ir_rechunk"  # 策略唯一注册标识名
    strategy_family = "structure_aware"  # 归属第二代结构感知（生产旗舰）家族
    description = "融合 MinerU V2 与 ApeRAG：双轨 IR 直通、零孤儿标题树装箱、图文原子绑定、参考文献分流与双向 PDF bbox 溯源"  # 策略简介

    def __init__(  # 初始化生产级 IR 切片器的全部可调参数
        self,  # 当前切片器实例
        max_tokens: int = 260,  # 单个切片的目标 Token 预算上限
        overlap_tokens: int = 30,  # 超长正文拆片时二分查找精确重叠 Token 数
        inject_hierarchy: bool = True,  # 是否在 index_text 顶部注入 > Hierarchy: 与 > Labels: 双前缀
        prefix_style: str = "aperag",  # 前缀风格：aperag（> Hierarchy / > Labels）或 compact
        split_large_tables: bool = True,  # 简单超长 GFM 表格是否按行分片并重贴表头（复杂 HTML 表恒原子保留）
        drop_noise_blocks: bool = True,  # 是否在切前自动丢弃页眉/页脚/页码等版面噪声块
        reference_mode: str = "isolate",  # 参考文献块处理模式：isolate（打 role=reference 隔离）/ skip（丢弃）/ keep（按正文保留）
        toc_mode: str = "isolate",  # 目录块处理模式：isolate（打 role=toc 隔离）/ skip（丢弃）/ keep（按正文保留）
        bind_visual_blocks: bool = True,  # 是否强制将图片/图表与其 VLM 摘要/图注/脚注原子绑定
        block_router: Any = None,  # 可选 Layer 1 块级异构路由器（BlockHandlerRouter），默认 None 保持传统原子保护行为
        token_counter: TokenCounter | None = None,  # 可选共享 Token 计数器
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类与带记忆化缓存的 Token 计数器
        if max_tokens <= 0:  # 校验单片 Token 上限必须为正整数
            raise ValueError("max_tokens 必须为正整数")  # 参数非法时抛出异常
        if reference_mode not in {"isolate", "skip", "keep"}:  # 校验参考文献分流模式枚举合法性
            raise ValueError("reference_mode 仅支持 'isolate' | 'skip' | 'keep'")  # 拒绝非法枚举
        if toc_mode not in {"isolate", "skip", "keep"}:  # 校验目录分流模式枚举合法性
            raise ValueError("toc_mode 仅支持 'isolate' | 'skip' | 'keep'")  # 拒绝非法枚举

        self.max_tokens = max_tokens  # 单片 Token 预算上限
        self.overlap_tokens = max(0, min(overlap_tokens, max_tokens // 2))  # 重叠预算上限不超过半片
        self.inject_hierarchy = inject_hierarchy  # 是否向 index_text 注入层级与业务标签双前缀
        self.prefix_style = prefix_style  # 双前缀排版样式
        self.split_large_tables = split_large_tables  # 简单表格拆片开关
        self.drop_noise_blocks = drop_noise_blocks  # 切前噪声块剔除开关
        self.reference_mode = reference_mode  # 参考文献分流策略
        self.toc_mode = toc_mode  # 目录分流策略
        self.bind_visual_blocks = bind_visual_blocks  # 复合视觉块原子绑定开关
        self._block_router = block_router  # 可选块级异构路由器（支持 5 大模态差异化切分与级联回退）
        self._text_splitter = SimpleSemanticTextSplitter(token_counter=self.token_counter)  # 复用 11 级引号感知 + 二分重叠切分内核
        self.last_stats: dict[str, Any] = {}  # 保存最近一次切分的降噪/孤儿吸收/合并/路由决策观测账本

    def _part_tokens(self, part: _IRPart) -> int:  # 带实例级缓存的 Part Token 计数函数
        """获取单个 Part 的 Token 数，优先命中 Part 级缓存避免反复 BPE 分词。"""
        if part._tokens_cache is None:  # 缓存未命中时调用统一计数器计算
            part._tokens_cache = self.token_counter.count(part.content)  # 写入 Part 级缓存
        return part._tokens_cache  # 返回缓存或新算的精确 Token 数

    def _group_tokens(self, group: _IRGroup) -> int:  # 带组级缓存的 Group Token 计数函数
        """获取整组拼接文本的 Token 数，减少树层级装箱阶段重复分词开销。"""
        if group._tokens_cache is None:  # 缓存失效时重新计算拼接后文本长度
            joined = "\n\n".join(p.content for p in group.parts if p.content.strip())  # 拼接组内全部非空 Part
            group._tokens_cache = self.token_counter.count(joined)  # 缓存结果
        return group._tokens_cache  # 返回整组 Token 数

    def _build_parts_from_content_list(  # 轨道 A：零损耗直通 OmniLoom Governance / MinerU content_list.json
        self,  # 当前切片器实例
        doc: ChunkDocument,  # 携带 content_list 的标准化文档对象
        stats: dict[str, int],  # 用于回填降噪与绑定统计的计数器字典
    ) -> list[_IRPart]:  # 返回已完成降噪分流与视觉绑定的有序 Part 流
        """轨道 A：直接消费 OmniLoom Governance / MinerU V2 结构化 ContentBlock 流，100% 无损保留坐标与语义类型。"""
        parts: list[_IRPart] = []  # 初始化待返回的 Part 流
        in_ref_section = False  # 追踪当前是否已进入文末 References/参考文献 章节区间
        ref_section_level = 0  # 记录触发参考文献隔离的标题层级，用于出节恢复
        in_toc_section = False  # 追踪当前是否处于目录 TOC 章节区间
        toc_section_level = 0  # 记录触发目录隔离的标题层级

        for blk in doc.content_list:  # 顺序消费上游解析器产出的每一个结构化内容块
            btype = (blk.block_type or "text").strip().lower()  # 规范化块语义类型名
            raw_text = strip_rag_comments(blk.text or "")  # 清洗块文本中的治理注释
            vlm_desc = str(blk.metadata.get("vlm_description") or blk.metadata.get("caption") or "").strip()  # 提取伴生 VLM 摘要或图注

            # 1. MinerU 块级切前降噪：丢弃页眉、页脚、页码、边栏等高频噪声块
            if self.drop_noise_blocks and btype in NOISE_BLOCK_TYPES:  # 命中版面噪声块类型
                stats["skipped_noise_blocks"] += 1  # 累加丢弃噪声块统计
                continue  # 直接跳过，绝不送入后续装箱与向量建索

            # 组装单块页码、PDF 坐标与视觉资产集合
            p_nums: list[int] = []  # 初始化页码列表
            if blk.page_num is not None and blk.page_num > 0:  # 优先读取 1-based page_num
                p_nums.append(int(blk.page_num))  # 写入 1-based 页码
            elif blk.page_idx is not None and blk.page_idx >= 0:  # 仅有 0-based page_idx 时转为 1-based
                p_nums.append(int(blk.page_idx) + 1)  # 转换为人类可读页码

            pdf_map = list(blk.pdf_source_map or [])  # 优先采用上游已构造的多页 pdf_source_map
            if not pdf_map and blk.bbox and len(blk.bbox) == 4:  # 若仅提供单块 bbox 则补构标准映射条目
                p_idx = blk.page_idx if blk.page_idx is not None else max((p_nums[0] - 1) if p_nums else 0, 0)  # 归一化 0-based 页索引
                pdf_map = merge_pdf_source_maps([[{"page_idx": p_idx, "bbox": blk.bbox}]])  # 过滤零框并格式化坐标

            assets: list[str] = []  # 收集关联视觉资产 URI 或图片相对路径
            if blk.asset_uri:  # 优先保留内容寻址 asset://<md5> URI
                assets.append(blk.asset_uri)  # 加入资产列表
            if blk.img_path and blk.img_path not in assets:  # 同时保留相对图片路径便于本地渲染
                assets.append(blk.img_path)  # 加入图片路径
            for m_uri in _IMAGE_MD_RE.findall(raw_text):  # 扫描正文内嵌的 ![alt](uri) 链接
                if m_uri and m_uri not in assets:  # 去重收录内嵌图片链接
                    assets.append(m_uri)  # 加入视觉资产清单

            # 2. 标题块处理：更新参考文献/目录章节状态机并生成 TitlePart
            # 兼容 PyMuPDF 等离线解析器将独立 "References"/"参考文献"/"目录" 标为 type="text" 的情况
            stripped_raw = raw_text.strip()
            is_implicit_aux_heading = (
                btype == "text"
                and blk.md_nesting == 0
                and 0 < len(stripped_raw) <= 48
                and "\n" not in stripped_raw
                and bool(
                    _REFERENCE_HEADING_RE.match(stripped_raw.lstrip("# ").strip())
                    or _TOC_HEADING_RE.match(stripped_raw.lstrip("# ").strip())
                )
            )
            if btype in {"heading", "title"} or blk.heading_level > 0 or is_implicit_aux_heading:  # 识别标题块
                level = blk.heading_level  # 读取显式标题级别
                title_body = raw_text  # 默认使用原文本
                hm = _ATX_HEADING_RE.match(raw_text)  # 检查文本是否已带 ATX # 前缀
                if hm:  # 已含 # 前缀时同步级别与纯标题名
                    level = level or len(hm.group(1))  # 补全缺失的 heading_level
                    pure_title = hm.group(2).strip()  # 提取纯标题名称用于语义匹配
                else:  # 纯文本标题自动补齐对应层级 ATX # 前缀
                    level = max(1, min(6, level or 2))  # 缺省归为二级标题
                    pure_title = raw_text.strip()  # 纯标题文本
                    title_body = f"{'#' * level} {pure_title}"  # 补齐规范 Markdown 标题格式

                # 检测进入或离开 References / 目录章节（仅当处于顶层嵌套 md_nesting == 0 时更新章节状态）
                if blk.md_nesting == 0:  # 防止引用块内标题误触大纲状态切换
                    if _REFERENCE_HEADING_RE.match(pure_title):  # 进入参考文献章节
                        in_ref_section, ref_section_level = True, level  # 开启参考文献隔离模式
                        in_toc_section = False  # 退出目录状态
                    elif in_ref_section and level <= ref_section_level:  # 遇到同级或更高级新章节时退出参考文献状态
                        in_ref_section = False  # 恢复正文角色

                    if _TOC_HEADING_RE.match(pure_title):  # 进入目录章节
                        in_toc_section, toc_section_level = True, level  # 开启目录隔离模式
                        in_ref_section = False  # 退出参考文献状态
                    elif in_toc_section and level <= toc_section_level:  # 遇到同级或更高级新章节时退出目录状态
                        in_toc_section = False  # 恢复正文角色

                role = self._resolve_role(btype, in_ref_section, in_toc_section)  # 判定本块最终隔离角色
                if role is None:  # 策略配置为 skip 时直接丢弃
                    stats["skipped_aux_blocks"] += 1  # 记录被分流跳过的辅助块数
                    continue  # 跳过该块

                if title_body.strip():  # 仅保留非空标题
                    parts.append(  # 封装为 title 类型 Part
                        _IRPart(  # 构建标题 Part 实例
                            part_type="title",  # 标记为标题块
                            content=title_body,  # 写入完整 ATX 标题文本
                            title_level=max(1, min(6, level)),  # 写入 1..6 级标题深度
                            md_nesting=blk.md_nesting,  # 透传 Markdown 嵌套深度
                            chunk_role=role,  # 写入隔离角色（standard / reference / toc）
                            section_path=blk.section_path or pure_title,  # 写入章节路径
                            page_nums=p_nums,  # 透传来源页码
                            md_source_map=list(blk.md_source_map) if len(blk.md_source_map) >= 2 else None,  # 透传 Markdown 行号区间
                            pdf_source_map=pdf_map,  # 透传 PDF bbox 映射
                            asset_uris=assets,  # 透传关联资产
                        )
                    )
                continue  # 标题块处理完毕，进入下一块

            # 3. 非标题块先判定是否命中参考文献/目录分流规则
            role = self._resolve_role(btype, in_ref_section, in_toc_section)  # 判定当前块隔离或丢弃角色
            if role is None:  # 命中 skip 分流模式则丢弃
                stats["skipped_aux_blocks"] += 1  # 累加跳过的辅助块统计
                continue  # 直接跳过

            # 4. MinerU 复合视觉块处理：将图片/图表主体与其 VLM 视觉理解摘要强制合成原子块
            if btype in VISUAL_BLOCK_TYPES:  # 命中图片、图表或矢量图块
                pieces: list[str] = []  # 组装复合视觉块的多行正文
                if raw_text:  # 先放入块主体文本（如 ![图](path) 或自带摘要）
                    pieces.append(raw_text)  # 写入主体文本
                elif assets:  # 仅有图片路径时自动补齐标准 Markdown 图片链接
                    pieces.append(f"![{blk.block_id or 'figure'}]({assets[0]})")  # 合成标准图片链接
                # 若 metadata 携带 VLM 摘要且尚未出现在 raw_text 中，则强制合入同一原子块（绝不拆散）
                if vlm_desc and vlm_desc[:24] not in raw_text:  # 避免重复拼接已有摘要
                    pieces.append(f"> **[视觉理解摘要]** {vlm_desc}")  # 附带视觉理解摘要供文本向量检索命中
                combined_vis = "\n\n".join(pieces).strip()  # 合成完整复合视觉块正文
                if combined_vis:  # 仅收录非空视觉块
                    stats["visual_compound_blocks"] += 1  # 累加复合视觉原子块统计
                    parts.append(  # 封装为不可拆散的 visual_compound 原子 Part
                        _IRPart(  # 构建复合视觉 Part
                            part_type="visual_compound",  # 标记为复合视觉原子块
                            content=combined_vis,  # 写入图文+VLM摘要融合文本
                            md_nesting=blk.md_nesting,  # 透传嵌套深度
                            chunk_role=role,  # 透传角色标签
                            section_path=blk.section_path,  # 透传章节路径
                            page_nums=p_nums,  # 透传页码
                            md_source_map=list(blk.md_source_map) if len(blk.md_source_map) >= 2 else None,  # 透传行号区间
                            pdf_source_map=pdf_map,  # 透传 PDF bbox
                            asset_uris=assets,  # 透传全部关联视觉资产 URI
                            atomic=True,  # 强原子标志：后续拆片流程绝不将图与描述拆开
                            extra={"visual_bound": True},  # 记录视觉原子绑定状态
                        )
                    )
                continue  # 视觉块处理完毕

            if not raw_text:  # 跳过无实质文本的空块
                continue  # 处理下一块

            # 5. 表格块处理：借鉴 MinerU 复杂度分级（简单 GFM 表按行拆片重贴表头，复杂 HTML 表强制原子保护）
            if btype == "table":  # 命中表格语义块
                t_info = classify_table_complexity(raw_text)  # 判定表格格式与合并单元格/嵌套复杂度
                if t_info["is_complex"]:  # 复杂合并单元格/嵌套 HTML 表严禁拦腰切行
                    stats["complex_html_tables"] += 1  # 记录复杂 HTML 表保护次数
                    content_text = raw_text  # 默认保留完整 HTML 表格
                    if self.token_counter.count(raw_text) > self.max_tokens:  # 超预算时在顶部补加结构化字段摘要提升召回
                        content_text = f"{_extract_html_table_summary(raw_text)}\n{raw_text}"  # 注入零成本表维度摘要前缀
                    parts.append(  # 封装为强原子复杂表格 Part
                        _IRPart(  # 构建复杂表格 Part
                            part_type="table",  # 标记为表格类型
                            content=content_text,  # 写入带摘要保护的完整复杂表
                            md_nesting=blk.md_nesting,  # 透传嵌套深度
                            chunk_role=role,  # 透传语义角色
                            section_path=blk.section_path,  # 透传章节路径
                            page_nums=p_nums,  # 透传页码
                            md_source_map=list(blk.md_source_map) if len(blk.md_source_map) >= 2 else None,  # 透传行号区间
                            pdf_source_map=pdf_map,  # 透传 PDF 坐标
                            asset_uris=assets,  # 透传关联表格裁剪图（若有）
                            atomic=True,  # 严禁拆行避免破坏 rowspan/colspan 语义
                            extra={**t_info, "table_header_repeated": False},  # 记录复杂度分级元数据
                        )
                    )
                else:  # 简单 Markdown 管道表：按预算整表保留或自动按行分片+每片重贴表头
                    parts.extend(  # 展开为一个或多个自包含表头的表格 Part
                        self._split_simple_md_table_part(  # 调用带 SourceMap 透传的表格分片器
                            raw_table=raw_text,  # 传入完整表格文本
                            role=role,  # 透传角色
                            section_path=blk.section_path,  # 透传章节路径
                            page_nums=p_nums,  # 透传页码
                            md_source_map=list(blk.md_source_map) if len(blk.md_source_map) >= 2 else None,  # 透传行号区间
                            pdf_source_map=pdf_map,  # 透传 PDF bbox
                            asset_uris=assets,  # 透传视觉资产
                        )
                    )
                continue  # 表格块处理完毕

            # 6. 代码块与数学公式块：强原子保护，严禁内部截断破坏闭合标记
            if btype in {"code", "formula", "equation"}:  # 识别代码与数学公式块
                norm_type = "formula" if btype in {"formula", "equation"} else "code"  # 统一规范块类型名
                parts.append(  # 封装为强原子 Part
                    _IRPart(  # 构建代码/公式原子 Part
                        part_type=norm_type,  # 标记为 code 或 formula
                        content=raw_text,  # 保留完整代码/公式正文
                        md_nesting=blk.md_nesting,  # 透传嵌套深度
                        chunk_role=role,  # 透传语义角色
                        section_path=blk.section_path,  # 透传章节路径
                        page_nums=p_nums,  # 透传页码
                        md_source_map=list(blk.md_source_map) if len(blk.md_source_map) >= 2 else None,  # 透传行号区间
                        pdf_source_map=pdf_map,  # 透传 PDF 坐标
                        asset_uris=assets,  # 透传资产
                        atomic=True,  # 强原子标志，保障 0 未闭合代码块/公式
                    )
                )
                continue  # 代码/公式块处理完毕

            # 7. 若当前普通文本块实质上是紧随上一个视觉块的图注/VLM 摘要/脚注，则原地合并实现原子绑定
            if (  # 检测是否满足向紧邻视觉块原子合并的条件
                self.bind_visual_blocks  # 开启图文绑定开关
                and parts  # 存在前置块
                and parts[-1].part_type == "visual_compound"  # 前置块为复合视觉块
                and parts[-1].chunk_role == role  # 语义角色一致
                and (btype in {"caption", "footnote", "page_footnote"} or _VISUAL_CAPTION_RE.match(raw_text))  # 当前块为图注/脚注/VLM摘要
            ):
                self._merge_into_visual_part(parts[-1], raw_text, p_nums, blk.md_source_map, pdf_map, assets)  # 原地并入视觉原子块并合并坐标
                stats["visual_captions_bound"] += 1  # 累加图注/摘要原子绑定计数
                continue  # 已吸收进视觉块，无需单独产出

            # 8. 其余普通文本、段落、列表与脚注块
            parts.append(  # 封装为可按 11 级分隔符安全拆分的文本 Part
                _IRPart(  # 构建文本 Part 实例
                    part_type="footnote" if btype in {"footnote", "page_footnote"} else "text",  # 保留脚注标识或归为 text
                    content=raw_text,  # 写入清洗后的正文
                    md_nesting=blk.md_nesting,  # 透传嵌套深度
                    chunk_role=role,  # 透传语义角色（正文 / reference / toc）
                    section_path=blk.section_path,  # 透传章节路径
                    page_nums=p_nums,  # 透传页码
                    md_source_map=list(blk.md_source_map) if len(blk.md_source_map) >= 2 else None,  # 透传行号区间
                    pdf_source_map=pdf_map,  # 透传 PDF bbox 坐标
                    asset_uris=assets,  # 透传内嵌图片资产（若有）
                    atomic=False,  # 超长正文允许调用 SimpleSemanticTextSplitter 优雅拆片
                )
            )

        return parts  # 返回完整结构化 Part 流

    def _build_parts_from_markdown_ast(  # 轨道 B：纯 Markdown 通过 markdown-it-py AST + 行号/嵌套深度解析为 Part 流
        self,  # 当前切片器实例
        doc: ChunkDocument,  # 无伴生 content_list 时的标准输入文档对象
        stats: dict[str, int],  # 观测统计计数器
    ) -> list[_IRPart]:  # 返回带精确 md_source_map 与 md_nesting 的 Part 流
        """轨道 B：使用 markdown-it-py（gfm-like）AST 解析纯 Markdown，防护引用块内标题误判并自动绑定图文摘要。"""
        raw_lines = (doc.content or "").splitlines()  # 保留原始行数组，用于精确计算 1-based md_source_map 行号
        _, body, _ = parse_governed_markdown(doc.content)  # 剥离顶部 YAML Frontmatter
        fm_line_offset = len(raw_lines) - len(body.splitlines())  # 计算 Frontmatter 占据的行数偏移，确保 md_source_map 对齐原文件行号
        body_lines = body.splitlines()  # 按行切分正文供行号切片提取

        # 预处理：提取每一行活跃的 <!-- rag:page / block --> 锚点元数据，并屏蔽单行注释避免干扰 AST
        line_page: dict[int, int] = {}  # 行号 -> 当前活跃 1-based 页码
        line_pdf_map: dict[int, list[dict[str, Any]]] = {}  # 行号 -> 紧邻 block 锚点携带的 PDF bbox
        line_asset: dict[int, str] = {}  # 行号 -> 紧邻 block 锚点携带的 asset_uri
        clean_body_lines: list[str] = []  # 剥离治理注释但保持行号 1:1 对齐的洁净正文行数组
        cur_page: int | None = None  # 滚动追踪当前页码
        pending_pdf: list[dict[str, Any]] = []  # 暂存紧随其后内容块的 PDF 坐标
        pending_asset: str | None = None  # 暂存紧随其后内容块的资产 URI

        for idx, ln in enumerate(body_lines):  # 逐行提取治理锚点并保持行号精确对应
            m_anc = _RAG_ANCHOR_LINE_RE.search(ln.strip())  # 匹配单行 <!-- rag:page/block/section {...} --> 注释
            if m_anc and ln.strip().startswith("<!-- rag:") and ln.strip().endswith("-->"):  # 纯治理注释行
                kind = m_anc.group(1)  # 锚点类型
                try:  # 容错解析锚点 JSON 载荷
                    payload = json.loads(m_anc.group(2))  # 反序列化锚点字典
                    if kind == "page" and payload.get("page_num"):  # 更新滚动页码
                        cur_page = int(payload["page_num"])  # 记录当前页码
                    elif kind == "block":  # 捕获块级坐标与视觉资产元数据
                        if payload.get("page_num"):  # 块级锚点自带页码时优先更新
                            cur_page = int(payload["page_num"])  # 更新页码
                        if isinstance(payload.get("pdf_source_map"), list):  # 读取多页 PDF 坐标列表
                            pending_pdf = merge_pdf_source_maps([payload["pdf_source_map"]])  # 规范化坐标
                        elif isinstance(payload.get("bbox"), list) and len(payload["bbox"]) == 4:  # 兼容单 bbox 字段
                            p_idx = int(payload.get("page_idx", max((cur_page or 1) - 1, 0)))  # 推算 0-based 页索引
                            pending_pdf = merge_pdf_source_maps([[{"page_idx": p_idx, "bbox": payload["bbox"]}]])  # 规范化坐标
                        if payload.get("asset_uri"):  # 捕获内容寻址资产 URI
                            pending_asset = str(payload["asset_uri"])  # 暂存至下一个实体块
                except Exception:  # 锚点 JSON 异常时忽略不中断主流程
                    pass  # 容错跳过
                clean_body_lines.append("")  # 用空行占位以 100% 维持行号索引对齐！
                continue  # 处理下一行

            if cur_page is not None:  # 为当前正文行绑定活跃页码
                line_page[idx] = cur_page  # 记录行级页码
            if ln.strip():  # 首个非空实体行认领挂起的块级坐标与视觉资产
                if pending_pdf:  # 存在待认领的 PDF 坐标
                    line_pdf_map[idx] = pending_pdf  # 挂载到该行
                    pending_pdf = []  # 清空暂存避免误挂后续无关块
                if pending_asset:  # 存在待认领的视觉资产 URI
                    line_asset[idx] = pending_asset  # 挂载到该行
                    pending_asset = None  # 清空暂存
            clean_body_lines.append(ln)  # 保留原始正文行

        clean_body_text = "\n".join(clean_body_lines)  # 重建行号对齐的洁净 Markdown 文本

        # 尝试使用 markdown-it-py (gfm-like, 关闭 linkify 外部依赖并开启 html 块解析) 执行真实 AST 解析（对齐 ApeRAG parse_md.py）
        try:  # 优先走标准 AST 解析路径
            from markdown_it import MarkdownIt  # 按需加载 markdown-it-py 解析器

            return self._parse_with_markdown_it(  # 调用 AST Token 遍历器产出精确 Part 流
                md_parser=MarkdownIt("gfm-like", {"linkify": False, "html": True}),  # 零额外依赖启用 GFM 表格、围栏代码与 HTML 块解析
                clean_body_text=clean_body_text,  # 传入行号对齐的洁净正文
                clean_body_lines=clean_body_lines,  # 传入行数组供 map 精确切片
                fm_line_offset=fm_line_offset,  # 传入 Frontmatter 行偏移
                line_page=line_page,  # 传入行级页码映射
                line_pdf_map=line_pdf_map,  # 传入行级 PDF 坐标映射
                line_asset=line_asset,  # 传入行级视觉资产映射
                stats=stats,  # 传入观测统计字典
            )
        except Exception:  # 未安装 markdown-it-py 或异常时退回确定性状态机兜底
            return self._parse_markdown_fallback(  # 执行轻量行级状态机兜底解析
                clean_body_lines=clean_body_lines,  # 传入行号对齐正文行
                fm_line_offset=fm_line_offset,  # 传入 Frontmatter 行偏移
                line_page=line_page,  # 传入行级页码映射
                line_pdf_map=line_pdf_map,  # 传入行级 PDF 坐标映射
                line_asset=line_asset,  # 传入行级视觉资产映射
                stats=stats,  # 传入观测统计字典
            )

    def _parse_with_markdown_it(  # 基于 markdown-it-py Token 流的 AST 块级提取（带 md_nesting 深度防护）
        self,  # 当前切片器实例
        md_parser: Any,  # MarkdownIt("gfm-like") 解析器实例
        clean_body_text: str,  # 行号对齐的正文文本
        clean_body_lines: list[str],  # 行号对齐的正文行数组
        fm_line_offset: int,  # Frontmatter 起始行偏移
        line_page: dict[int, int],  # 行级页码映射
        line_pdf_map: dict[int, list[dict[str, Any]]],  # 行级 PDF 坐标映射
        line_asset: dict[int, str],  # 行级视觉资产映射
        stats: dict[str, int],  # 观测统计计数器
    ) -> list[_IRPart]:  # 返回带精确 md_source_map 与嵌套深度的 Part 流
        """遍历 markdown-it-py 顶层 AST Token，追踪引用块/列表嵌套深度并识别代码/表格/公式/视觉块。"""
        tokens = md_parser.parse(clean_body_text)  # 解析全文生成完整 Markdown AST Token 序列
        parts: list[_IRPart] = []  # 初始化输出 Part 流
        in_ref_section = False  # 追踪参考文献章节状态
        ref_section_level = 0  # 记录参考文献标题级别
        in_toc_section = False  # 追踪目录章节状态
        toc_section_level = 0  # 记录目录标题级别

        def _collect_span_meta(s_line: int, e_line: int) -> tuple[list[int], list[int], list[dict[str, Any]], list[str]]:  # 汇总行区间 [s_line, e_line) 元数据
            """收集区间 [s_line, e_line) 内的全部页码、1-based Markdown 行包络、PDF 坐标与视觉资产。"""
            pages = sorted({line_page[k] for k in range(s_line, e_line) if k in line_page})  # 提取去重页码
            md_map = [fm_line_offset + s_line + 1, fm_line_offset + max(s_line + 1, e_line)]  # 转为 1-based 闭区间行号
            pdf_maps = merge_pdf_source_maps([line_pdf_map.get(k) for k in range(s_line, e_line)])  # 合并区间内全部 PDF 坐标
            assets: list[str] = []  # 初始化视觉资产列表
            for k in range(s_line, e_line):  # 扫描区间内锚点资产
                if k in line_asset and line_asset[k] not in assets:  # 收录块锚点资产 URI
                    assets.append(line_asset[k])  # 保序追加
            return pages, md_map, pdf_maps, assets  # 返回四元组溯源信息

        idx = 0  # Token 游标下标
        total = len(tokens)  # Token 总长度
        while idx < total:  # 顺序消费每一个顶层 AST 块级 Token
            tok = tokens[idx]  # 读取当前 Token

            # 1. 顶层标题块（level == 0 才代表非引用块/非列表内部的真实文档大纲标题！）
            if tok.type == "heading_open" and tok.level == 0 and tok.map:  # 仅捕获顶层 ATX/Setext 标题
                s_line, e_line = tok.map  # 读取起止行区间（0-based 半开）
                h_level = int(tok.tag[1]) if len(tok.tag) == 2 and tok.tag[1].isdigit() else 2  # 从 h1..h6 解析标题级别
                raw_slice = "\n".join(clean_body_lines[s_line:e_line]).strip()  # 原样截取标题行文本
                inline_text = tokens[idx + 1].content.strip() if idx + 1 < total else raw_slice.lstrip("# ")  # 提取纯标题文案
                title_text = raw_slice if _ATX_HEADING_RE.match(raw_slice) else f"{'#' * h_level} {inline_text}"  # 统一规范为 ATX 标题

                # 参考文献与目录章节自动状态切换
                if _REFERENCE_HEADING_RE.match(inline_text):  # 命中参考文献章节头
                    in_ref_section, ref_section_level = True, h_level  # 开启参考文献隔离
                    in_toc_section = False  # 关闭目录隔离
                elif in_ref_section and h_level <= ref_section_level:  # 遇到同级或更高新章节时退出
                    in_ref_section = False  # 恢复正文角色

                if _TOC_HEADING_RE.match(inline_text):  # 命中目录章节头
                    in_toc_section, toc_section_level = True, h_level  # 开启目录隔离
                    in_ref_section = False  # 关闭参考文献隔离
                elif in_toc_section and h_level <= toc_section_level:  # 离开目录章节
                    in_toc_section = False  # 恢复正文角色

                role = self._resolve_role("heading", in_ref_section, in_toc_section)  # 判定角色
                pages, md_map, pdf_maps, assets = _collect_span_meta(s_line, e_line)  # 聚合行区间元数据
                if role is not None and title_text:  # 非 skip 模式则追加标题 Part
                    parts.append(  # 生成顶层 TitlePart（md_nesting=0）
                        _IRPart(  # 构建标题 Part
                            part_type="title",  # 标题块标识
                            content=title_text,  # 规范 ATX 标题文本
                            title_level=h_level,  # 1..6 级深度
                            md_nesting=0,  # 顶层标题，允许触发树层级 Group 划分
                            chunk_role=role,  # 语义角色
                            page_nums=pages,  # 透传页码
                            md_source_map=md_map,  # 透传 1-based 行包络
                            pdf_source_map=pdf_maps,  # 透传 PDF bbox
                            asset_uris=assets,  # 透传资产
                        )
                    )
                elif role is None:  # 跳过计数
                    stats["skipped_aux_blocks"] += 1  # 记录跳过块数
                # 跳至对应的 heading_close 之后
                while idx < total and tokens[idx].type != "heading_close":  # 跳过内部 inline Token
                    idx += 1  # 前移游标
                idx += 1  # 越过 heading_close
                continue  # 处理下一个顶层块

            # 2. 顶层围栏代码块 / 缩进代码块（强原子保护）
            if tok.type in {"fence", "code_block"} and tok.level == 0 and tok.map:  # 命中顶层代码块
                s_line, e_line = tok.map  # 获取精确行区间
                raw_slice = "\n".join(clean_body_lines[s_line:e_line]).strip()  # 保留完整围栏与代码缩进
                role = self._resolve_role("code", in_ref_section, in_toc_section)  # 判定语义角色
                pages, md_map, pdf_maps, assets = _collect_span_meta(s_line, e_line)  # 收集溯源元数据
                if role is not None and raw_slice:  # 非 skip 时入列
                    parts.append(  # 封装为强原子代码块 Part
                        _IRPart(  # 构建代码块 Part
                            part_type="code",  # 标记为代码块
                            content=raw_slice,  # 保留完整围栏代码块
                            md_nesting=0,  # 顶层块
                            chunk_role=role,  # 语义角色
                            page_nums=pages,  # 页码
                            md_source_map=md_map,  # 行号包络
                            pdf_source_map=pdf_maps,  # PDF bbox
                            asset_uris=assets,  # 资产
                            atomic=True,  # 强原子标志，保障 0 未闭合围栏
                        )
                    )
                idx += 1  # 消费当前单个 Token
                continue  # 处理下一个 Token

            # 3. 顶层 GFM 表格（table_open .. table_close）
            if tok.type == "table_open" and tok.level == 0 and tok.map:  # 命中顶层 GFM 管道表
                s_line, e_line = tok.map  # 读取整张表格的行范围
                raw_slice = "\n".join(clean_body_lines[s_line:e_line]).strip()  # 抽取完整表格源码
                role = self._resolve_role("table", in_ref_section, in_toc_section)  # 判定角色
                pages, md_map, pdf_maps, assets = _collect_span_meta(s_line, e_line)  # 聚合行区间元数据
                if role is not None and raw_slice:  # 非 skip 时按预算切表并每片重贴表头
                    parts.extend(  # 展开自包含表头的表格 Part 列表
                        self._split_simple_md_table_part(  # 调用表格分片器
                            raw_table=raw_slice,  # 完整表格源码
                            role=role,  # 语义角色
                            section_path="",  # 章节路径将在装箱阶段统一回填
                            page_nums=pages,  # 页码
                            md_source_map=md_map,  # 行号包络
                            pdf_source_map=pdf_maps,  # PDF bbox
                            asset_uris=assets,  # 资产
                        )
                    )
                while idx < total and not (tokens[idx].type == "table_close" and tokens[idx].level == 0):  # 跳过表内所有单元格 Token
                    idx += 1  # 前移游标
                idx += 1  # 越过 table_close
                continue  # 处理下一块

            # 4. 顶层引用块（blockquote_open .. blockquote_close）：保护引用块内的 `> ## 标题` 不误切大纲，同时支持绑定前置图片为 VLM 摘要！
            if tok.type == "blockquote_open" and tok.level == 0 and tok.map:  # 命中顶层引用块
                s_line, e_line = tok.map  # 获取整段引用块行区间
                raw_slice = "\n".join(clean_body_lines[s_line:e_line]).strip()  # 保留完整 `>` 引用块正文
                role = self._resolve_role("text", in_ref_section, in_toc_section)  # 判定角色
                pages, md_map, pdf_maps, assets = _collect_span_meta(s_line, e_line)  # 聚合元数据
                if role is not None and raw_slice:  # 非 skip 模式处理
                    if (  # 检测是否为紧跟在图片后面的 VLM 视觉理解摘要引用块
                        self.bind_visual_blocks  # 开启图文绑定
                        and parts  # 存在前置块
                        and parts[-1].part_type == "visual_compound"  # 前置块为视觉块
                        and parts[-1].chunk_role == role  # 角色一致
                        and _VISUAL_CAPTION_RE.match(raw_slice)  # 命中 VLM 摘要或图注特征
                    ):
                        self._merge_into_visual_part(parts[-1], raw_slice, pages, md_map, pdf_maps, assets)  # 原子并入前置视觉块
                        stats["visual_captions_bound"] += 1  # 累加视觉绑定统计
                    else:  # 普通引用块（即便里面有 `> ## Prompt` 也因 md_nesting=1 绝不会被误当成文档大纲标题！）
                        parts.append(  # 封装为带 md_nesting=1 保护标记的文本 Part
                            _IRPart(  # 构建引用块 Part
                                part_type="text",  # 归类为正文块而非标题
                                content=raw_slice,  # 保留完整引用块原文
                                md_nesting=1,  # 显式标记位于引用嵌套层，防误切大纲
                                chunk_role=role,  # 语义角色
                                page_nums=pages,  # 页码
                                md_source_map=md_map,  # 行号包络
                                pdf_source_map=pdf_maps,  # PDF bbox
                                asset_uris=assets,  # 资产
                            )
                        )
                while idx < total and not (tokens[idx].type == "blockquote_close" and tokens[idx].level == 0):  # 跳过引用块内部所有嵌套 Token（含嵌套标题）
                    idx += 1  # 前移游标
                idx += 1  # 越过 blockquote_close
                continue  # 处理下一块

            # 5. 顶层 HTML 块（专门识别并原子保护复杂合并单元格 HTML <table>）
            if tok.type == "html_block" and tok.level == 0 and tok.map:  # 命中原始 HTML 块
                s_line, e_line = tok.map  # 读取行范围
                raw_slice = "\n".join(clean_body_lines[s_line:e_line]).strip()  # 提取原始 HTML 块正文
                role = self._resolve_role("table" if _HTML_TABLE_OPEN_RE.search(raw_slice) else "text", in_ref_section, in_toc_section)  # 判定角色
                pages, md_map, pdf_maps, assets = _collect_span_meta(s_line, e_line)  # 收集元数据
                if role is not None and raw_slice:  # 非 skip 模式处理
                    if _HTML_TABLE_OPEN_RE.search(raw_slice):  # 命中 HTML 表格
                        t_info = classify_table_complexity(raw_slice)  # 判定 HTML 表格复杂度
                        if t_info["is_complex"]:  # 记录复杂 HTML 表保护计数
                            stats["complex_html_tables"] += 1  # 累加计数
                        content_text = raw_slice  # 默认保留原表
                        if t_info["is_complex"] and self.token_counter.count(raw_slice) > self.max_tokens:  # 超长复杂表补齐结构摘要头
                            content_text = f"{_extract_html_table_summary(raw_slice)}\n{raw_slice}"  # 注入表头概览前缀
                        parts.append(  # 封装为强原子表格 Part
                            _IRPart(  # 构建 HTML 表格 Part
                                part_type="table",  # 标记为表格
                                content=content_text,  # 写入完整 HTML 表格
                                md_nesting=0,  # 顶层块
                                chunk_role=role,  # 语义角色
                                page_nums=pages,  # 页码
                                md_source_map=md_map,  # 行号包络
                                pdf_source_map=pdf_maps,  # PDF bbox
                                asset_uris=assets,  # 资产
                                atomic=True,  # 复杂/HTML 表整体原子保护
                                extra={**t_info, "table_header_repeated": False},  # 写入复杂度诊断
                            )
                        )
                    else:  # 普通 HTML 注释或非表格标记，清洗后作为普通文本保留
                        cleaned_html = strip_rag_comments(raw_slice)  # 清洗可能残留的注释
                        if cleaned_html:  # 非空时追加
                            parts.append(  # 构建普通文本 Part
                                _IRPart(  # 封装 HTML 片段
                                    part_type="text",  # 标记为普通文本
                                    content=cleaned_html,  # 清洗后正文
                                    chunk_role=role,  # 语义角色
                                    page_nums=pages,  # 页码
                                    md_source_map=md_map,  # 行号包络
                                    pdf_source_map=pdf_maps,  # PDF bbox
                                    asset_uris=assets,  # 资产
                                )
                            )
                idx += 1  # 消费当前 HTML Token
                continue  # 处理下一块

            # 6. 顶层有序/无序列表（bullet_list_open / ordered_list_open）与普通段落（paragraph_open）
            if tok.type in {"paragraph_open", "bullet_list_open", "ordered_list_open"} and tok.level == 0 and tok.map:  # 命中顶层段落或列表
                close_type = tok.type.replace("_open", "_close")  # 计算对应的闭合 Token 类型名
                s_line, e_line = tok.map  # 获取起止行范围
                raw_slice = "\n".join(clean_body_lines[s_line:e_line]).strip()  # 提取原文片段
                # 检测跨行 $$ ... $$ 公式块（markdown-it-py gfm-like 默认把公式当作普通段落，需显式识别防截断）
                if raw_slice.startswith("$$") and not raw_slice.endswith("$$"):  # 若公式块横跨空行，向前扩展直至配对闭合 $$
                    while idx + 1 < total and not raw_slice.endswith("$$"):  # 向后吸收剩余公式行
                        idx += 1  # 推进 Token 游标
                        if tokens[idx].map:  # 更新结束行号
                            e_line = max(e_line, tokens[idx].map[1])  # 扩展行区间上界
                            raw_slice = "\n".join(clean_body_lines[s_line:e_line]).strip()  # 重新截取完整公式块

                role = self._resolve_role("text", in_ref_section, in_toc_section)  # 判定角色
                pages, md_map, pdf_maps, assets = _collect_span_meta(s_line, e_line)  # 聚合元数据
                for img_uri in _IMAGE_MD_RE.findall(raw_slice):  # 抽取段落内嵌的图片链接
                    if img_uri and img_uri not in assets:  # 去重收录
                        assets.append(img_uri)  # 登记图片资产

                if role is not None and raw_slice:  # 非 skip 模式分类生成对应 Part
                    if _HTML_TABLE_OPEN_RE.search(raw_slice):  # 兼容 markdown-it-py (gfm-like, html=False) 将 <table> 归为段落的场景
                        t_info = classify_table_complexity(raw_slice)  # 判定 HTML 表格复杂度
                        if t_info["is_complex"]:  # 记录复杂合并单元格 HTML 表保护计数
                            stats["complex_html_tables"] += 1  # 累加计数
                        content_text = raw_slice  # 默认保留原表
                        if t_info["is_complex"] and self.token_counter.count(raw_slice) > self.max_tokens:  # 超预算复杂表补加维度摘要头
                            content_text = f"{_extract_html_table_summary(raw_slice)}\n{raw_slice}"  # 注入零成本表头摘要
                        parts.append(  # 封装为强原子 HTML 表格 Part
                            _IRPart(  # 构建表格 Part
                                part_type="table",  # 标记为表格
                                content=content_text,  # 写入完整 HTML 表格
                                md_nesting=0,  # 顶层块
                                chunk_role=role,  # 语义角色
                                page_nums=pages,  # 页码
                                md_source_map=md_map,  # 行号包络
                                pdf_source_map=pdf_maps,  # PDF bbox
                                asset_uris=assets,  # 资产
                                atomic=True,  # 严禁拆行避免破坏合并单元格语义
                                extra={**t_info, "table_header_repeated": False},  # 写入复杂度诊断
                            )
                        )
                    elif raw_slice.startswith("$$") and raw_slice.endswith("$$"):  # 块级数学公式强原子保护
                        parts.append(  # 封装为 formula 原子块
                            _IRPart(  # 构建公式 Part
                                part_type="formula",  # 标记为公式
                                content=raw_slice,  # 完整公式文本
                                chunk_role=role,  # 语义角色
                                page_nums=pages,  # 页码
                                md_source_map=md_map,  # 行号包络
                                pdf_source_map=pdf_maps,  # PDF bbox
                                asset_uris=assets,  # 资产
                                atomic=True,  # 禁止内部截断公式
                            )
                        )
                    elif self.bind_visual_blocks and _IMAGE_MD_RE.search(raw_slice):  # 包含 Markdown 图片链接，启动复合视觉原子块
                        stats["visual_compound_blocks"] += 1  # 累加复合视觉块计数
                        parts.append(  # 封装为 visual_compound 原子块，准备吸收紧随其后的 VLM 摘要或图注
                            _IRPart(  # 构建复合视觉 Part
                                part_type="visual_compound",  # 标记为复合视觉原子块
                                content=raw_slice,  # 包含图片链接及同段说明
                                chunk_role=role,  # 语义角色
                                page_nums=pages,  # 页码
                                md_source_map=md_map,  # 行号包络
                                pdf_source_map=pdf_maps,  # PDF bbox
                                asset_uris=assets,  # 关联图片路径/URI
                                atomic=True,  # 禁止拆散图文
                                extra={"visual_bound": True},  # 视觉绑定标记
                            )
                        )
                    elif (  # 若本段是紧接在图片块后的图注/表注/VLM 摘要，直接原地原子绑定
                        self.bind_visual_blocks  # 开启图文绑定
                        and parts  # 存在前置块
                        and parts[-1].part_type == "visual_compound"  # 前置块为视觉原子块
                        and parts[-1].chunk_role == role  # 角色一致
                        and _VISUAL_CAPTION_RE.match(raw_slice)  # 命中图注或摘要前缀
                    ):
                        self._merge_into_visual_part(parts[-1], raw_slice, pages, md_map, pdf_maps, assets)  # 原子合并进视觉块
                        stats["visual_captions_bound"] += 1  # 累加绑定计数
                    else:  # 常规文本段落或列表块
                        parts.append(  # 封装为常规文本 Part
                            _IRPart(  # 构建文本 Part
                                part_type="text",  # 标记为文本块
                                content=raw_slice,  # 段落/列表原文
                                chunk_role=role,  # 语义角色
                                page_nums=pages,  # 页码
                                md_source_map=md_map,  # 行号包络
                                pdf_source_map=pdf_maps,  # PDF bbox
                                asset_uris=assets,  # 资产
                                atomic=False,  # 允许超预算时走 11 级引号感知切分
                            )
                        )

                while idx < total and not (tokens[idx].type == close_type and tokens[idx].level == 0):  # 跳过容器内部嵌套 Token
                    idx += 1  # 前移游标
                idx += 1  # 越过闭合 Token
                continue  # 处理下一块

            idx += 1  # 跳过水平分隔线 hr 等非内容装饰 Token

        return parts  # 返回 AST 提取的全部有序 Part 流

    def _parse_markdown_fallback(  # 无 markdown-it-py 时的零依赖兜底行状态机解析器
        self,  # 当前切片器实例
        clean_body_lines: list[str],  # 行号对齐的正文行数组
        fm_line_offset: int,  # Frontmatter 行偏移
        line_page: dict[int, int],  # 行级页码映射
        line_pdf_map: dict[int, list[dict[str, Any]]],  # 行级 PDF 坐标映射
        line_asset: dict[int, str],  # 行级视觉资产映射
        stats: dict[str, int],  # 观测统计计数器
    ) -> list[_IRPart]:  # 返回兜底提取的有序 Part 流
        """零依赖行状态机兜底解析器：在未安装 markdown-it-py 环境下仍保持核心语义保护能力。"""
        parts: list[_IRPart] = []  # 初始化 Part 列表
        n = len(clean_body_lines)  # 正文总行数
        i = 0  # 当前扫描行号
        para_buf: list[tuple[int, str]] = []  # 缓存当前段落的 (行号, 行文本)
        in_ref_section = False  # 参考文献章节标记
        ref_level = 0  # 参考文献标题级别
        in_toc_section = False  # 目录章节标记
        toc_level = 0  # 目录标题级别

        def flush_para() -> None:  # 刷出累积的普通段落或视觉复合块
            nonlocal para_buf  # 声明重置段落缓冲
            if not para_buf:  # 缓冲为空直接跳过
                return  # 无内容刷出
            s_ln, e_ln = para_buf[0][0], para_buf[-1][0] + 1  # 计算段落起止行区间
            txt = "\n".join(x[1] for x in para_buf).strip()  # 拼接段落文本
            para_buf = []  # 清空缓存
            if not txt:  # 跳过纯空段
                return  # 无需输出
            role = self._resolve_role("text", in_ref_section, in_toc_section)  # 判定语义角色
            if role is None:  # skip 模式丢弃
                stats["skipped_aux_blocks"] += 1  # 累加计数
                return  # 跳过
            pages = sorted({line_page[k] for k in range(s_ln, e_ln) if k in line_page})  # 收集页码
            md_map = [fm_line_offset + s_ln + 1, fm_line_offset + e_ln]  # 构造 1-based 行包络
            pdf_maps = merge_pdf_source_maps([line_pdf_map.get(k) for k in range(s_ln, e_ln)])  # 合并 PDF 坐标
            assets = [line_asset[k] for k in range(s_ln, e_ln) if k in line_asset]  # 收集锚点资产
            for uri in _IMAGE_MD_RE.findall(txt):  # 抽取内嵌图片链接
                if uri not in assets:  # 去重收录
                    assets.append(uri)  # 加入资产清单
            if self.bind_visual_blocks and _IMAGE_MD_RE.search(txt):  # 图片段作为视觉原子块
                stats["visual_compound_blocks"] += 1  # 累加视觉块统计
                parts.append(_IRPart(part_type="visual_compound", content=txt, chunk_role=role, page_nums=pages, md_source_map=md_map, pdf_source_map=pdf_maps, asset_uris=assets, atomic=True, extra={"visual_bound": True}))  # 入列视觉原子块
            elif self.bind_visual_blocks and parts and parts[-1].part_type == "visual_compound" and parts[-1].chunk_role == role and _VISUAL_CAPTION_RE.match(txt):  # 紧邻图注/摘要原地绑定
                self._merge_into_visual_part(parts[-1], txt, pages, md_map, pdf_maps, assets)  # 合并进视觉块
                stats["visual_captions_bound"] += 1  # 累加绑定计数
            else:  # 普通段落或引用块
                nesting = 1 if txt.lstrip().startswith(">") else 0  # 简易标记引用块嵌套深度
                parts.append(_IRPart(part_type="text", content=txt, md_nesting=nesting, chunk_role=role, page_nums=pages, md_source_map=md_map, pdf_source_map=pdf_maps, asset_uris=assets))  # 入列正文块

        while i < n:  # 逐行扫描正文
            ln = clean_body_lines[i]  # 当前原始行
            st = ln.strip()  # 去除首尾空白
            if st.startswith("```") or st.startswith("~~~"):  # 围栏代码块保护
                flush_para()  # 先刷前段
                fence = st[:3]  # 记录围栏标记
                start_i = i  # 记录起始行
                buf = [ln]  # 收集代码行
                i += 1  # 进入代码内部
                while i < n:  # 直至闭合围栏
                    buf.append(clean_body_lines[i])  # 原样保留
                    if clean_body_lines[i].strip().startswith(fence):  # 命中闭合围栏
                        i += 1  # 越过闭合行
                        break  # 结束代码块采集
                    i += 1  # 前移
                role = self._resolve_role("code", in_ref_section, in_toc_section)  # 判定角色
                if role is not None:  # 入列强原子代码块
                    parts.append(_IRPart(part_type="code", content="\n".join(buf).strip(), chunk_role=role, md_source_map=[fm_line_offset + start_i + 1, fm_line_offset + i], atomic=True))  # 写入代码 Part
                continue  # 继续扫描
            if st.startswith("$$"):  # 块级公式保护
                flush_para()  # 先刷前段
                start_i = i  # 记录起始行
                if st.endswith("$$") and len(st) > 4:  # 单行公式
                    i += 1  # 越过该行
                    body_math = st  # 公式内容
                else:  # 多行公式
                    buf = [ln]  # 收集公式行
                    i += 1  # 进入公式正文
                    while i < n:  # 直到结束 $$
                        buf.append(clean_body_lines[i])  # 追加公式行
                        if clean_body_lines[i].strip().endswith("$$"):  # 命中闭合
                            i += 1  # 越过闭合行
                            break  # 退出
                        i += 1  # 前移
                    body_math = "\n".join(buf).strip()  # 拼接多行公式
                role = self._resolve_role("formula", in_ref_section, in_toc_section)  # 判定角色
                if role is not None:  # 入列强原子公式块
                    parts.append(_IRPart(part_type="formula", content=body_math, chunk_role=role, md_source_map=[fm_line_offset + start_i + 1, fm_line_offset + i], atomic=True))  # 写入公式 Part
                continue  # 继续扫描
            if not ln.lstrip().startswith(">"):  # 仅对非引用块行匹配顶层标题（防 `> ## Prompt` 误切）
                hm = _ATX_HEADING_RE.match(st)  # 匹配 ATX 标题
                if hm:  # 命中顶层标题
                    flush_para()  # 先刷前段
                    lv = len(hm.group(1))  # 标题级别
                    pure = hm.group(2).strip()  # 纯标题文案
                    if _REFERENCE_HEADING_RE.match(pure):  # 参考文献章节状态机
                        in_ref_section, ref_level, in_toc_section = True, lv, False  # 进入参考文献区
                    elif in_ref_section and lv <= ref_level:  # 退出参考文献区
                        in_ref_section = False  # 恢复正文
                    if _TOC_HEADING_RE.match(pure):  # 目录章节状态机
                        in_toc_section, toc_level, in_ref_section = True, lv, False  # 进入目录区
                    elif in_toc_section and lv <= toc_level:  # 退出目录区
                        in_toc_section = False  # 恢复正文
                    role = self._resolve_role("heading", in_ref_section, in_toc_section)  # 判定角色
                    if role is not None:  # 入列标题 Part
                        parts.append(_IRPart(part_type="title", content=st, title_level=lv, md_nesting=0, chunk_role=role, md_source_map=[fm_line_offset + i + 1, fm_line_offset + i + 1]))  # 写入标题 Part
                    i += 1  # 前移
                    continue  # 继续扫描
            if _HTML_TABLE_OPEN_RE.search(st):  # 兜底状态机同样识别并原子保护复杂 HTML 表格
                flush_para()  # 先刷前段
                start_i = i  # 记录起始行
                h_buf = [ln]  # 收集 HTML 表格行
                depth = len(_HTML_TABLE_OPEN_RE.findall(ln)) - len(_HTML_TABLE_CLOSE_RE.findall(ln))  # 追踪嵌套深度
                i += 1  # 前移
                while i < n and depth > 0:  # 收集直至最外层 </table> 闭合
                    h_buf.append(clean_body_lines[i])  # 追加表格行
                    depth += len(_HTML_TABLE_OPEN_RE.findall(clean_body_lines[i]))  # 累加开标签
                    depth -= len(_HTML_TABLE_CLOSE_RE.findall(clean_body_lines[i]))  # 递减闭标签
                    i += 1  # 前移
                raw_html = "\n".join(h_buf).strip()  # 拼接完整 HTML 表格
                role = self._resolve_role("table", in_ref_section, in_toc_section)  # 判定角色
                if role is not None and raw_html:  # 非 skip 模式封装为原子表格 Part
                    t_info = classify_table_complexity(raw_html)  # 判定复杂度
                    if t_info["is_complex"]:  # 统计复杂表保护次数
                        stats["complex_html_tables"] += 1  # 累加计数
                    c_txt = f"{_extract_html_table_summary(raw_html)}\n{raw_html}" if (t_info["is_complex"] and self.token_counter.count(raw_html) > self.max_tokens) else raw_html  # 超预算补维度摘要
                    parts.append(_IRPart(part_type="table", content=c_txt, chunk_role=role, md_source_map=[fm_line_offset + start_i + 1, fm_line_offset + i], atomic=True, extra={**t_info, "table_header_repeated": False}))  # 写入原子表格 Part
                continue  # 继续扫描
            if _TABLE_ROW_RE.match(ln):  # 管道表格块
                flush_para()  # 先刷前段
                start_i = i  # 记录表格起始行
                t_lines = [st]  # 收集表格行
                i += 1  # 探测连续行
                while i < n and _TABLE_ROW_RE.match(clean_body_lines[i]):  # 连续收集表格行
                    t_lines.append(clean_body_lines[i].strip())  # 追加表格行
                    i += 1  # 前移
                role = self._resolve_role("table", in_ref_section, in_toc_section)  # 判定角色
                if role is not None:  # 按预算分片重贴表头
                    parts.extend(self._split_simple_md_table_part("\n".join(t_lines), role, "", [], [fm_line_offset + start_i + 1, fm_line_offset + i], [], []))  # 展开表格 Part
                continue  # 继续扫描
            if not st:  # 空行刷出段落
                flush_para()  # 刷出段落缓冲
                i += 1  # 跳过空行
                continue  # 继续扫描
            para_buf.append((i, ln))  # 累积普通文本行
            i += 1  # 前移
        flush_para()  # 刷出末尾段落
        return parts  # 返回兜底提取结果

    def _resolve_role(self, block_type: str, in_ref_section: bool, in_toc_section: bool) -> str | None:  # 统一判定块的隔离或丢弃角色
        """根据块语义类型与当前章节状态，返回 'standard' / 'reference' / 'toc'，或返回 None 表示跳过丢弃。"""
        is_ref = block_type in {"reference", "reference_list", "bibliography"} or in_ref_section  # 判断是否属于参考文献
        if is_ref:  # 按 reference_mode 分流处理
            if self.reference_mode == "skip":  # 丢弃模式返回 None
                return None  # 过滤参考文献块
            return "reference" if self.reference_mode == "isolate" else "standard"  # 隔离或按普通正文保留

        is_toc = block_type in {"index", "toc", "table_of_contents"} or in_toc_section  # 判断是否属于目录块
        if is_toc:  # 按 toc_mode 分流处理
            if self.toc_mode == "skip":  # 丢弃模式返回 None
                return None  # 过滤目录块
            return "toc" if self.toc_mode == "isolate" else "standard"  # 隔离或按普通正文保留

        return "standard"  # 其余全部归为标准正文切片

    @staticmethod  # 工具静态方法：将紧邻的图注/VLM 摘要合并进前置视觉原子块
    def _merge_into_visual_part(  # 执行图文原子绑定与双向坐标合并
        visual_part: _IRPart,  # 目标复合视觉原子块（原地更新）
        caption_text: str,  # 紧邻的图注、脚注或 VLM 视觉摘要文本
        page_nums: list[int],  # 附加页码
        md_source_map: list[int] | None,  # 附加 Markdown 行区间
        pdf_source_map: list[dict[str, Any]],  # 附加 PDF 坐标列表
        asset_uris: list[str],  # 附加视觉资产 URI
    ) -> None:  # 原地修改无返回值
        """将紧邻图注/VLM 摘要原地并入前置视觉块，并同步合并页码、SourceMap 与资产列表。"""
        visual_part.content = f"{visual_part.content}\n\n{caption_text}".strip()  # 合并为同一视觉原子正文
        visual_part._tokens_cache = None  # 内容已更新，立即失效 Token 缓存
        visual_part.page_nums = sorted(set(visual_part.page_nums + page_nums))  # 合并页码并去重排序
        visual_part.md_source_map = merge_md_source_maps([visual_part.md_source_map, md_source_map])  # 扩展 Markdown 行号包络
        visual_part.pdf_source_map = merge_pdf_source_maps([visual_part.pdf_source_map, pdf_source_map])  # 合并多页 PDF bbox 并集
        for uri in asset_uris:  # 合并去重视觉资产 URI
            if uri and uri not in visual_part.asset_uris:  # 避免重复记录
                visual_part.asset_uris.append(uri)  # 追加新资产 URI
        visual_part.extra["visual_bound"] = True  # 显式标记已完成图文绑定

    def _split_simple_md_table_part(  # 简单 GFM 管道表：超预算按行分片且每片自动重贴表头+分隔线
        self,  # 当前切片器实例
        raw_table: str,  # 完整管道表格文本
        role: str,  # 语义角色
        section_path: str,  # 章节路径
        page_nums: list[int],  # 页码集合
        md_source_map: list[int] | None,  # Markdown 行号区间
        pdf_source_map: list[dict[str, Any]],  # PDF bbox 列表
        asset_uris: list[str],  # 关联视觉资产
    ) -> list[_IRPart]:  # 返回一个或多个自包含表头的表格 Part
        """处理简单 Markdown 管道表：预算内整表原子保留，超长按行切批并每片重贴表头+分隔线。"""
        table_lines = [ln.strip() for ln in raw_table.splitlines() if ln.strip()]  # 清理空行获取有效表格行
        full_table = "\n".join(table_lines)  # 组装完整表格文本
        if (  # 不需拆表或非规范双行表头结构时整体原子保留
            not self.split_large_tables
            or self.token_counter.count(full_table) <= self.max_tokens
            or len(table_lines) < 3
            or not _TABLE_SEP_RE.match(table_lines[1])
        ):
            return [  # 返回整表原子 Part
                _IRPart(  # 构建整表 Part
                    part_type="table",  # 标记为表格
                    content=full_table,  # 保留完整表格正文
                    chunk_role=role,  # 透传角色
                    section_path=section_path,  # 透传路径
                    page_nums=list(page_nums),  # 拷贝页码列表
                    md_source_map=list(md_source_map) if md_source_map else None,  # 拷贝行号包络
                    pdf_source_map=list(pdf_source_map),  # 拷贝 PDF 坐标
                    asset_uris=list(asset_uris),  # 拷贝资产清单
                    atomic=True,  # 预算内整表禁止再拆
                    extra={"table_format": "markdown", "table_type": "simple_markdown", "table_header_repeated": False},  # 记录表格属性
                )
            ]

        header_lines = table_lines[:2]  # 锁定第 1 行表头 + 第 2 行对齐分隔线
        data_rows = table_lines[2:]  # 其余全部数据行
        header_tokens = self.token_counter.count("\n".join(header_lines))  # 计算表头本身开销
        row_budget = max(40, self.max_tokens - header_tokens - 30)  # 为双前缀留出 30 Token 安全缓冲

        out: list[_IRPart] = []  # 收集所有带重复表头的子表 Part
        batch: list[str] = []  # 当前数据行批缓存
        batch_tok = 0  # 当前批次数据行累计 Token 数
        for row in data_rows:  # 逐行装桶
            r_tok = self.token_counter.count(row)  # 统计当前数据行 Token
            if batch and batch_tok + r_tok > row_budget:  # 装入该行将超预算时先刷出当前子表
                sub_text = "\n".join(header_lines + batch)  # 顶部重贴表头与分隔线，杜绝无头残表
                out.append(  # 封装子表 Part（打标 splitted=True 触发防污染隔离）
                    _IRPart(  # 构建子表格 Part
                        part_type="table",  # 表格类型
                        content=sub_text,  # 自包含表头子表正文
                        chunk_role=role,  # 透传角色
                        section_path=section_path,  # 透传路径
                        page_nums=list(page_nums),  # 透传页码
                        md_source_map=list(md_source_map) if md_source_map else None,  # 透传行包络
                        pdf_source_map=list(pdf_source_map),  # 透传 PDF bbox
                        asset_uris=list(asset_uris),  # 透传资产
                        splitted=True,  # 标记为拆分子表，防与其他段落混拼
                        atomic=True,  # 子表不再二次拆分
                        extra={"table_format": "markdown", "table_type": "simple_markdown", "table_header_repeated": True, "sub_table_part": len(out) + 1},  # 标记重贴表头状态
                    )
                )
                batch = [row]  # 开启下一批数据行
                batch_tok = r_tok  # 重置累计 Token
            else:  # 仍在预算内继续装批
                batch.append(row)  # 追加数据行
                batch_tok += r_tok  # 累加 Token 计数

        if batch:  # 刷出末尾最后一批数据行
            sub_text = "\n".join(header_lines + batch)  # 补齐表头与分隔线
            out.append(  # 封装末尾子表 Part
                _IRPart(  # 构建末尾子表 Part
                    part_type="table",  # 表格类型
                    content=sub_text,  # 自包含表头正文
                    chunk_role=role,  # 透传角色
                    section_path=section_path,  # 透传路径
                    page_nums=list(page_nums),  # 透传页码
                    md_source_map=list(md_source_map) if md_source_map else None,  # 透传行包络
                    pdf_source_map=list(pdf_source_map),  # 透传 PDF bbox
                    asset_uris=list(asset_uris),  # 透传资产
                    splitted=len(out) > 0,  # 发生拆片时标记防污染隔离
                    atomic=True,  # 禁止再拆
                    extra={"table_format": "markdown", "table_type": "simple_markdown", "table_header_repeated": len(out) > 0, "sub_table_part": len(out) + 1},  # 记录分片序号
                )
            )
        return out  # 返回全部子表 Part 列表

    def _to_groups(self, parts: list[_IRPart], doc: ChunkDocument) -> list[_IRGroup]:  # ApeRAG 不变量 1 & 4：仅顶层标题开启新组并计算完整面包屑栈
        """将有序 Part 流按顶层标题（md_nesting == 0）划分为初始树层级 Group，同时维护精确标题栈路径。"""
        groups: list[_IRGroup] = []  # 初始 Group 列表
        heading_stack: list[tuple[int, str]] = []  # 维护活跃的 (标题级别, 标题文本) 栈
        cur_group: _IRGroup | None = None  # 当前正在累积的 Group

        def active_path() -> str:  # 获取当前章节面包屑路径
            if not heading_stack:  # 无标题时回退源文件名
                return doc.source_name  # 返回文件名兜底
            return " > ".join(t for _, t in heading_stack)  # 以 > 串联各级标题

        for p in parts:  # 顺序遍历所有 Part
            # 借鉴 ApeRAG：仅当 md_nesting == 0 的顶层标题才更新标题栈并切分新 Group
            if p.part_type == "title" and p.md_nesting == 0:  # 命中真实顶层大纲标题
                pure_title = re.sub(r"^#{1,6}\s+", "", p.content).strip()  # 去除井号提取纯标题名
                while heading_stack and heading_stack[-1][0] >= p.title_level:  # 弹出同级及更深旧标题
                    heading_stack.pop()  # 退栈保持严格树结构
                heading_stack.append((p.title_level, pure_title))  # 压入当前新标题
                p.section_path = active_path()  # 回填完整层级面包屑路径
                cur_group = _IRGroup(title_level=p.title_level, chunk_role=p.chunk_role, parts=[p])  # 开启以该标题为首的新 Group
                groups.append(cur_group)  # 收录新组
                continue  # 处理下一个 Part

            # 非标题块：回填当前活跃标题路径；若角色发生变化（如进入 reference）则强制开启新 Group 隔离
            if not p.section_path:  # 若上游未预填 section_path 则补齐当前活跃标题路径
                p.section_path = active_path()  # 继承标题栈路径
            if cur_group is None or cur_group.chunk_role != p.chunk_role:  # 尚无组或角色切换时新建 Group 防止跨角色串味
                cur_group = _IRGroup(title_level=0, chunk_role=p.chunk_role, parts=[])  # 开启隔离 Group
                groups.append(cur_group)  # 收录新组
            cur_group.parts.append(p)  # 将内容 Part 追加至当前组
            cur_group.invalidate_tokens()  # 失效组 Token 缓存

        return groups  # 返回初始树层级 Group 序列

    def _merge_consecutive_title_groups(self, groups: list[_IRGroup], stats: dict[str, int]) -> list[_IRGroup]:  # ApeRAG 不变量 1：吞并连续纯标题组消灭孤儿标题
        """借鉴 ApeRAG _merge_consecutive_title_groups：合并连续纯标题组并吸收紧邻首个正文组，彻底消灭孤儿标题。"""
        if not groups:  # 空组直接返回
            return []  # 无组可合并

        merged: list[_IRGroup] = []  # 收集处理后的无孤儿标题 Group 序列
        i = 0  # 扫描游标
        n = len(groups)  # 总组数
        while i < n:  # 顺序检查每个 Group
            cur = groups[i]  # 当前待检查组
            if not cur.is_pure_title():  # 已经包含正文的普通组直接保留
                merged.append(cur)  # 追加到输出列表
                i += 1  # 前移游标
                continue  # 处理下一组

            # 当前组是纯标题组：贪心吞并后续向下递进（level 递增或同级）的连续纯标题组
            combined_parts = list(cur.parts)  # 复制当前标题 Part 列表
            highest_level = cur.title_level  # 记录最顶层（数字最小）的标题级别
            last_title_level = cur.title_level  # 追踪最近吸收的标题级别
            role = cur.chunk_role  # 锁定语义角色，禁止跨角色吞并
            j = i + 1  # 探测后续组下标

            while j < n and groups[j].is_pure_title() and groups[j].chunk_role == role:  # 连续纯标题探测
                nxt = groups[j]  # 候选下一纯标题组
                if nxt.title_level < last_title_level:  # 遇到更高级别标题（如 H3 后出现 H2）说明进入新大章，立即停止吞并
                    break  # 保持大章边界清晰
                combined_parts.extend(nxt.parts)  # 吸收子级或同级连续标题
                highest_level = min(highest_level, nxt.title_level)  # 保持最高层级（最小数字）
                last_title_level = nxt.title_level  # 更新末级标题深度
                stats["orphan_titles_absorbed"] += 1  # 记录消除的孤儿标题数
                j += 1  # 继续探测

            # 紧随其后若是同角色且非更高大章的正文组，顺手将其并入形成“标题+正文”完整组
            if j < n and not groups[j].is_pure_title() and groups[j].chunk_role == role:  # 存在紧邻正文组
                nxt = groups[j]  # 读取首个紧邻正文组
                if nxt.title_level == 0 or nxt.title_level >= last_title_level:  # 仅向下或同级吸收正文，绝不跨大章吞并
                    combined_parts.extend(nxt.parts)  # 将标题与首个正文组合为完整语义组
                    stats["orphan_titles_absorbed"] += 1  # 记录消除的孤儿标题数
                    j += 1  # 游标越过已吸收的正文组

            new_grp = _IRGroup(title_level=highest_level, chunk_role=role, parts=combined_parts)  # 构造吸收后的新 Group
            merged.append(new_grp)  # 收录新组
            i = j  # 游标推进至下一未处理组

        # 极端边界处理：若文档末尾残留一个无后续正文的孤儿纯标题组，尝试并入前一个同角色组避免输出空壳废片
        if len(merged) >= 2 and merged[-1].is_pure_title() and merged[-1].chunk_role == merged[-2].chunk_role:  # 检测文末孤儿尾标题
            tail = merged.pop()  # 弹出末尾空壳标题组
            merged[-1].parts.extend(tail.parts)  # 归并至前一组保留标题文本
            merged[-1].invalidate_tokens()  # 失效前一组缓存
            stats["orphan_titles_absorbed"] += 1  # 记录吸收计数

        return merged  # 返回已消灭孤儿标题的 Group 序列

    def _split_oversized_part(self, part: _IRPart, router_stats: Counter[str] | None = None) -> list[_IRPart]:  # 超预算或模态感知 Part 的分级拆分处理器
        """当挂载块级路由器时按模态分发（代码 AST 级联/公式按步拆/文本多内核）；否则走默认 11 级引号感知切分。"""
        if self._block_router is not None:  # 启用 Layer 1 块级异构路由器时统一委托五模态路由分发
            return self._block_router.route_part(  # 按 part_type 分发至对应模态子处理器并记录决策账本
                part=part,  # 当前待处理 Part
                max_tokens=self.max_tokens,  # 主 Token 预算上限
                overlap_tokens=self.overlap_tokens,  # 重叠预算
                stats=router_stats if router_stats is not None else Counter(),  # 路由决策审计账本
            )

        if part.atomic or self._part_tokens(part) <= self.max_tokens:  # 默认传统路径：原子块或预算内块原样保留
            return [part]  # 零拆散透传

        sub_texts = self._text_splitter.split(part.content, self.max_tokens, self.overlap_tokens)  # 调用 ApeRAG 11 级引号感知 + 二分查找重叠切分
        if len(sub_texts) <= 1:  # 未发生实际拆分时原样返回
            return [part]  # 保持未拆状态

        out: list[_IRPart] = []  # 收集拆出的子片段 Part
        for idx, txt in enumerate(sub_texts):  # 为每个子段继承完整血缘与坐标并打标 splitted=True
            out.append(  # 构建子正文 Part
                _IRPart(  # 继承原 Part 全部血缘与坐标包络
                    part_type=part.part_type,  # 保持块类型不变
                    content=txt,  # 写入细分后的干净子文本
                    title_level=part.title_level,  # 继承标题级
                    md_nesting=part.md_nesting,  # 继承嵌套深度
                    chunk_role=part.chunk_role,  # 继承隔离角色
                    section_path=part.section_path,  # 继承章节路径
                    page_nums=list(part.page_nums),  # 继承页码列表
                    md_source_map=list(part.md_source_map) if part.md_source_map else None,  # 继承 Markdown 行包络
                    pdf_source_map=list(part.pdf_source_map),  # 继承 PDF bbox 并集
                    asset_uris=list(part.asset_uris),  # 继承视觉资产
                    splitted=True,  # 关键：打标 splitted=True 触发 ApeRAG 防污染隔离护栏
                    atomic=False,  # 已在预算内
                    extra={**part.extra, "part_split_index": idx},  # 记录分片次序
                )
            )
        return out  # 返回拆分子块序列

    def _rechunk_groups(  # ApeRAG 不变量 2 & 3：树层级装箱核心状态机（集成可选块级异构路由）
        self,  # 当前切片器实例
        groups: list[_IRGroup],  # 已消除孤儿标题的树层级 Group 列表
        doc: ChunkDocument,  # 源文档对象
        stats: dict[str, int],  # 装箱与降噪统计账本
        router_stats: Counter[str] | None = None,  # 可选块级异构路由决策账本
    ) -> list[Chunk]:  # 返回定型的标准 Chunk 列表
        """执行树层级装箱：仅允许向下合并 + 超长拆片后防污染隔离 + 双向 SourceMap 合并 + 双前缀注入。"""
        final_buckets: list[tuple[list[_IRPart], int, str]] = []  # 每项存 (桶内 Part 列表, 桶最高标题级, 桶语义角色)
        cur_parts: list[_IRPart] = []  # 当前正在累积的活跃切片桶
        cur_highest_level: int = 0  # 当前桶内出现过的最高标题级（最小正整数，0 表示无标题）
        cur_tail_level: int = 0  # 当前桶内最近一次出现的标题级（用于拦截从子节向上回跳开启新大章时的跨节串味）
        cur_role: str = "standard"  # 当前桶语义角色
        cur_locked_partial: bool = False  # 借鉴 ApeRAG：标记当前桶是否由拆片产生，一旦锁定禁止并入后续任何新 Group

        def flush_bucket() -> None:  # 封口当前切片桶并归档
            nonlocal cur_parts, cur_highest_level, cur_tail_level, cur_role, cur_locked_partial  # 声明重置外层桶状态变量
            if cur_parts:  # 仅归档非空桶
                final_buckets.append((cur_parts, cur_highest_level, cur_role))  # 收入定型桶清单
            cur_parts = []  # 清空桶内 Part 列表
            cur_highest_level = 0  # 重置最高标题级
            cur_tail_level = 0  # 重置末级标题深度
            cur_role = "standard"  # 重置角色
            cur_locked_partial = False  # 解除局部拆片锁定状态

        def group_tail_level(parts_list: list[_IRPart], fallback: int) -> int:  # 计算一组 Part 中最后一个顶层标题的层级深度
            for item in reversed(parts_list):  # 逆序查找最后一个标题 Part
                if item.part_type == "title" and item.title_level > 0:  # 命中末级标题
                    return item.title_level  # 返回末级标题深度
            return fallback  # 无标题时返回回退层级

        def bucket_tokens(parts_list: list[_IRPart]) -> int:  # 计算候选桶拼接后的精确 Token 长度
            joined = "\n\n".join(p.content for p in parts_list if p.content.strip())  # 模拟最终拼接正文
            return self.token_counter.count(joined)  # 调用记忆化计数器计算精确 Token 数

        for grp in groups:  # 顺序处理每一个已消除孤儿标题的树层级 Group
            grp_tok = self._group_tokens(grp)  # 读取整组 Token 长度（走组级缓存）
            grp_tail_lv = group_tail_level(grp.parts, grp.title_level)  # 提取本组末尾标题深度
            # 若启用了独立的 code_max_tokens 预算，检查组内是否存在超过代码独立预算的代码块
            code_oversized = bool(
                self._block_router is not None
                and self._block_router.policy.code_max_tokens
                and any(p.part_type == "code" and self._part_tokens(p) > self._block_router.policy.code_max_tokens for p in grp.parts)
            )

            # 分支 1：整组体积在单片预算内且无独立超限代码块 -> 检查是否允许“向下/同级合并”进上一个活跃桶
            if grp_tok <= self.max_tokens and not code_oversized:  # 整组能装进单块
                # 若挂载块级路由器，为预算内的模态块也登记白盒路由审计账本（O(1) 零拆散透传）
                if self._block_router is not None:  # 同步审计预算内各模态块的路由命中
                    routed_in_grp: list[_IRPart] = []  # 收集经过审计记录的组内 Part
                    for p in grp.parts:  # 逐块记账
                        routed_in_grp.extend(self._split_oversized_part(p, router_stats=router_stats))  # 预算内直接原样返回并记账
                    grp.parts = routed_in_grp  # 更新带审计元数据的 Part 列表

                can_merge = False  # 默认不合并，需同时满足全部生产不变量才放行
                if cur_parts and not cur_locked_partial and cur_role == grp.chunk_role:  # 不变量 A：同角色且上桶非拆片隔离桶
                    # 不变量 B（增强版 ApeRAG 仅向下合并规则）：
                    #   1) 仅允许不高于前桶最高级（cur_highest_level <= grp.title_level）；
                    #   2) 禁止从深层子节向上回跳到更高级新大章（例如旧 H3 后出现新 H2，即 grp.title_level < cur_tail_level 必须封口）。
                    level_ok = (
                        grp.title_level == 0  # 无标题续接组
                        or (
                            (cur_highest_level == 0 or cur_highest_level <= grp.title_level)  # 满足 ApeRAG 最高级单调向下约束
                            and (cur_tail_level == 0 or grp.title_level >= cur_tail_level)  # 拦截从深层子节向上回跳开启新大节
                        )
                    )
                    if level_ok and bucket_tokens(cur_parts + grp.parts) <= self.max_tokens:  # 合并后不越单片预算
                        can_merge = True  # 满足全部不变量，放行向下合并

                if can_merge:  # 执行安全的跨短子节向下合桶，显著减少碎片切片
                    cur_parts.extend(grp.parts)  # 并入当前活跃桶
                    if grp.title_level > 0:  # 更新当前桶内最高标题级（取最小正整数）
                        cur_highest_level = grp.title_level if cur_highest_level == 0 else min(cur_highest_level, grp.title_level)  # 保持最高层级
                    if grp_tail_lv > 0:  # 更新桶内末级标题深度
                        cur_tail_level = grp_tail_lv  # 追踪当前桶末尾所处深度
                    stats["downward_group_merges"] += 1  # 记录向下合桶成功次数
                else:  # 不可合并则先封口前桶，以本组开启新桶
                    flush_bucket()  # 刷出旧桶
                    cur_parts = list(grp.parts)  # 本组开启新桶
                    cur_highest_level = grp.title_level  # 初始化桶最高标题级
                    cur_tail_level = grp_tail_lv  # 初始化桶末级标题深度
                    cur_role = grp.chunk_role  # 初始化桶角色
                    cur_locked_partial = any(p.splitted for p in grp.parts)  # 若含已拆分表格等，标记防污染隔离
                continue  # 本组处理完毕

            # 分支 2：整组超过单片 max_tokens -> 先封口旧桶，再在组内逐 Part 路由拆分并执行防污染隔离装箱
            flush_bucket()  # 超大组严禁混入前桶，立即封口前桶
            expanded_parts: list[_IRPart] = []  # 将组内超长 Part 按模态路由细拆后的扁平列表
            for p in grp.parts:  # 逐块按模态路由拆分
                expanded_parts.extend(self._split_oversized_part(p, router_stats=router_stats))  # 异构路由拆分并标 splitted=True

            cur_role = grp.chunk_role  # 设定本组角色
            cur_highest_level = grp.title_level  # 设定本组标题级
            prev_splitted = False  # 追踪桶内前一块是否为超长拆分片段

            for p in expanded_parts:  # 组内逐块装箱，严格执行 ApeRAG 防污染隔离护栏
                # 护栏：前一块是超长拆片残尾而当前块是正常新块 -> 立即刷桶，防止残尾与下一正常段粘连！
                if cur_parts and prev_splitted and not p.splitted:  # 命中拆片防污染边界
                    flush_bucket()  # 立即封口超长拆片残尾桶
                    cur_role = grp.chunk_role  # 保持同组角色
                    stats["split_isolation_flushes"] += 1  # 记录防污染隔离触发次数

                if cur_parts and bucket_tokens(cur_parts + [p]) > self.max_tokens:  # 装入当前块将超预算
                    # 防止把孤零零的纯标题单独留在旧桶里：若当前桶只有标题，允许带入首个原子/拆片块一起封口
                    if all(x.part_type == "title" for x in cur_parts):  # 孤儿标题最后防线
                        cur_parts.append(p)  # 强制让标题携带首个实体块，绝不产出空壳标题片
                        flush_bucket()  # 封口组合块
                        cur_role = grp.chunk_role  # 恢复组角色
                        prev_splitted = p.splitted  # 更新拆片标记
                        continue  # 进入下一块
                    flush_bucket()  # 封口已饱和桶
                    cur_role = grp.chunk_role  # 恢复组角色

                cur_parts.append(p)  # 将当前块装入活跃桶
                prev_splitted = p.splitted  # 更新前一块拆片状态

            # 借鉴 ApeRAG：超大组内部切分收尾后立刻封口，严禁让下一个新 Group 拼进残余局部组！
            cur_locked_partial = True  # 锁定局部拆片桶
            flush_bucket()  # 立即封口防止向后串味

        flush_bucket()  # 刷新最后一个活跃桶

        # 将全部定型桶组装为携带完整双向 SourceMap 与双前缀的标准 Chunk 列表
        chunks: list[Chunk] = []  # 初始化最终输出切片列表
        for bucket_parts, _, role in final_buckets:  # 遍历每个定型桶构造标准 Chunk
            display_body = "\n\n".join(p.content for p in bucket_parts if p.content.strip()).strip()  # 拼接干净展示正文
            if not display_body:  # 防御空桶
                continue  # 跳过空桶

            # 选取本桶最具代表性的章节路径（优先取最后一个含路径的块，反映最精确子节）
            sec_path = next((p.section_path for p in reversed(bucket_parts) if p.section_path), doc.source_name)  # 确定章节面包屑
            # 合并页码集合、双向 SourceMap（行号包络 + PDF bbox 并集）与视觉资产 URI
            all_pages = sorted({pg for p in bucket_parts for pg in p.page_nums if pg > 0})  # 合并有序去重页码列表
            merged_md_map = merge_md_source_maps([p.md_source_map for p in bucket_parts])  # 计算精确 Markdown 行号包络 [min, max]
            merged_pdf_map = merge_pdf_source_maps([p.pdf_source_map for p in bucket_parts])  # 合并去重多页 PDF bbox 并集
            merged_assets: list[str] = []  # 合并去重关联视觉资产列表
            for p in bucket_parts:  # 保序收集桶内全部视觉资产
                for uri in p.asset_uris:  # 遍历单个 Part 资产
                    if uri and uri not in merged_assets:  # 去重收录
                        merged_assets.append(uri)  # 保序追加

            block_types = sorted({p.part_type for p in bucket_parts})  # 汇总块类型标签集合
            merged_extra: dict[str, Any] = {  # 聚合策略观测元数据
                "part_count": len(bucket_parts),  # 本切片合并的原始 Part 数
                "has_pdf_bbox": bool(merged_pdf_map),  # 是否具备前端 PDF 精确高亮坐标
                "has_md_source_map": bool(merged_md_map),  # 是否具备 Markdown 精确行号映射
            }
            win_ctx: str | None = None  # 若 text_handler 使用 sentence_window 则提取扩展窗口上下文
            for p in bucket_parts:  # 合并各 Part 的专属扩展标记（如 table_type / code_handler / formula_context_bound）
                if p.extra.get("sentence_window_context"):  # 提取句子窗口扩展上下文
                    win_ctx = str(p.extra["sentence_window_context"])  # 记录扩展窗口
                merged_extra.update(p.extra)  # 透传全部模态路由审计字段

            # 按配置在 index_text 顶部注入 > Hierarchy: + > Labels: 双前缀，display_text 保持绝对纯净
            if self.inject_hierarchy:  # 开启双前缀注入
                prefix = format_metadata_prefix(  # 组装层级 + 业务标签前缀
                    source_name=doc.source_name,  # 源文件名
                    section_path=sec_path,  # 章节层级路径
                    labels=doc.labels,  # 结构化业务标签（dept/version/security 等）
                    style=self.prefix_style,  # 默认使用 ApeRAG > Hierarchy / > Labels 风格
                )
                index_body = f"{prefix}\n{display_body}" if prefix else display_body  # 将双前缀前置到检索文本顶部
            else:  # 关闭前缀注入时复用纯净正文
                index_body = display_body  # 保持原文建索

            chunks.append(  # 调用基类工厂构造强类型 Chunk 实体
                self.build_chunk(  # 统一写入血缘、双向 SourceMap、资产与统计值
                    doc=doc,  # 关联源文档对象
                    chunk_index=len(chunks),  # 顺序切片编号
                    index_text=index_body,  # 含层级与标签双前缀的高召回索引文本
                    display_text=display_body,  # 绝对纯净的展示与生成原文
                    section_path=sec_path,  # 写入章节面包屑路径
                    page_num=all_pages[0] if all_pages else None,  # 代表页码
                    page_nums=all_pages,  # 完整跨页集合
                    md_source_map=merged_md_map,  # Markdown 行号区间包络
                    pdf_source_map=merged_pdf_map,  # 多页 PDF bbox 并集
                    asset_uris=merged_assets,  # 关联视觉资产 URI 列表
                    block_types=block_types,  # 块语义类型列表
                    chunk_role=role,  # 切片语义角色（standard / reference / toc）
                    window_context=win_ctx,  # 可选句子窗口扩展上下文
                    extra=merged_extra,  # 扩展观测字段
                )
            )

        return chunks  # 返回全部工业级 IR 切片

    def extract_ir_parts(self, doc: ChunkDocument) -> tuple[str, list[_IRPart], dict[str, int]]:  # 公开双轨解析入口，供 Layer 2 画像器零冗余复用
        """执行轨道 A（content_list 直通）或轨道 B（Markdown AST）解析，返回 (轨道名, 有序 Part 流, 解析统计)。"""
        stats: dict[str, int] = {  # 初始化精细观测统计账本
            "skipped_noise_blocks": 0,  # 丢弃的页眉/页脚/页码噪声块数
            "skipped_aux_blocks": 0,  # 按 skip 模式跳过的目录/参考文献块数
            "visual_compound_blocks": 0,  # 生成的复合视觉原子块数
            "visual_captions_bound": 0,  # 成功原子绑定的图注/VLM 摘要数
            "complex_html_tables": 0,  # 受原子保护的复杂合并单元格 HTML 表数
            "orphan_titles_absorbed": 0,  # 通过连续标题吞并消除的孤儿标题数
            "downward_group_merges": 0,  # 触发向下合并规则的短子节合桶次数
            "split_isolation_flushes": 0,  # 触发拆片防污染隔离的刷桶次数
        }
        if doc.content_list:  # 轨道 A：优先零损耗直通 OmniLoom Governance / MinerU content_list.json
            return "content_list_ir", self._build_parts_from_content_list(doc, stats), stats  # 返回 IR 轨道解析流
        return "markdown_ast", self._build_parts_from_markdown_ast(doc, stats), stats  # 返回 Markdown AST 轨道解析流

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # IRRechunker 主编排入口（双轨自动路由 + 可选块级异构路由）
        """自动选择轨道 A（content_list 直通）或轨道 B（Markdown AST 解析），执行完整 IR 树层级装箱。"""
        input_track, parts, stats = self.extract_ir_parts(doc)  # 步骤 0：双轨零损耗提取类型化 Part 流
        router_stats: Counter[str] = Counter()  # 初始化块级异构路由决策计数器

        if not parts:  # 无有效语义块时落盘统计并返回空列表
            self.last_stats = {"input_track": input_track, **stats, "routing_decisions": {}, "total_chunks": 0, "isolated_aux_chunks": 0}  # 保存观测账本
            return []  # 返回空列表

        if self._block_router is not None:  # 可选 Layer 1 预处理：执行公式-变量说明绑定与表格键值转换等跨块语义协同
            parts = self._block_router.preprocess_parts(parts=parts, max_tokens=self.max_tokens, stats=router_stats)  # 执行模态预处理

        groups = self._to_groups(parts, doc)  # 步骤 1：按顶层标题划分初始树层级 Group
        clean_groups = self._merge_consecutive_title_groups(groups, stats)  # 步骤 2：吞并连续纯标题组消灭孤儿标题
        chunks = self._rechunk_groups(clean_groups, doc, stats, router_stats=router_stats)  # 步骤 3：树层级向下装箱 + 模态级联路由 + 双向坐标传播

        if self._block_router is not None:  # 同步回写路由决策账本到路由器实例
            self._block_router.last_decisions = dict(router_stats)  # 保存最近一次文档决策账本

        isolated_cnt = sum(1 for c in chunks if c.metadata.chunk_role in {"reference", "toc"})  # 统计隔离态参考文献/目录切片数
        self.last_stats = {  # 记录完整可审计统计账本供实验与入库编排层读取
            "doc_id": doc.doc_id,  # 文档主键
            "source_name": doc.source_name,  # 来源文件名
            "input_track": input_track,  # 实际执行轨道（content_list_ir / markdown_ast）
            **stats,  # 展开全部 8 项生产级机制触发计数
            "routing_decisions": dict(router_stats),  # 展开块级异构路由的逐模态决策账本
            "total_chunks": len(chunks),  # 最终切片总数
            "isolated_aux_chunks": isolated_cnt,  # 隔离标注的参考文献/目录片数
        }
        return chunks  # 返回最终结构化切片序列
