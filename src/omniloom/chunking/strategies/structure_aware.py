# ==============================================================================
# omniloom/chunking/strategies/structure_aware.py
# 第二代结构感知切片家族：
#   1) MarkdownHierarchyChunker（无缝承接 OmniLoom 同构治理 Markdown、面包屑、表头重复、代码/公式保护）
#   2) ASTCodeChunker（基于 CMU cAST arXiv:2506.15655 与 tree-sitter 的源码语法树切分）
# ==============================================================================

from __future__ import annotations  # 启用延迟类型注解求值，支持联合类型简写

import json  # 解析 OmniLoom Governance <!-- rag:page --> 页码锚点
import re  # Markdown 标题、围栏、表格与回退代码解析正则
from dataclasses import dataclass, field  # 内部结构化块容器
from typing import Any  # 通用类型标注

from omniloom.chunking.base import (  # 导入基类与清洗/统计/坐标合并工具
    BaseChunker,  # 所有切片策略的统一抽象基类
    TokenCounter,  # 精确统计与编解码 Token 的工具类
    count_non_ws_chars,  # 统计去除空白后的有效字符数（cAST 论文度量）
    format_metadata_prefix,  # 组装层级面包屑与业务标签双前缀
    merge_md_source_maps,  # 合并多个原子块的 Markdown 行号包络
    merge_pdf_source_maps,  # 合并多个原子块的多页 PDF bbox 坐标并集
    parse_governed_markdown,  # 分离 OmniLoom 治理 Markdown 的 Frontmatter 与正文
    strip_rag_comments,  # 剥离正文中的 <!-- rag:* --> 治理注释
)
from omniloom.chunking.registry import register_chunker  # 导入策略注册装饰器
from omniloom.chunking.schema import Chunk, ChunkDocument  # 导入标准契约
from omniloom.chunking.strategies.rule_based import (
    SimpleSemanticTextSplitter,  # 复用 11 级引号感知 + 二分查找重叠切分内核
)
from omniloom.errors import OptionalDependencyError  # 缺少 tree-sitter 可选依赖时的标准异常提示

# Markdown ATX 标题匹配（H1 ~ H6）
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")  # 匹配 1~6 级井号标题及标题文本
# OmniLoom 页码与块级治理锚点匹配（透传 page_num / pdf_source_map / asset_uri）
_PAGE_ANCHOR_RE = re.compile(r"<!--\s*rag:page\s*(\{.*?\})\s*-->")  # 提取页码注释中的 JSON 负载
_BLOCK_ANCHOR_RE = re.compile(r"<!--\s*rag:block\s*(\{.*?\})\s*-->")  # 提取块级坐标与视觉资产锚点负载
# Markdown 表格数据行与表头分隔线匹配
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")  # 匹配以竖线起止的标准 Markdown 表格行
_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")  # 匹配表格第 2 行的表头对齐分隔线
# HTML 表格起止标记与合并单元格属性检测（保护复杂 HTML 表格不被拆散）
_HTML_TABLE_START_RE = re.compile(r"^\s*<table\b", re.IGNORECASE)  # 匹配 HTML 表格起始行
_HTML_TABLE_CLOSE_RE = re.compile(r"</table>", re.IGNORECASE)  # 匹配 HTML 表格闭合标记
_HTML_SPAN_RE = re.compile(r"\b(?:rowspan|colspan)\s*=\s*['\"]?([2-9]|\d{2,})", re.IGNORECASE)  # 检测跨行/跨列合并单元格
# 内嵌 Markdown 图片链接与紧邻 VLM 摘要/图注匹配（防止图片与视觉描述拆散）
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")  # 提取图片路径或逻辑资产 URI
_VLM_CAPTION_LINE_RE = re.compile(
    r"^\s*(?:>\s*)?(?:\*\*\[?(?:视觉理解摘要|图表理解摘要|ImageCaption|TableCaption|图注|表注)|(?:Figure|Fig\.|Table|图|表)\s*\d+[\.:：\-])",
    re.IGNORECASE,
)


@dataclass  # 自动生成初始化、比较与打印方法的数据类装饰器
class _MdAtomicBlock:  # 定义 Markdown 状态机解析产出的内部原子块
    """Markdown 有限状态机解析产出的中间语义块（段落 / 代码块 / 公式块 / 表格 / 视觉复合块）。"""

    block_type: str  # 语义块类型：paragraph / code / formula / table / visual_compound
    text: str  # 块正文（已清除治理注释）
    section_path: str  # 所属标题层级面包屑（如 "运维手册 > 2. 限流档位配置表"）
    page_num: int | None = None  # 来源代表页码（若有）
    page_nums: list[int] = field(default_factory=list)  # 跨页合并的完整页码集合
    md_source_map: list[int] | None = None  # 1-based 同构 Markdown 行号区间 [start, end]
    pdf_source_map: list[dict[str, Any]] = field(default_factory=list)  # 多页 PDF bbox 坐标并集
    asset_uris: list[str] = field(default_factory=list)  # 关联图片或内容寻址视觉资产 URI
    extra: dict[str, Any] = field(default_factory=dict)  # 表格是否重贴表头、复杂度分级等扩展标记


@register_chunker("markdown_hierarchy")  # 注册结构感知 Markdown 切片策略到全局工厂
class MarkdownHierarchyChunker(BaseChunker):  # 定义第二代 Markdown 标题树与原子块切片器
    """结构感知 Markdown 切片器：状态机防护代码注释误判标题 + 面包屑注入 + 超长表格自动重贴表头。"""

    strategy_name = "markdown_hierarchy"  # 策略唯一注册标识名
    strategy_family = "structure_aware"  # 所属策略家族：第二代结构感知
    description = "解析 Markdown 标题树与 OmniLoom 治理元数据，原子保护代码/公式/表格并支持超长表格重复表头"  # 策略功能简介

    def __init__(  # 初始化 Markdown 结构感知切片参数
        self,  # 当前切片器实例
        max_tokens: int = 240,  # 单个语义切片的最大 Token 预算
        inject_breadcrumb: bool = True,  # 是否在索引文本顶部注入文档与章节面包屑
        inject_labels: bool = True,  # 是否同时注入 Frontmatter 业务标签（> Labels: k=v）
        split_large_tables: bool = True,  # 超长表格是否按行分片并每片重贴表头
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及默认分词计数器
        if max_tokens <= 0:  # 校验单片 Token 预算必须为正整数
            raise ValueError("max_tokens 必须为正整数")  # 预算非法时抛出参数异常
        self.max_tokens = max_tokens  # 单个语义切片的最大 Token 预算
        self.inject_breadcrumb = inject_breadcrumb  # 是否在 index_text 顶部注入零成本面包屑头
        self.inject_labels = inject_labels  # 是否在面包屑下方附带结构化业务标签
        self.split_large_tables = split_large_tables  # 超长表格是否按行批切分并每片重贴表头
        self._para_splitter = SimpleSemanticTextSplitter(token_counter=self.token_counter)  # 超长段落走 11 级引号感知切分

    def _parse_blocks(self, doc: ChunkDocument, body: str, fm_line_offset: int = 0) -> list[_MdAtomicBlock]:  # 用有限状态机扫描正文拆分为原子块
        """使用有限状态机扫描 Markdown 正文，保护代码块、公式、复杂 HTML 表、引用块内标题及图文视觉绑定。"""
        lines = body.splitlines()  # 按行切分正文以供状态机逐行扫描
        heading_stack: list[tuple[int, str]] = []  # 维护当前活跃的 (标题级别, 标题文本) 栈
        current_page: int | None = None  # 追踪 OmniLoom Governance <!-- rag:page --> 页码
        pending_pdf_map: list[dict[str, Any]] = []  # 暂存紧邻 block 锚点携带的 PDF 物理坐标
        pending_assets: list[str] = []  # 暂存紧邻 block 锚点携带的内容寻址视觉资产 URI
        blocks: list[_MdAtomicBlock] = []  # 收集解析产出的有序原子块列表

        def current_path() -> str:  # 构造当前活跃章节的面包屑路径字符串
            """拼接当前章节面包屑路径；若文档无标题则回退文件名。"""
            if not heading_stack:  # 若文档尚未出现任何标题则使用文档名兜底
                return doc.source_name  # 返回来源文件名作为默认路径
            return " > ".join(title for _, title in heading_stack)  # 用 > 符号串联各级标题文本

        def claim_pending() -> tuple[list[dict[str, Any]], list[str]]:  # 认领并清空挂起的块级锚点坐标与视觉资产
            nonlocal pending_pdf_map, pending_assets  # 声明重置挂起缓存
            pm, pa = pending_pdf_map, pending_assets  # 取出挂起坐标与资产
            pending_pdf_map, pending_assets = [], []  # 清空避免误挂至后续无关块
            return pm, pa  # 返回归属当前块的坐标与资产

        i = 0  # 初始化当前扫描行号指针
        n = len(lines)  # 缓存总行数用于循环边界控制
        para_buf: list[tuple[int, str]] = []  # 缓存普通段落的 (行号, 行文本)

        def flush_para() -> None:  # 将缓冲区累积的普通段落行刷出为原子块或并入前置视觉块
            """将累积的普通段落行刷出为 paragraph / visual_compound 原子块，并支持图文 VLM 摘要绑定。"""
            nonlocal para_buf  # 声明修改外层作用域的段落缓冲区引用
            if not para_buf:  # 缓冲为空直接返回
                return  # 无内容可刷出
            s_ln, e_ln = para_buf[0][0], para_buf[-1][0] + 1  # 计算段落起止行范围
            joined = strip_rag_comments("\n".join(x[1] for x in para_buf)).strip()  # 拼接段落并剔除残留治理注释
            para_buf = []  # 清空段落缓冲区以准备收集下一段
            if not joined:  # 跳过清洗后为空的段落
                return  # 避免产出无效空块

            pdf_m, anc_assets = claim_pending()  # 认领当前块的 PDF 坐标与资产锚点
            assets = list(anc_assets)  # 复制锚点资产列表
            for uri in _MD_IMAGE_RE.findall(joined):  # 抽取段落内嵌的图片路径/URI
                if uri and uri not in assets:  # 去重收录
                    assets.append(uri)  # 追加图片资产
            md_map = [fm_line_offset + s_ln + 1, fm_line_offset + e_ln]  # 构造 1-based 行包络
            p_nums = [current_page] if current_page is not None else []  # 封装页码列表

            # 复合视觉块绑定（借鉴 MinerU）：若本段是紧接图片块的 VLM 视觉摘要/图注，直接合并为同一原子块
            if blocks and blocks[-1].block_type == "visual_compound" and blocks[-1].section_path == current_path() and _VLM_CAPTION_LINE_RE.match(joined):  # 命中视觉摘要/图注绑定条件
                prev = blocks[-1]  # 取出前置视觉块
                prev.text = f"{prev.text}\n\n{joined}".strip()  # 合并图文与视觉摘要
                prev.page_nums = sorted(set(prev.page_nums + p_nums))  # 合并页码集合
                prev.md_source_map = merge_md_source_maps([prev.md_source_map, md_map])  # 扩展行号包络
                prev.pdf_source_map = merge_pdf_source_maps([prev.pdf_source_map, pdf_m])  # 合并 PDF bbox 并集
                for a in assets:  # 合并去重资产
                    if a not in prev.asset_uris:  # 避免重复
                        prev.asset_uris.append(a)  # 追加资产
                prev.extra["visual_bound"] = True  # 标记完成视觉绑定
                return  # 已并入前置视觉块，无需另起段落

            b_type = "visual_compound" if _MD_IMAGE_RE.search(joined) else "paragraph"  # 含图片链接时标为复合视觉块
            blocks.append(  # 将原子块追加到块列表
                _MdAtomicBlock(  # 构造标准 paragraph 或 visual_compound 原子块
                    block_type=b_type,  # 标记块类型
                    text=joined,  # 填入清洗后的正文
                    section_path=current_path(),  # 绑定当前活跃章节面包屑路径
                    page_num=current_page,  # 绑定当前追踪到的代表页码
                    page_nums=p_nums,  # 绑定页码列表
                    md_source_map=md_map,  # 写入精确行包络
                    pdf_source_map=pdf_m,  # 写入 PDF bbox
                    asset_uris=assets,  # 写入视觉资产清单
                    extra={"visual_bound": True} if b_type == "visual_compound" else {},  # 视觉块附加绑定标记
                )
            )

        while i < n:  # 逐行推进有限状态机解析 Markdown 正文
            line = lines[i]  # 读取当前行的原始文本（保留缩进）
            stripped = line.strip()  # 去除首尾空白用于语法前缀判定

            # 1. 捕获 OmniLoom 页码与块级治理锚点（吸收页码/PDF坐标/资产URI 后跳过注释本身，防止泄露）
            page_m = _PAGE_ANCHOR_RE.search(stripped)  # 尝试匹配页码锚点注释
            if page_m:  # 若命中页码锚点则解析并更新当前页码
                try:  # 容错解析锚点内的 JSON 对象
                    current_page = int(json.loads(page_m.group(1)).get("page_num"))  # 提取并转为整数页码
                except Exception:  # 锚点格式损坏或缺少字段时忽略错误
                    pass  # 保持原有页码不变继续扫描
                i += 1  # 指针前移跳过页码注释行
                continue  # 进入下一行状态机判定

            blk_m = _BLOCK_ANCHOR_RE.search(stripped)  # 尝试匹配 OmniLoom 块级坐标与资产锚点
            if blk_m and stripped.startswith("<!-- rag:") and stripped.endswith("-->"):  # 捕获块级治理锚点
                try:  # 容错反序列化块级元数据
                    payload = json.loads(blk_m.group(1))  # 解析 JSON 负载
                    if payload.get("page_num"):  # 同步块级页码
                        current_page = int(payload["page_num"])  # 更新页码
                    if isinstance(payload.get("pdf_source_map"), list):  # 吸收多页 PDF 坐标
                        pending_pdf_map = merge_pdf_source_maps([pending_pdf_map, payload["pdf_source_map"]])  # 合并暂存坐标
                    elif isinstance(payload.get("bbox"), list) and len(payload["bbox"]) == 4:  # 兼容单 bbox 字段
                        p_idx = int(payload.get("page_idx", max((current_page or 1) - 1, 0)))  # 推算 0-based 页索引
                        pending_pdf_map = merge_pdf_source_maps([pending_pdf_map, [{"page_idx": p_idx, "bbox": payload["bbox"]}]])  # 暂存规范坐标
                    if payload.get("asset_uri"):  # 吸收内容寻址资产 URI
                        pending_assets.append(str(payload["asset_uri"]))  # 暂存视觉资产
                except Exception:  # 忽略格式异常的锚点
                    pass  # 容错跳过
                i += 1  # 跳过注释行
                continue  # 进入下一行

            # 2. 跳过其他 <!-- rag:* --> 治理注释行
            if stripped.startswith("<!-- rag:") and stripped.endswith("-->"):  # 识别其余单行 RAG 治理注释
                i += 1  # 跳过治理注释不入正文
                continue  # 进入下一行状态机判定

            # 3. 围栏代码块状态机：``` 或 ~~~ 内部所有行（含 # bash 注释）绝不按标题拆散
            if stripped.startswith("```") or stripped.startswith("~~~"):  # 检测到代码块起始围栏
                flush_para()  # 先刷出围栏之前累积的普通段落
                start_i = i  # 记录起始行下标
                fence_marker = stripped[:3]  # 记录围栏符号类型
                code_lines = [line]  # 将起始围栏行加入代码块缓存
                i += 1  # 指针移至代码块第一行内容
                while i < n:  # 持续吞入代码行直至遇到配对闭合围栏
                    code_lines.append(lines[i])  # 原样保留代码行及其缩进
                    if lines[i].strip().startswith(fence_marker):  # 命中配对结束围栏
                        i += 1  # 跳过结束围栏行
                        break  # 退出代码块采集循环
                    i += 1  # 未闭合前继续读取下一行代码
                pdf_m, anc_assets = claim_pending()  # 认领块级锚点坐标
                blocks.append(  # 将完整代码块封装为原子块追加
                    _MdAtomicBlock(  # 构造 code 类型原子块
                        block_type="code",  # 标记块类型为代码块（严禁内部拆散）
                        text="\n".join(code_lines).strip(),  # 拼接完整围栏代码文本
                        section_path=current_path(),  # 绑定当前所属章节面包屑
                        page_num=current_page,  # 透传当前页码信息
                        page_nums=[current_page] if current_page is not None else [],  # 页码集合
                        md_source_map=[fm_line_offset + start_i + 1, fm_line_offset + i],  # 1-based 行包络
                        pdf_source_map=pdf_m,  # PDF bbox
                        asset_uris=anc_assets,  # 关联资产
                    )
                )
                continue  # 代码块采集完毕，进入下一行

            # 4. 块级数学公式状态机（$$ ... $$）
            if stripped.startswith("$$"):  # 检测到块级 LaTeX 公式起始标记
                flush_para()  # 先刷出公式前累积的普通段落
                start_i = i  # 记录公式起始行
                pdf_m, anc_assets = claim_pending()  # 认领块级锚点坐标
                # 单行公式块（如 $$W_q = \frac{\rho}{\mu(1-\rho)}$$）
                if stripped.endswith("$$") and len(stripped) > 4:  # 判断是否为同行起止的单行公式块
                    blocks.append(  # 将单行公式封装为独立原子块
                        _MdAtomicBlock(  # 构造 formula 类型原子块
                            block_type="formula",  # 标记块类型为数学公式
                            text=stripped,  # 保留完整单行公式源码
                            section_path=current_path(),  # 绑定所属章节面包屑
                            page_num=current_page,  # 透传来源页码
                            page_nums=[current_page] if current_page is not None else [],  # 页码集合
                            md_source_map=[fm_line_offset + start_i + 1, fm_line_offset + start_i + 1],  # 行包络
                            pdf_source_map=pdf_m,  # PDF bbox
                            asset_uris=anc_assets,  # 资产
                        )
                    )
                    i += 1  # 指针前移至下一行
                    continue  # 单行公式处理完毕，继续扫描
                # 多行公式块：一直收集到配对结束 $$
                math_lines = [line]  # 初始化多行公式缓存并放入首行
                i += 1  # 指针移至公式正文首行
                while i < n:  # 持续采集公式行直至遇到结尾 $$
                    math_lines.append(lines[i])  # 追加当前公式行
                    if lines[i].strip().endswith("$$"):  # 命中公式结束标记
                        i += 1  # 跳过结束公式行
                        break  # 退出多行公式采集循环
                    i += 1  # 继续读取下一行公式
                blocks.append(  # 将完整多行公式封装为原子块
                    _MdAtomicBlock(  # 构造 formula 类型原子块
                        block_type="formula",  # 标记块类型为数学公式
                        text="\n".join(math_lines).strip(),  # 拼接完整公式块文本
                        section_path=current_path(),  # 绑定所属章节面包屑
                        page_num=current_page,  # 透传来源页码
                        page_nums=[current_page] if current_page is not None else [],  # 页码集合
                        md_source_map=[fm_line_offset + start_i + 1, fm_line_offset + i],  # 行包络
                        pdf_source_map=pdf_m,  # PDF bbox
                        asset_uris=anc_assets,  # 资产
                    )
                )
                continue  # 多行公式处理完毕，进入下一行

            # 5. HTML 复杂表格状态机（<table> ... </table> 整体原子保护，绝不切坏合并单元格）
            if _HTML_TABLE_START_RE.match(line):  # 检测到 HTML 表格起始行
                flush_para()  # 先刷出前置段落
                start_i = i  # 记录表格起始行
                html_lines = [line]  # 收集表格首行
                depth = len(re.findall(r"<table\b", line, flags=re.IGNORECASE)) - len(_HTML_TABLE_CLOSE_RE.findall(line))  # 追踪嵌套深度
                i += 1  # 前移扫描后续行
                while i < n and depth > 0:  # 直至最外层 </table> 闭合
                    html_lines.append(lines[i])  # 追加 HTML 表格行
                    depth += len(re.findall(r"<table\b", lines[i], flags=re.IGNORECASE))  # 累加嵌套开标签
                    depth -= len(_HTML_TABLE_CLOSE_RE.findall(lines[i]))  # 递减闭合标签
                    i += 1  # 前移
                html_tbl = "\n".join(html_lines).strip()  # 拼接完整 HTML 表格
                is_complex = bool(_HTML_SPAN_RE.search(html_tbl)) or len(re.findall(r"<table\b", html_tbl, flags=re.IGNORECASE)) > 1  # 判定复杂合并/嵌套表
                pdf_m, anc_assets = claim_pending()  # 认领块级锚点坐标
                blocks.append(  # 封装为强原子表格块
                    _MdAtomicBlock(  # 构建 HTML 表格原子块
                        block_type="table",  # 表格类型
                        text=html_tbl,  # 完整 HTML 表格正文
                        section_path=current_path(),  # 绑定章节路径
                        page_num=current_page,  # 页码
                        page_nums=[current_page] if current_page is not None else [],  # 页码集合
                        md_source_map=[fm_line_offset + start_i + 1, fm_line_offset + i],  # 行包络
                        pdf_source_map=pdf_m,  # PDF bbox
                        asset_uris=anc_assets,  # 资产
                        extra={"table_format": "html", "table_type": "complex_html" if is_complex else "simple_html", "table_header_repeated": False},  # 写入表格复杂度元数据
                    )
                )
                continue  # 继续扫描后续行

            # 6. Markdown 标题解析（仅在顶层非引用块状态下生效，防护 `> ## Prompt` 误切大纲）
            if not line.lstrip().startswith(">"):  # 借鉴 ApeRAG md_nesting 保护：引用块内标题不改写大纲栈
                h_match = _HEADING_RE.match(stripped)  # 尝试匹配 ATX 井号标题行
                if h_match:  # 若命中合法顶层标题则更新章节层级栈
                    flush_para()  # 章节切换前先刷出上一节遗留段落
                    level = len(h_match.group(1))  # 1..6 级标题深度
                    title = h_match.group(2).strip()  # 提取纯标题文本并去首尾空白
                    # 弹出同级及更深层级的旧标题，压入当前新标题
                    while heading_stack and heading_stack[-1][0] >= level:  # 退栈至父级标题深度
                        heading_stack.pop()  # 弹出已结束的同级或子级标题
                    heading_stack.append((level, title))  # 压入当前最新章节标题
                    i += 1  # 指针前移跳过标题行
                    continue  # 继续扫描新章节正文

            # 7. Markdown 表格原子块收集
            if _TABLE_ROW_RE.match(line):  # 检测到以竖线起止的表格行
                flush_para()  # 先刷出表格前累积的普通段落
                start_i = i  # 记录表格起始行
                table_lines = [line.strip()]  # 收集表格首行并清理首尾空白
                i += 1  # 指针移至下一行探测连续表格行
                while i < n and _TABLE_ROW_RE.match(lines[i]):  # 连续收集同一表格的所有行
                    table_lines.append(lines[i].strip())  # 追加当前表格行
                    i += 1  # 指针推进至下一行
                pdf_m, anc_assets = claim_pending()  # 认领块级坐标与视觉资产
                sub_tables = self._split_table_with_repeated_header(  # 调用超长表格重贴表头拆分器
                    table_lines=table_lines,  # 传入完整表格行列表
                    section_path=current_path(),  # 绑定当前所属章节面包屑
                    page_num=current_page,  # 透传来源页码
                )
                for tb in sub_tables:  # 为所有拆出的子表回填双向 SourceMap 与资产
                    tb.page_nums = [current_page] if current_page is not None else []  # 透传页码集合
                    tb.md_source_map = [fm_line_offset + start_i + 1, fm_line_offset + i]  # 透传行包络
                    tb.pdf_source_map = list(pdf_m)  # 透传 PDF 坐标
                    tb.asset_uris = list(anc_assets)  # 透传视觉资产
                blocks.extend(sub_tables)  # 加入块列表
                continue  # 表格处理完毕，继续扫描后续行

            # 8. 空行触发普通段落刷出
            if not stripped:  # 遇到纯空白行作为自然段分隔边界
                flush_para()  # 将当前缓存段落刷出成独立原子块
                i += 1  # 跳过空行
                continue  # 继续扫描下一行

            # 9. 普通正文行累积到段落缓冲区
            para_buf.append((i, line))  # 追加普通文本行及其行号到当前段落缓存
            i += 1  # 推进扫描指针到下一行

        flush_para()  # 刷出文档末尾残余段落
        return blocks  # 返回状态机解析得到的全部原子块

    def _split_table_with_repeated_header(  # 处理整表原子保留或超长表格按行拆片重贴表头
        self,  # 当前切片器实例
        table_lines: list[str],  # 完整表格的逐行字符串列表
        section_path: str,  # 表格所属的章节面包屑路径
        page_num: int | None,  # 表格所在的文档页码
    ) -> list[_MdAtomicBlock]:  # 返回一个或多个表格原子块
        """处理 Markdown 表格：预算内保持整表原子；超长时按行分片且为每片自动重贴表头+分隔线。"""
        full_table = "\n".join(table_lines)  # 拼接整张表格用于 Token 预算检测
        if not self.split_large_tables or self.token_counter.count(full_table) <= self.max_tokens:  # 关闭拆表或整表未超预算时整体保留
            return [  # 返回包含整张表格的单元素列表
                _MdAtomicBlock(  # 构造整表原子块
                    block_type="table",  # 标记块类型为表格
                    text=full_table,  # 保留完整未拆分表格文本
                    section_path=section_path,  # 绑定所属章节面包屑
                    page_num=page_num,  # 透传来源页码
                    extra={"table_header_repeated": False},  # 标记未触发重复表头拆分
                )
            ]

        # 确认第 2 行是表头分隔线 | --- |，否则整体保留避免破坏非标准结构
        if len(table_lines) < 3 or not _TABLE_SEP_RE.match(table_lines[1]):  # 校验是否为标准带表头 Markdown 表格
            return [  # 非标准表格放弃拆分以防破坏结构
                _MdAtomicBlock(  # 构造整表兜底原子块
                    block_type="table",  # 标记块类型为表格
                    text=full_table,  # 原样保留整个非标准表格
                    section_path=section_path,  # 绑定所属章节面包屑
                    page_num=page_num,  # 透传来源页码
                    extra={"table_header_repeated": False},  # 标记未执行表头重复拆分
                )
            ]

        header_lines = table_lines[:2]  # 锁定第 1 行表头 + 第 2 行分隔线
        data_rows = table_lines[2:]  # 剩余所有数据行
        header_tokens = self.token_counter.count("\n".join(header_lines))  # 计算表头本身占用的 Token 开销
        row_budget = max(40, self.max_tokens - header_tokens - 25)  # 为面包屑留 25 Token 缓冲

        sub_blocks: list[_MdAtomicBlock] = []  # 存放拆分后的子表格原子块列表
        batch: list[str] = []  # 当前子表正在累积的数据行批次
        batch_tokens = 0  # 当前批次数据行累计的 Token 数
        for row in data_rows:  # 逐行扫描表格数据行进行装批
            r_tok = self.token_counter.count(row)  # 计算当前数据行的 Token 长度
            if batch and batch_tokens + r_tok > row_budget:  # 加入该行将超预算时先刷出当前批次
                # 刷出当前行批，并强制在顶部粘贴表头 + 分隔线，彻底消灭“无头残表”
                sub_text = "\n".join(header_lines + batch)  # 拼接表头、分隔线与当前行批
                sub_blocks.append(  # 将带完整表头的子表追加到结果列表
                    _MdAtomicBlock(  # 构造子表格原子块
                        block_type="table",  # 标记块类型为表格
                        text=sub_text,  # 填入自包含表头的子表格正文
                        section_path=section_path,  # 绑定所属章节面包屑
                        page_num=page_num,  # 透传来源页码
                        extra={"table_header_repeated": True, "sub_table_part": len(sub_blocks) + 1},  # 标记已重贴表头及子表序号
                    )
                )
                batch = [row]  # 以当前行开启下一个子表数据批次
                batch_tokens = r_tok  # 重置当前批次累计 Token 数
            else:  # 当前行仍可装入本批数据预算内
                batch.append(row)  # 将数据行追加到当前批次
                batch_tokens += r_tok  # 累加当前批次 Token 消耗

        if batch:  # 处理循环结束后的最后一批残余数据行
            sub_text = "\n".join(header_lines + batch)  # 同样在顶部补齐表头与分隔线
            sub_blocks.append(  # 将末尾子表追加到结果列表
                _MdAtomicBlock(  # 构造末尾子表格原子块
                    block_type="table",  # 标记块类型为表格
                    text=sub_text,  # 填入带表头的末尾子表正文
                    section_path=section_path,  # 绑定所属章节面包屑
                    page_num=page_num,  # 透传来源页码
                    extra={  # 记录子表元数据标记
                        "table_header_repeated": len(sub_blocks) > 0,  # 仅当确实发生分片时标记表头重复
                        "sub_table_part": len(sub_blocks) + 1,  # 记录当前为第几个子表分片
                    },
                )
            )
        return sub_blocks  # 返回全部拆出的完整自包含子表块

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 将解析出的原子块按章节装箱生成标准 Chunk
        raw_lines = (doc.content or "").splitlines()  # 统计原始文档总行数用于计算 Frontmatter 偏移
        _, body, _ = parse_governed_markdown(doc.content)  # 剥离 Frontmatter 提取纯 Markdown 正文
        fm_line_offset = len(raw_lines) - len(body.splitlines())  # 保证 md_source_map 对齐原文件 1-based 行号
        blocks = self._parse_blocks(doc, body, fm_line_offset=fm_line_offset)  # 用状态机将正文解析为结构化原子块序列
        if not blocks:  # 未解析出任何有效内容块时返回空列表
            return []  # 避免输出空切片

        chunks: list[Chunk] = []  # 初始化最终输出的切片列表
        cur_blocks: list[_MdAtomicBlock] = []  # 同章节下的当前合桶队列

        def emit_bucket() -> None:  # 封口当前同章节桶并注入结构面包屑与双向 SourceMap
            """将当前章节缓冲区打包为一个标准 Chunk，合并双向 SourceMap 并为 index_text 注入面包屑与业务标签。"""
            nonlocal cur_blocks  # 声明重置外层的当前合桶列表
            if not cur_blocks:  # 缓冲区为空时直接返回，防止产出空切片
                return  # 无块可刷出
            sec_path = cur_blocks[0].section_path  # 同桶块共享一致的章节面包屑路径
            all_pages = sorted({pg for b in cur_blocks for pg in (b.page_nums or ([b.page_num] if b.page_num else [])) if pg})  # 合并有序去重页码列表
            page_num = all_pages[0] if all_pages else None  # 取代表页码
            merged_md_map = merge_md_source_maps([b.md_source_map for b in cur_blocks])  # 计算桶内 Markdown 行号区间包络
            merged_pdf_map = merge_pdf_source_maps([b.pdf_source_map for b in cur_blocks])  # 合并多页 PDF bbox 并集
            merged_assets: list[str] = []  # 合并去重桶内关联视觉资产
            for b in cur_blocks:  # 保序收集资产
                for uri in b.asset_uris:  # 遍历块资产
                    if uri and uri not in merged_assets:  # 去重收录
                        merged_assets.append(uri)  # 保序追加

            block_types = sorted({b.block_type for b in cur_blocks})  # 去重排序统计本切片包含的块类型
            display_body = "\n\n".join(b.text for b in cur_blocks).strip()  # 用空行拼接各原子块作为展示正文
            if self.inject_breadcrumb:  # 根据配置决定是否向索引文本注入路径与业务标签前缀
                # 零 LLM 成本的结构上下文注入：让每个片段天然携带文档名、完整章节层级与可选业务标签
                breadcrumb = format_metadata_prefix(  # 组装层级与可选业务标签前缀（无标签时 100% 保持原格式）
                    source_name=doc.source_name,  # 源文件名
                    section_path=sec_path,  # 章节层级路径
                    labels=doc.labels if self.inject_labels else None,  # 按需追加 > Labels:
                    style="compact",  # 保持 [文档: ... | 路径: ...] 兼容风格
                )
                index_body = f"{breadcrumb}\n{display_body}"  # 将前缀置顶至检索索引文本
            else:  # 关闭面包屑注入时索引文本与展示文本保持一致
                index_body = display_body  # 直接复用原始展示正文建索

            merged_extra: dict[str, Any] = {}  # 合并桶内所有原子块的扩展元数据
            for b in cur_blocks:  # 遍历桶内每个原子块
                merged_extra.update(b.extra)  # 聚合表格表头重复标记与视觉绑定标记

            chunks.append(  # 构造并收集封口后的标准 Chunk
                self.build_chunk(  # 调用基类工厂统一写入契约字段、双向 SourceMap 与计数
                    doc=doc,  # 关联来源文档对象
                    chunk_index=len(chunks),  # 顺序递增的局部切片序号
                    index_text=index_body,  # 含面包屑前缀的高召回检索文本
                    display_text=display_body,  # 干净无冗余前缀的展示与溯源文本
                    section_path=sec_path,  # 写入精确章节层级路径
                    page_num=page_num,  # 透传代表页码
                    page_nums=all_pages,  # 透传完整页码集合
                    md_source_map=merged_md_map,  # 透传 Markdown 行号包络
                    pdf_source_map=merged_pdf_map,  # 透传多页 PDF bbox 并集
                    asset_uris=merged_assets,  # 透传关联视觉资产 URI
                    block_types=block_types,  # 记录本切片涵盖的块类型集合
                    extra=merged_extra,  # 写入聚合后的扩展标记字典
                )
            )
            cur_blocks = []  # 清空当前合桶缓冲区

        for blk in blocks:  # 顺序遍历所有解析出的原子块进行同章节贪心装箱
            # 1. 章节切换时立即刷桶，严格避免跨章节拼接污染上下文
            if cur_blocks and blk.section_path != cur_blocks[0].section_path:  # 检测是否进入新章节
                emit_bucket()  # 立即封口上一章节残余内容

            # 2. 若单个普通超长段落超过预算，升级为 ApeRAG 11 级引号感知递归切分（兼容中英混合与无标点长串）
            if blk.block_type == "paragraph" and self.token_counter.count(blk.text) > self.max_tokens:  # 识别超预算的单个长段落
                emit_bucket()  # 先刷出当前桶，避免超长段与前置内容混拼
                sub_pieces = self._para_splitter.split(blk.text, self.max_tokens, 0)  # 调用 11 级双语引号感知切分器安全拆细
                for sub_txt in sub_pieces:  # 逐片封装并独立刷出
                    cur_blocks = [  # 将子片段封装为继承原块全部溯源信息的段落原子块
                        _MdAtomicBlock(  # 构造细分后的段落原子块
                            block_type="paragraph",  # 保持段落类型不变
                            text=sub_txt,  # 填入拆细后的干净子文本
                            section_path=blk.section_path,  # 继承原段落章节路径
                            page_num=blk.page_num,  # 继承原段落代表页码
                            page_nums=list(blk.page_nums),  # 继承完整页码集合
                            md_source_map=list(blk.md_source_map) if blk.md_source_map else None,  # 继承行包络
                            pdf_source_map=list(blk.pdf_source_map),  # 继承 PDF 坐标
                            asset_uris=list(blk.asset_uris),  # 继承资产
                        )
                    ]
                    emit_bucket()  # 立即刷出该超长段子切片
                continue  # 当前超长段落已全部分片完成，进入下一个原子块

            # 3. 同章节块贪心装箱：检查加上新块后是否超出 Token 预算
            candidate_text = "\n\n".join([b.text for b in cur_blocks] + [blk.text])  # 试算并入当前块后的合桶文本
            if cur_blocks and self.token_counter.count(candidate_text) > self.max_tokens:  # 并入后超预算则先封口已有桶
                emit_bucket()  # 将已有块刷出为独立切片
            cur_blocks.append(blk)  # 将当前原子块装入当前章节桶

        emit_bucket()  # 刷出最后一个桶
        return chunks  # 返回全部结构感知 Markdown 切片


@register_chunker("ast_code")  # 注册基于抽象语法树的代码切片策略
class ASTCodeChunker(BaseChunker):  # 定义实现 CMU cAST 算法的源码切片器
    """源码 AST 语法树切片器（实现 CMU cAST arXiv:2506.15655 的 Split-then-Merge 算法）。"""

    strategy_name = "ast_code"  # 策略唯一注册标识名
    strategy_family = "structure_aware"  # 所属策略家族：第二代结构感知
    description = "基于 tree-sitter 解析代码抽象语法树，超长类/函数递归拆分 + 兄弟节点贪心合并（cAST 算法）"  # 策略功能简介

    def __init__(  # 初始化 cAST 非空白字符预算与源码语言配置
        self,  # 当前切片器实例
        max_non_ws_chars: int = 750,  # 单片允许的最大非空白字符预算
        language: str = "python",  # 目标源码编程语言名称
        inject_scope_header: bool = True,  # 是否在索引代码顶部注入合法注释格式的作用域头
        require_ast: bool = False,  # True 时若缺少 tree-sitter 扩展直接抛出 OptionalDependencyError，False 时优雅降级
        token_counter: TokenCounter | None = None,  # 可选自定义 Token 计数器
    ) -> None:  # 构造函数无返回值
        super().__init__(token_counter=token_counter)  # 初始化父类及分词计数器
        if max_non_ws_chars <= 0:  # 校验非空白字符预算必须为正整数
            raise ValueError("max_non_ws_chars 必须为正整数")  # 预算非法时抛出参数异常
        self.max_non_ws_chars = max_non_ws_chars  # cAST 论文度量：剔除缩进空白后的有效字符预算
        self.language = language.lower()  # 目标源码语言（内置 tree-sitter-python 原生支持）
        self.inject_scope_header = inject_scope_header  # 是否在 index_text 顶部加作用域面包屑注释
        self.require_ast = require_ast  # 是否强制要求 tree-sitter 扩展可用
        self._parser: Any = None  # tree-sitter 解析器实例
        self._missing_ast_hint: str | None = None  # 缺包时的安装提示信息
        self._init_parser()  # 尝试延迟初始化 tree-sitter 语法解析器

    def _init_parser(self) -> None:  # 初始化 tree-sitter 解析器并在缺包时优雅降级或抛 OptionalDependencyError
        """初始化 tree-sitter Python 解析器；未安装可选依赖时按 require_ast 决定报错或优雅降级。"""
        if self.language != "python":  # 非 Python 语言暂走按行回退兜底逻辑
            return  # 保留 self._parser 为 None 直接返回
        try:  # 尝试导入可选依赖 tree-sitter 与 Python 语法库
            import tree_sitter  # 导入 tree-sitter 核心绑定
            import tree_sitter_python  # 导入 Python 语法定义库

            py_lang = tree_sitter.Language(tree_sitter_python.language())  # 构造 Language 对象
            self._parser = tree_sitter.Parser(py_lang)  # 构造 Parser 对象
        except ImportError as exc:  # 缺少可选依赖时提供标准安装指引
            self._parser = None
            self._missing_ast_hint = 'pip install "omniloom[ast]"'
            if self.require_ast:
                raise OptionalDependencyError(
                    package="tree-sitter / tree-sitter-python",
                    extra="ast",
                    feature="ASTCodeChunker Python AST 语法树切分",
                ) from exc
        except Exception:  # 二进制扩展异常或版本不匹配时安全回退
            self._parser = None  # 环境异常时安全回退
            self._missing_ast_hint = 'pip install "omniloom[ast]"'

    @staticmethod  # 声明无需访问实例状态的静态辅助方法
    def _extract_node_name(node: Any, source_bytes: bytes) -> str:  # 提取 AST 类或函数节点的符号名称
        """从 AST 节点（类/函数/装饰器定义）中提取人类可读标识符名称。"""
        target = node  # 默认直接从当前节点查找 name 字段
        if node.type == "decorated_definition":  # 若外层为带装饰器的定义节点
            for child in node.children:  # 遍历子节点定位被装饰的真实类或函数定义
                if child.type in ("class_definition", "function_definition"):  # 找到目标类或函数子节点
                    target = child  # 将名称提取目标切换为内部定义节点
                    break  # 找到后立即结束遍历
        name_node = target.child_by_field_name("name")  # 通过 tree-sitter 字段名获取标识符子节点
        if name_node is not None:  # 存在标识符节点时切取对应 UTF-8 名称
            return source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace")  # 解码并返回符号名称
        return node.type  # 无显式名称时回退返回 AST 节点类型名

    def _cast_split_node(  # cAST 论文核心递归：先自顶向下拆分超长节点，再贪心合并相邻兄弟
        self,  # 当前切片器实例
        node: Any,  # 当前待处理的 tree-sitter AST 节点
        source_bytes: bytes,  # 原始源码的 UTF-8 字节串（供按字节偏移精准切片）
        scope_stack: list[str],  # 从文件名到当前节点外层的作用域路径栈
    ) -> list[tuple[str, str, str]]:  # 返回 (代码片段, 作用域路径, AST节点类型) 元组列表
        """cAST 核心递归函数：节点预算内整块保留；超预算时向下拆解子节点并贪心合并兄弟。"""
        node_text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()  # 按字节起止位置切出当前节点源码
        if not node_text:  # 空白语法节点无需切分，直接返回空列表
            return []  # 终止空节点分支

        node_size = count_non_ws_chars(node_text)  # 使用非空白字符数规避缩进风格差异
        # 判断当前节点是否引入新的类/函数作用域
        next_scope = list(scope_stack)  # 复制父级作用域栈以避免原地污染兄弟节点
        if node.type in ("class_definition", "function_definition", "decorated_definition"):  # 遇到类或函数定义时压入符号名
            symbol = self._extract_node_name(node, source_bytes)  # 提取类或函数标识符名
            if not next_scope or next_scope[-1] != symbol:  # 去重避免装饰器与内部定义重复压栈
                next_scope.append(symbol)  # 将当前符号名压入作用域路径栈

        # 情况 A：当前语法节点整体满足非空白字符预算，直接作为完整语法单元输出
        if node_size <= self.max_non_ws_chars:  # 预算内直接完整保留整个语法子树
            return [(node_text, " > ".join(next_scope), node.type)]  # 返回单条完整语义代码单元

        # 情况 A+（函数完整性保护）：单函数仅轻度超出预算（<= 1.65 倍）时宁可完整保留，严禁把 def 签名与函数体撕裂！
        if node.type == "function_definition" and node_size <= int(self.max_non_ws_chars * 1.65):  # 避免把中等完整函数劈成语法非法残片
            return [(node_text, " > ".join(next_scope), node.type)]  # 整函数原子输出，保障 100% AST 合法

        # 情况 B：当前节点超预算 -> 定位需要展开的子节点列表（类/函数优先展开其 block 体）
        children = list(node.children)  # 默认获取当前节点的全部直接子节点
        header_prefix = ""  # 若拆分超长类或巨型函数定义，保留头部声明防止子片丢失归属
        if node.type == "class_definition":  # 超长类定义优先向下展开其类体方法列表
            body_node = node.child_by_field_name("body")  # 获取类定义中的 block 体子节点
            if body_node is not None:  # 确认存在类体节点
                header_prefix = (  # 截取类体之前的头部签名声明（含类名与基类）
                    source_bytes[node.start_byte : body_node.start_byte]  # 切取类头声明对应的字节区间
                    .decode("utf-8", errors="replace")  # 容错解码为 UTF-8 字符串
                    .strip()  # 去除首尾多余空白与换行
                )
                children = list(body_node.children)  # 将待展开子节点替换为类体内部成员
        elif node.type == "function_definition":  # 巨型单函数（> 1.65 倍预算）仅在函数体语句级切分，严禁拆碎 def 签名！
            body_node = node.child_by_field_name("body")  # 获取函数体 block 节点
            if body_node is not None:  # 存在函数体时先保留函数签名，再按语句块回退拆分
                return self._fallback_line_split(node_text, " > ".join(next_scope), node.type)  # 保守按行切分巨型单函数
        elif node.type == "decorated_definition":  # 超长带装饰器定义透传进入其内部类/函数
            # 将装饰器附加到内部类/函数子节点，防止装饰器孤立
            for child in node.children:  # 遍历子节点查找内部类或函数定义
                if child.type in ("class_definition", "function_definition"):  # 定位实际被装饰的定义节点
                    return self._cast_split_node(child, source_bytes, scope_stack)  # 递归拆解内部定义节点

        # 无可再拆的有意义子节点时，回退按行切分兜底
        named_children = [c for c in children if count_non_ws_chars(  # 过滤纯空白或无实质代码的子节点
            source_bytes[c.start_byte : c.end_byte].decode("utf-8", errors="replace")  # 解码子节点源码以统计有效字符
        ) > 0]  # 仅保留包含非空白有效字符的语法子节点
        # 修复单类/单函数单节点文件误触按行兜底：若唯一子节点本身是可下拆复合定义则继续递归展开
        if len(named_children) == 1 and named_children[0].type in ("class_definition", "function_definition", "decorated_definition"):  # 唯一顶层复合定义继续递归下拆
            return self._cast_split_node(named_children[0], source_bytes, next_scope)  # 避免单类文件过早退化到按行切分
        if len(named_children) <= 1:  # 子节点不可再有效细分（如超长单函数体）时触发兜底
            return self._fallback_line_split(node_text, " > ".join(next_scope), node.type)  # 回退为按行边界安全切分

        # 步骤 1（Split）：对每个子节点递归求语法片段
        child_units: list[tuple[str, str, str]] = []  # 收集所有子节点递归拆分后的原子单元
        for child in named_children:  # 逐一处理每个有意义的语法子节点
            c_text = source_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="replace").strip()  # 提取子节点源码文本
            if not c_text:  # 空文本子节点直接跳过
                continue  # 处理下一个子节点
            if count_non_ws_chars(c_text) > self.max_non_ws_chars:  # 子节点本身依然超预算则继续递归下拆
                child_units.extend(self._cast_split_node(child, source_bytes, next_scope))  # 递归拆解并收集全部子片段
            else:  # 子节点满足预算可直接保留
                c_scope = list(next_scope)  # 基于当前作用域栈派生子节点作用域
                if child.type in ("class_definition", "function_definition", "decorated_definition"):  # 若子节点为类或函数则补充其符号名
                    c_scope.append(self._extract_node_name(child, source_bytes))  # 压入子节点标识符名称
                child_units.append((c_text, " > ".join(c_scope), child.type))  # 记录该合格子节点单元

        # 步骤 2（Greedy Sibling Merge）：贪心合并相邻小兄弟节点（如多行 import / 短辅助函数）
        merged_units: list[tuple[str, str, str]] = []  # 存放贪心合并后的最终语法片段列表
        buf_texts: list[str] = []  # 当前合并桶内累积的兄弟代码文本列表
        buf_scopes: list[str] = []  # 当前合并桶内各兄弟节点的作用域路径列表
        buf_types: list[str] = []  # 当前合并桶内各兄弟节点的 AST 类型列表

        def flush_buf() -> None:  # 封口当前兄弟节点合并桶并视需要补齐所属类声明注释
            nonlocal buf_texts, buf_scopes, buf_types  # 声明重置外层三个合并缓冲区
            if not buf_texts:  # 合并缓冲区为空时直接返回
                return  # 无内容可刷出
            combined = "\n\n".join(buf_texts)  # 用空行拼接相邻兄弟代码片段
            if header_prefix and not combined.lstrip().startswith("class "):  # 若来自被拆分的类体且不含类头声明
                # 为拆分后的类成员补充精简类签名注释，避免丢失所属类上下文
                combined = f"# 所属类声明: {header_prefix}\n{combined}"  # 顶部注入单行合法注释标明所属类
            unique_scopes = list(dict.fromkeys(s for s in buf_scopes if s))  # 保序去重汇总桶内所有作用域路径
            merged_units.append((combined, " | ".join(unique_scopes), ",".join(dict.fromkeys(buf_types))))  # 归档合并后的代码单元与元数据
            buf_texts, buf_scopes, buf_types = [], [], []  # 清空缓冲区准备下一桶兄弟合并

        for u_text, u_scope, u_type in child_units:  # 顺序扫描拆分出的子节点执行贪心合桶
            candidate = "\n\n".join(buf_texts + [u_text])  # 试算并入当前兄弟片段后的合并代码
            if buf_texts and count_non_ws_chars(candidate) > self.max_non_ws_chars:  # 超出非空白字符预算时先刷出当前桶
                flush_buf()  # 封口上一组已满的兄弟节点
            buf_texts.append(u_text)  # 将当前兄弟代码文本装入合并桶
            buf_scopes.append(u_scope)  # 记录当前兄弟节点的作用域路径
            buf_types.append(u_type)  # 记录当前兄弟节点的 AST 类型名

        flush_buf()  # 循环结束后刷出最后一组兄弟节点
        return merged_units  # 返回本层 Split-then-Merge 产出的所有语法单元

    def _fallback_line_split(self, code: str, scope: str, node_type: str) -> list[tuple[str, str, str]]:  # 超长叶子或无解析器时按行保守拆分
        """当单个叶子函数极长或未安装 tree-sitter 时，按行边界保守拆分。"""
        lines = code.splitlines()  # 将源码按行切分以保证不截断单行语句
        out: list[tuple[str, str, str]] = []  # 存放按行合并后的回退片段列表
        buf: list[str] = []  # 当前正在累积的代码行缓冲
        for ln in lines:  # 顺序遍历每一行源码
            candidate = "\n".join(buf + [ln])  # 试算追加本行后的代码长度
            if buf and count_non_ws_chars(candidate) > self.max_non_ws_chars:  # 超出非空白字符预算时刷出已有行
                out.append(("\n".join(buf).strip(), scope, node_type))  # 封装并收集当前回退代码片段
                buf = [ln]  # 用当前行开启下一个回退片段
            else:  # 仍在预算内则继续累积
                buf.append(ln)  # 追加当前行到缓冲队列
        if buf:  # 刷出末尾残余的代码行
            out.append(("\n".join(buf).strip(), scope, node_type))  # 收集最后一个回退片段
        return out  # 返回全部按行保守切分的源码单元

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:  # 对单份源码文件执行 AST 切片并封装为标准 Chunk
        code_text = doc.content.strip()  # 去除源码首尾多余空白行
        if not code_text:  # 空源码文件直接返回空切片列表
            return []  # 避免生成无内容代码切片

        # 若存在可用 tree-sitter 解析器则走真实 AST Split-then-Merge
        if self._parser is not None:  # 检查 tree-sitter 解析器是否就绪
            source_bytes = code_text.encode("utf-8")  # 编码为 UTF-8 字节串供 tree-sitter 解析
            tree = self._parser.parse(source_bytes)  # 生成完整抽象语法树
            raw_units = self._cast_split_node(  # 从语法树根节点启动 cAST 递归切分与合并
                node=tree.root_node,  # 传入 AST 顶层模块根节点
                source_bytes=source_bytes,  # 传入源码字节串用于按字节偏移切片
                scope_stack=[doc.source_name],  # 初始化作用域栈底为源文件名
            )
            ast_backend = "tree_sitter_python"  # 记录本次使用的真实 AST 解析后端
        else:  # 非 Python 或环境缺少 tree-sitter 时走回退路径
            # 非 Python 或缺失解析器时的正则函数/类切分兜底
            raw_units = self._fallback_line_split(code_text, doc.source_name, "fallback_block")  # 按行边界执行兜底切分
            ast_backend = "regex_fallback"  # 记录本次使用了回退切分后端

        chunks: list[Chunk] = []  # 初始化待返回的代码切片列表
        for idx, (snippet, scope_path, node_types) in enumerate(raw_units):  # 遍历每个源码单元及其作用域与语法类型
            if not snippet.strip():  # 跳过可能出现的空代码片段
                continue  # 处理下一个单元
            if self.inject_scope_header:  # 根据配置决定是否在索引文本顶部注入作用域注释
                # 索引文本顶部加单行作用域注释（同时保持合法 Python 语法！）
                index_code = f"# [Code Scope: {scope_path}]\n{snippet}"  # 构造带作用域路径前缀的建索源码
            else:  # 关闭作用域头注入时直接复用原代码片段
                index_code = snippet  # 使用原始代码片段进行向量建索
            chunks.append(  # 组装并收集标准代码 Chunk
                self.build_chunk(  # 调用基类工厂统一写入契约元数据
                    doc=doc,  # 关联来源源码文档对象
                    chunk_index=idx,  # 当前代码片段的顺序索引
                    index_text=index_code,  # 供向量检索与 BM25 建索的源码文本
                    display_text=snippet,  # 干净无额外注入头的展示源码
                    section_path=scope_path,  # 将类/函数作用域路径写入章节路径字段
                    block_types=["ast_code"],  # 标记块类型为 AST 语法树源码切片
                    extra={  # 附带 AST 后端、节点类型与非空白字符预算元数据
                        "ast_backend": ast_backend,  # 记录实际使用的解析后端名称
                        "ast_node_types": node_types,  # 记录该切片包含的 AST 节点类型集合
                        "max_non_ws_chars": self.max_non_ws_chars,  # 记录本次切分使用的非空白字符上限
                        **(
                            {"optional_dependency_hint": self._missing_ast_hint}
                            if self._missing_ast_hint and ast_backend == "regex_fallback"
                            else {}
                        ),
                    },
                )
            )
        return chunks  # 返回全部 AST 源码切片
