"""企业级 Office 全家族深度解析引擎 v3.1（DOCX / PPTX 视觉大模型路线 B / XLSX + 旧版 .doc/.ppt/.xls 自动转换）。

融合 ApeRAG + MinerU + 商用知识治理平台（LlamaParse / Reducto / TextIn）v3.1 核心升级：
1. DOCX 智能双轨解析架构（v3.1 核心升级）：
   - 复杂度探针（`probe_docx_visual_complexity`）毫秒级扫描 `.docx` ZIP 内部 XML（OMML 公式 `<m:oMath>`、SmartArt、扫描图片占比与浮动文本框密度）；
   - **路线 B 自动视觉升级（`DOCXVisualEscalationParser`）**：命中扫描图 Word、重公式（`>=5`）、SmartArt（`>=1`）或重度浮动排版的变异文档时，自动经 LibreOffice + 自包含 `FONTCONFIG_FILE` 渲染为高清 PDF 并移交 `PaddleOCRVLParser` 视觉版面大模型；
   - **路线 A 无损原生 XML 主力（`DOCXDocumentParser v3.1`）**：常规结构化 Word 零视觉损耗直通原生 XML，提供唯一文档 H1 + 零跳级 H2..H6 连续标题树、原生 `<w:numPr>` 多级有序/无序紧致列表、递归非 TOC `<w:sdt>` 内容控件遍历、`<w:txbxContent>` 文本框气泡、脚注/尾注与内嵌图表 XML 数据还原、严格 VLM 预算守卫与 `[DECORATIVE]` 哨兵零孤儿过滤、多行引用块渲染以及 MD5 资产池去重；
2. PPTXVisualVLParser（路线 B 主力，v3.1 核心重构）：
   - 临时 XML 预处理自动放宽 `wrap="none"` 过窄文本框（规避 LibreOffice 组合内叠字缺陷），
     并通过自包含 `FONTCONFIG_FILE` 注入系统与用户中文字体映射（彻底解决微软雅黑/方正字体在 macOS/Linux 渲染丢失）；
   - 无头调用 LibreOffice 将 `.pptx` 渲染为高保真 `.pdf`，直接复用 `PaddleOCR-VL-1.8` 视觉版面大模型解析全部幻灯片，
     叠加 MinerU 吞字安全护栏、真实 `pt` 级 `bbox` 回绑、真实主标题提取、Prompt 模板代码围栏隔离防标题树污染、
     无截断 VLM 图表/架构图理解（自动过滤纯装饰/肖像噪图）、XML 侧车无损回填全部演讲者备注，
     并同步导出全页 `vision_index` 高清图无缝对接页面级多模态视觉 RAG；
3. PPTXDocumentParser（离线极简兜底）：当宿主机无 LibreOffice 或未配置视觉模型凭据时，通过 `FallbackError` 自动承接；
4. XLSXDocumentParser：合并单元格完整展开 + Banner/说明型判别 + GFM 总表与主键语义卡片双视图 + 原子双轨输出；
5. LegacyOfficeParser：旧版二进制 `.doc/.ppt/.xls` 自动无头转换后无缝移交现代引擎。
"""

from __future__ import annotations  # 启用延迟类型注解解析

import datetime as dt  # 规范化 Excel 日期时间格式
import hashlib  # 统计重复装饰 Logo 的图片哈希频次
import io  # 用 Pillow 读取图片像素尺寸
import os  # 构造挂载 FONTCONFIG_FILE 的隔离环境变量
import re  # 正则识别标题层级、代码特征、Prompt 指令与谢幕页
import shutil  # 探测系统是否安装 LibreOffice soffice 命令行工具
import subprocess  # 以无头模式调用 soffice 转换 PPTX 与旧版 Office 文档
import tempfile  # 为无头渲染与转换提供独立自动清理临时目录
import time  # 统计单文档解析耗时
import xml.etree.ElementTree as ET  # 解析 Word 脚注与内嵌图表 XML 数据
import zipfile  # 快速探查 .docx ZIP 内嵌图表、SmartArt 与 OMML 数学公式复杂度
from collections import Counter, OrderedDict  # 统计重复图频次与保序分组
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path  # 统一跨平台路径管理
from typing import Any  # 类型标注

import httpx

from omniloom.contracts import ModelClientProtocol
from omniloom.errors import ConfigurationError, LeaseExpiredError

from .base_parser import BaseDocumentParser
from .extensions import export_vision_index_pages
from .models import ParsedBlock, ParsedDocumentResult, ParsedPage, make_fallback_error
from .pdf_parser import (
    PaddleOCRVLParser,
    _expand_html_table_to_matrix,
    _match_cloud_image_url,
    _normalize_cloud_markdown_math,
    _pixel_bbox_to_pdf_bbox,
    _strip_trailing_chrome_lines,
    is_paddle_client_configured,
    normalize_ocr_result,
)
from .text_utils import (
    check_replacement_safety,
    clean_text,
    compute_file_sha256,
    format_vlm_blockquote,
    has_math_content,
    import_pymupdf,
    matrix_to_markdown_and_json,
    normalize_image_to_png,
    normalize_markdown_math,
    require_dependency,
)

# 可选 Office 依赖按需导入（缺失时在调用对应解析器时抛出 OptionalDependencyError）
try:
    import openpyxl
except ImportError:  # pragma: no cover
    openpyxl = None  # type: ignore[assignment]

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

try:
    from docx import Document as DocxDocument
    from docx.oxml.ns import qn
    from docx.table import Table as DocxTable
    from docx.text.paragraph import Paragraph as DocxParagraph
except ImportError:  # pragma: no cover
    DocxDocument = None  # type: ignore[assignment]
    qn = None  # type: ignore[assignment]
    DocxTable = None  # type: ignore[assignment]
    DocxParagraph = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

try:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    from pptx.oxml.ns import qn as pptx_qn
except ImportError:  # pragma: no cover
    Presentation = None  # type: ignore[assignment]
    MSO_SHAPE_TYPE = None  # type: ignore[assignment]
    pptx_qn = None  # type: ignore[assignment]

_PPTX_AV_MEDIA_EXTS = {
    ".mp4", ".mov", ".avi", ".wmv", ".mkv", ".flv", ".m4v", ".webm",
    ".mp3", ".wav", ".m4a", ".wma", ".ogg", ".aac", ".flac",
}


@contextmanager
def _open_pptx_memory_safe(
    file_path: Path,
    *,
    strip_av_media: bool = True,
    av_threshold_bytes: int = 2 * 1024 * 1024,
) -> Iterator[tuple[Path, dict[str, int]]]:
    """内存安全打开超大 PPTX：流式剥离百兆级嵌入音视频字节，100% 保留文本、表格、图片与关系完整性。"""
    meta = {"av_media_stripped_count": 0, "av_media_stripped_bytes": 0}
    if not strip_av_media or not file_path.exists():
        yield file_path, meta
        return

    av_entries: list[tuple[str, int]] = []
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            for info in zf.infolist():
                low_name = info.filename.lower()
                if low_name.startswith("ppt/media/"):
                    ext = Path(low_name).suffix
                    if ext in _PPTX_AV_MEDIA_EXTS and info.file_size >= av_threshold_bytes:
                        av_entries.append((info.filename, info.file_size))
    except zipfile.BadZipFile:
        yield file_path, meta
        return

    if not av_entries:
        yield file_path, meta
        return

    av_set = {name for name, _ in av_entries}
    meta["av_media_stripped_count"] = len(av_entries)
    meta["av_media_stripped_bytes"] = sum(sz for _, sz in av_entries)

    with tempfile.TemporaryDirectory(prefix="omniloom_pptx_lite_") as tmp_dir:
        lite_path = Path(tmp_dir) / file_path.name
        with (
            zipfile.ZipFile(file_path, "r") as zin,
            zipfile.ZipFile(lite_path, "w", compression=zipfile.ZIP_STORED) as zout,
        ):
            for info in zin.infolist():
                if info.filename in av_set:
                    zout.writestr(info.filename, b"")
                else:
                    zout.writestr(info, zin.read(info.filename))
        yield lite_path, meta

# OOXML 命名空间与通用解析常量
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"  # WordprocessingML 主命名空间
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"  # OMML 数学公式命名空间
C_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"  # DrawingML 内嵌图表命名空间
MC_FALLBACK_TAG = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"  # 兼容性回退分支（需跳过防文本框重复提取）
NS_A_BLIP = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"  # DrawingML 嵌入式图片节点 <a:blip> 完整限定名
NS_V_IMAGEDATA = "{urn:schemas-microsoft-com:vml}imagedata"  # 旧版 VML 嵌入式图片节点 <v:imagedata>
NS_R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"  # 图片引用关系属性 r:embed
MONO_FONT_HINTS = ("mono", "consolas", "courier", "fira", "jetbrains", "menlo", "source code")  # 等宽代码字体启发式关键字
_VLM_SKIP_SENTINEL_RE = re.compile(r"\[(?:DECORATIVE|NO_DIAGRAM)\]", re.I)  # 识别 VLM 返回的纯装饰/无流程图跳过哨兵标记（DOCX 与 PPTX 共用）
_ORDERED_NUM_FMTS = {  # OOXML 中代表有序编号列表的 numFmt 集合
    "decimal", "lowerLetter", "upperLetter", "lowerRoman", "upperRoman",  # 西文与罗马编号
    "chineseCounting", "chineseCountingThousand", "ideographTraditional", "japaneseCounting",  # 中日文序号
}
_LEADING_BULLET_RE = re.compile(r"^[•·●▪▸◦‣]\s+")  # 剥离列表项文本头部残留的手工圆点防重复渲染

# PPTX 结束/谢幕页正则（无实质知识价值，治理阶段主动跳过以防噪声入库）
END_SLIDE_RE = re.compile(  # 匹配常见中英文谢幕/致谢/Q&A 页标题
    r"^(?:thank\s*you!?|thanks!?|q\s*&\s*a|谢谢(?:观看|聆听|大家)?[!！。]*|感谢(?:聆听|观看|大家)?[!！。]*)$",  # 正则模式拼接子句
    re.I,  # 延续当前语句参数与表达式配置
)

# Excel 表头与逻辑主键列启发式关键字
GROUP_COL_HINTS = ("部门", "天数", "阶段", "模块", "项目", "类别", "dept", "stage", "phase")  # 语义卡片分组主键列优先关键字
SUBTITLE_COL_HINTS = ("预算项", "章节", "主题", "名称", "子项", "topic", "item", "title")  # 子标题列辅助关键字


# ==============================================================================
# 1. Word (.docx) 严格保序多模态解析器（接入 MD5 资产池 + 原子双轨导出）
# ==============================================================================


def _detect_docx_heading_level(para: DocxParagraph) -> int:  # 检测 Word 段落原始标题层级（1~5 级，0 表示正文）
    """从 Word 段落样式名或底层 XML <w:outlineLvl> 识别原始标题层级（1~5），0 表示正文。"""  # 函数文档字符串
    style_name = ((para.style.name if para.style else "") or "").lower().strip()  # 读取并小写化样式名
    m = re.match(r"^(?:heading|标题)\s*(\d)$", style_name)  # 匹配 Heading N 或 标题 N
    if m:  # 命中标准标题样式
        return min(5, max(1, int(m.group(1))))  # 保留 1~5 级（落盘时文档根占 H1，节标题下移至 H2~H6）
    if style_name in ("title", "标题"):  # 兼容文档主标题样式
        return 1  # 映射为一级原始标题
    p_pr = para._p.find(qn("w:pPr"))  # 查找底层段落属性节点
    if p_pr is not None:  # 存在段落属性时检查自定义大纲级别
        ol = p_pr.find(qn("w:outlineLvl"))  # 查找 <w:outlineLvl>
        if ol is not None and (ol.get(qn("w:val")) or "").isdigit():  # 校验大纲值为数字
            lvl = int(ol.get(qn("w:val"))) + 1  # OOXML 0-based 大纲转为 1-based
            if 1 <= lvl <= 5:  # 有效层级范围
                return lvl  # 返回大纲层级
    return 0  # 判定为普通正文段落


def _is_docx_code_para(para: DocxParagraph) -> bool:  # 判断 Word 段落是否为代码块内容
    """结合样式名、段落灰底纹（<w:shd>）与等宽字体占比，识别 Word 中的代码块段落。"""  # 函数文档字符串
    txt = (para.text or "").strip()  # 读取段落去空白文本
    if not txt:  # 空段落直接排除
        return False  # 返回 False
    style_name = ((para.style.name if para.style else "") or "").lower()  # 读取小写样式名
    if any(k in style_name for k in ("code", "代码", "preformatted")):  # 命中代码样式
        return True  # 认定为代码块
    p_pr = para._p.find(qn("w:pPr"))  # 检查段落背景底纹
    if p_pr is not None:  # 存在段落属性
        shd = p_pr.find(qn("w:shd"))  # 查找底纹节点
        if shd is not None:  # 存在底纹配置
            fill = (shd.get(qn("w:fill")) or "").upper()  # 提取底纹色值
            if fill and fill not in ("AUTO", "FFFFFF", "NONE"):  # 非白非透明高亮底纹
                return True  # 判定为代码块
    mono_len, tot_len = 0, 0  # 统计等宽字体字符占比
    for run in para.runs:  # 遍历段落样式片段
        rt = (run.text or "").strip()  # 非空文本
        if not rt:  # 跳过空白片段
            continue  # 继续
        tot_len += len(rt)  # 累计总长
        if any(h in (run.font.name or "").lower() for h in MONO_FONT_HINTS):  # 命中等宽代码字体
            mono_len += len(rt)  # 累计等宽字符数
    return tot_len >= 6 and (mono_len / tot_len) >= 0.65  # 长度 >= 6 且等宽占比 >= 65% 判定为代码块


def _extract_docx_table_matrix(table: DocxTable) -> list[list[str]]:  # 将 Word 表格展开为无合并断层的二维文本矩阵
    """完整展开 Word 表格的水平合并（gridSpan）与垂直合并（vMerge），消除跨行/跨列语义断层。"""  # 函数文档字符串
    matrix: list[list[str]] = []  # 输出二维矩阵
    vmerge_carry: dict[int, str] = {}  # 记录每列最近一次 vMerge restart 的主值
    for tr in table._tbl.findall(qn("w:tr")):  # 遍历每一物理行 <w:tr>
        row_cells: list[str] = []  # 当前行展开后的逻辑单元格列表
        col_cursor = 0  # 当前逻辑列游标
        for tc in tr.findall(qn("w:tc")):  # 遍历行内物理单元格 <w:tc>
            tc_pr = tc.find(qn("w:tcPr"))  # 单元格属性节点
            grid_span = 1  # 默认水平跨 1 列
            vmerge_state: str | None = None  # 默认无纵向合并
            if tc_pr is not None:  # 解析合并属性
                gs = tc_pr.find(qn("w:gridSpan"))  # 水平跨列节点
                if gs is not None and (gs.get(qn("w:val")) or "").isdigit():  # 合法跨列数
                    grid_span = int(gs.get(qn("w:val")))  # 读取水平跨列数
                vm = tc_pr.find(qn("w:vMerge"))  # 垂直合并节点
                if vm is not None:  # 存在垂直合并声明
                    vmerge_state = vm.get(qn("w:val")) or "continue"  # 省略 val 按规范等价 continue
            p_texts = ["".join(t.text or "" for t in p_el.iter(qn("w:t"))).strip() for p_el in tc.findall(qn("w:p"))]  # 抽取单元格内全部段落文本
            cell_txt = clean_text(" ".join(t for t in p_texts if t))  # 拼接清洗
            for offset in range(grid_span):  # 展开到对应全部逻辑列
                c_idx = col_cursor + offset  # 绝对列索引
                if vmerge_state == "continue":  # 垂直续接行继承上方主值
                    val = cell_txt or vmerge_carry.get(c_idx, "")  # 优先保留自身非空值否则向下回填
                else:  # 普通单元格或垂直合并起点
                    val = cell_txt  # 使用自身值
                    if vmerge_state == "restart":  # 记录垂直合并起点主值
                        vmerge_carry[c_idx] = val  # 缓存供后续行继承
                    else:  # 普通单元格清空历史缓存防误串行
                        vmerge_carry.pop(c_idx, None)  # 清除缓存
                row_cells.append(val)  # 写入展开值
            col_cursor += grid_span  # 推进列游标
        if any(row_cells):  # 过滤全空行
            matrix.append(row_cells)  # 追加有效行
    return matrix  # 返回规整二维矩阵


def _guess_code_lang(code_text: str) -> str:  # 根据代码特征推断 Markdown 代码围栏语言
    """根据代码内容启发式推断 Markdown 代码围栏语言标签。"""  # 函数文档字符串
    if re.search(r"^\s*(def |class |import |from .+ import )", code_text, re.M):  # Python 特征
        return "python"  # 返回 python
    if re.search(r"^\s*(#!/bin/bash|curl |conda |python |bash |export )", code_text, re.M):  # Bash 特征
        return "bash"  # 返回 bash
    return "text"  # 默认兜底 text


def _build_docx_numbering_map(file_path: Path) -> dict[tuple[str, str], str]:  # 从 word/numbering.xml 构建 (numId, ilvl) -> numFmt 映射表
    """解析 .docx ZIP 内的 word/numbering.xml，还原每个列表编号实例各缩进层级的真实格式（bullet/decimal 等）。"""  # 函数文档字符串
    num_fmt_map: dict[tuple[str, str], str] = {}  # 输出映射表：(numId, ilvl) -> numFmt
    try:  # 安全打开 ZIP 容错处理无编号定义的极简文档
        with zipfile.ZipFile(file_path, "r") as zf:  # 只读打开 .docx 压缩包
            if "word/numbering.xml" not in zf.namelist():  # 不存在编号定义表时直接返回空字典
                return num_fmt_map  # 返回空映射
            root = ET.fromstring(zf.read("word/numbering.xml"))  # 解析 numbering XML 根节点
    except Exception:  # 损坏或受限 XML 静默降级
        return num_fmt_map  # 返回空映射

    w = f"{{{W_NS}}}"  # 预拼接 WordprocessingML 命名空间前缀
    abstract_map: dict[str, dict[str, str]] = {}  # 缓存 abstractNumId -> {ilvl: numFmt}
    for abs_el in root.findall(f"{w}abstractNum"):  # 遍历所有抽象编号模板
        abs_id = abs_el.get(f"{w}abstractNumId")  # 读取抽象编号 ID
        if abs_id is None:  # 跳过异常节点
            continue  # 下一项
        lvl_map: dict[str, str] = {}  # 当前模板各缩进层级格式字典
        for lvl_el in abs_el.findall(f"{w}lvl"):  # 遍历每一缩进层级 <w:lvl>
            ilvl = lvl_el.get(f"{w}ilvl", "0")  # 读取 0-based 缩进层级
            nf = lvl_el.find(f"{w}numFmt")  # 查找格式子节点 <w:numFmt>
            lvl_map[ilvl] = (nf.get(f"{w}val") or "bullet") if nf is not None else "bullet"  # 记录格式名
        abstract_map[abs_id] = lvl_map  # 登记抽象模板

    for num_el in root.findall(f"{w}num"):  # 遍历具体文档列表实例 <w:num>
        num_id = num_el.get(f"{w}numId")  # 读取实例编号 ID
        abs_ref = num_el.find(f"{w}abstractNumId")  # 指向所属抽象模板
        if num_id is None or abs_ref is None:  # 缺少关键属性跳过
            continue  # 下一项
        abs_id = abs_ref.get(f"{w}val") or ""  # 提取抽象模板 ID
        merged_lvls = dict(abstract_map.get(abs_id, {}))  # 复制模板层级映射
        for ov in num_el.findall(f"{w}lvlOverride"):  # 应用实例级 <w:lvlOverride> 覆写定义
            ov_ilvl = ov.get(f"{w}ilvl", "0")  # 覆写层级
            ov_lvl = ov.find(f"{w}lvl")  # 覆写层级节点
            if ov_lvl is not None:  # 存在完整覆写节点
                ov_nf = ov_lvl.find(f"{w}numFmt")  # 读取覆写格式
                if ov_nf is not None and ov_nf.get(f"{w}val"):  # 有效格式值
                    merged_lvls[ov_ilvl] = ov_nf.get(f"{w}val") or "bullet"  # 覆盖模板默认格式
        for ilvl, fmt in merged_lvls.items():  # 写入扁平查询表
            num_fmt_map[(num_id, ilvl)] = fmt  # 建立 (numId, ilvl) -> numFmt 索引
    return num_fmt_map  # 返回完整列表格式映射


def _get_docx_list_info(  # 判定段落是否属于 Word 原生列表并返回 (列表ID, 缩进级, 是否有序)
    para: DocxParagraph,  # 当前 Word 段落对象
    numbering_map: dict[tuple[str, str], str],  # 预构建的编号格式映射表
) -> tuple[str, int, bool] | None:  # 返回 (num_id, ilvl, is_ordered) 或 None（非列表段落）
    """识别 Word 段落的原生 <w:numPr> 或列表样式，返回 (num_id, ilvl, is_ordered)。"""  # 函数文档字符串
    p_pr = para._p.find(qn("w:pPr"))  # 查找段落属性节点
    if p_pr is not None:  # 检查段落级直接声明的 <w:numPr>
        num_pr = p_pr.find(qn("w:numPr"))  # 查找编号属性节点
        if num_pr is not None:  # 命中原生编号列表段落
            num_id_el = num_pr.find(qn("w:numId"))  # 列表实例 ID 节点
            ilvl_el = num_pr.find(qn("w:ilvl"))  # 缩进级别节点
            num_id = (num_id_el.get(qn("w:val")) or "") if num_id_el is not None else ""  # 读取 numId
            if num_id and num_id != "0":  # numId="0" 在 OOXML 规范中表示显式取消列表
                ilvl_str = (ilvl_el.get(qn("w:val")) or "0") if ilvl_el is not None else "0"  # 读取缩进层级串
                ilvl = int(ilvl_str) if ilvl_str.isdigit() else 0  # 转为整数缩进级
                fmt = numbering_map.get((num_id, str(ilvl)), "bullet")  # 查表获取真实编号格式
                return num_id, min(ilvl, 4), (fmt in _ORDERED_NUM_FMTS)  # 返回列表元信息

    style_name = ((para.style.name if para.style else "") or "").lower().strip()  # 兜底检查由样式继承的列表段落
    if any(k in style_name for k in ("list number", "编号")):  # 命中样式定义有序列表
        m = re.search(r"(\d+)$", style_name)  # 尝试提取 List Number 2/3 等层级尾号
        ilvl = max(0, int(m.group(1)) - 1) if m else 0  # 转为 0-based 缩进级
        return f"style_ord_{ilvl}", min(ilvl, 4), True  # 返回有序列表信息
    if any(k in style_name for k in ("list bullet", "项目符号")):  # 命中样式定义无序列表
        m = re.search(r"(\d+)$", style_name)  # 提取层级尾号
        ilvl = max(0, int(m.group(1)) - 1) if m else 0  # 转为 0-based 缩进级
        return f"style_bul_{ilvl}", min(ilvl, 4), False  # 返回无序列表信息
    return None  # 普通非列表段落


def _is_toc_sdt(sdt_el: Any) -> bool:  # 判别 <w:sdt> 内容控件是否为 Word 自动目录（TOC）
    """判断 <w:sdt> 结构化内容控件是否为自动目录（Table of Contents），是则跳过以防陈旧页码污染检索。"""  # 函数文档字符串
    sdt_pr = sdt_el.find(qn("w:sdtPr"))  # 查找控件属性节点
    if sdt_pr is not None:  # 存在属性节点时检查 docPartGallery
        for gal in sdt_pr.iter(qn("w:docPartGallery")):  # 遍历图库标识
            val = (gal.get(qn("w:val")) or "").lower()  # 读取类型名
            if "table of contents" in val or val == "toc":  # 命中标准自动目录标识
                return True  # 确认属于自动目录
    for instr in sdt_el.iter(qn("w:instrText")):  # 兜底检查域代码（如 `TOC \o "1-3"`）
        if re.search(r"\bTOC\b", instr.text or "", re.I):  # 命中 TOC 域指令
            return True  # 确认属于自动目录
    return False  # 判定为普通业务内容控件（必须递归保留！）


def _iter_docx_body_elements(container_el: Any) -> Any:  # 按文档阅读顺序递归产出 <w:p> 与 <w:tbl>（穿透非 TOC <w:sdt>）
    """按严格阅读顺序遍历 <w:body> 子节点，自动跳过 TOC 目录控件并递归展开非 TOC <w:sdt> 内容控件。"""  # 函数文档字符串
    p_tag, tbl_tag, sdt_tag, sdt_content_tag = qn("w:p"), qn("w:tbl"), qn("w:sdt"), qn("w:sdtContent")  # 缓存常用标签名
    for child in container_el.iterchildren():  # 严格保序遍历直接子节点
        tag = child.tag  # 读取当前节点标签
        if tag == p_tag:  # 段落节点
            yield ("p", child)  # 产出段落
        elif tag == tbl_tag:  # 表格节点
            yield ("tbl", child)  # 产出表格
        elif tag == sdt_tag:  # 结构化内容控件（SDT）
            if _is_toc_sdt(child):  # 拦截自动目录防页码噪声
                continue  # 跳过 TOC
            sdt_content = child.find(sdt_content_tag)  # 定位控件正文容器
            if sdt_content is not None:  # 递归展开非 TOC 控件内嵌段落与表格
                yield from _iter_docx_body_elements(sdt_content)  # 递归产出内部元素


def _extract_paragraph_textboxes(p_el: Any) -> list[str]:  # 提取段落内嵌浮动文本框（<w:txbxContent>）且规避 mc:Fallback 重复
    """遍历段落内嵌套的 <w:txbxContent> 文本框气泡，主动跳过 <mc:Fallback> 兼容副本避免文字翻倍。"""  # 函数文档字符串
    txbx_tag, p_tag, t_tag = qn("w:txbxContent"), qn("w:p"), qn("w:t")  # 预解析标签名
    collected: list[str] = []  # 收集清洗后的文本框内容
    seen: set[str] = set()  # 去重集合防止同名嵌套副本

    def _walk(node: Any) -> None:  # 深度优先遍历并裁剪 <mc:Fallback> 子树
        for ch in node:  # 遍历子节点
            if ch.tag == MC_FALLBACK_TAG:  # 跳过 Office 向下兼容回退分支防重复提取
                continue  # 剪枝跳过
            if ch.tag == txbx_tag:  # 命中有效文本框内容容器
                lines: list[str] = []  # 收集文本框内部逐行段落
                for tp in ch.findall(p_tag):  # 提取文本框内部各段文本
                    txt = normalize_markdown_math(clean_text("".join(t.text or "" for t in tp.iter(t_tag))))  # 清洗段落文本
                    if txt:  # 保留非空行
                        lines.append(txt)  # 收集行
                joined = "\n".join(lines).strip()  # 拼合为完整文本框内容
                if joined and joined not in seen:  # 非空且未重复时登记
                    seen.add(joined)  # 记入去重集
                    collected.append(joined)  # 加入返回列表
            else:  # 继续向非回退子树下探
                _walk(ch)  # 递归遍历

    _walk(p_el)  # 启动当前段落子树扫描
    return collected  # 返回去重后的文本框列表


def _extract_docx_extras_from_zip(file_path: Path) -> tuple[list[tuple[str, str]], list[tuple[str, list[list[str]]]]]:  # 提取 Word 脚注/尾注与内嵌图表 XML 数据
    """直接读取 .docx ZIP 内的 footnotes.xml / endnotes.xml 与 charts/chart*.xml，零依赖补齐脚注与原生图表数据表。"""  # 函数文档字符串
    notes: list[tuple[str, str]] = []  # 收集 (编号标签, 脚注/尾注正文)
    charts: list[tuple[str, list[list[str]]]] = []  # 收集 (图表标题, 二维数据矩阵)
    w, c = f"{{{W_NS}}}", f"{{{C_NS}}}"  # 命名空间前缀
    try:  # 安全打开 ZIP 容器
        with zipfile.ZipFile(file_path, "r") as zf:  # 只读打开 .docx
            names = zf.namelist()  # 读取全部条目清单
            for part_name, tag_name, prefix in (  # 依次提取脚注与尾注
                ("word/footnotes.xml", f"{w}footnote", "脚注"),  # 脚注 XML 路径与标签
                ("word/endnotes.xml", f"{w}endnote", "尾注"),  # 尾注 XML 路径与标签
            ):
                if part_name not in names:  # 未含该部件跳过
                    continue  # 下一项
                root = ET.fromstring(zf.read(part_name))  # 解析 XML
                for item in root.findall(tag_name):  # 遍历每条注释
                    ntype = (item.get(f"{w}type") or "").lower()  # 检查系统分隔符类型
                    if ntype in ("separator", "continuationseparator", "continuationnotice"):  # 过滤 Word 内部横线分隔符
                        continue  # 跳过系统占位项
                    nid = item.get(f"{w}id") or "?"  # 读取注释编号
                    txt = normalize_markdown_math(clean_text("".join(t.text or "" for t in item.iter(f"{w}t"))))  # 提取全部文字
                    if txt:  # 保留非空注释
                        notes.append((f"{prefix} [{nid}]", txt))  # 登记注释条目

            chart_parts = sorted(n for n in names if re.fullmatch(r"word/charts/chart\d+\.xml", n))  # 定位全部内嵌 DrawingML 图表
            for idx, cp in enumerate(chart_parts, start=1):  # 逐个解析图表数据序列
                croot = ET.fromstring(zf.read(cp))  # 解析图表 XML
                title_el = croot.find(f".//{c}title")  # 查找图表标题节点
                title_txt = clean_text(" ".join(t.text or "" for t in title_el.iter() if t.tag.endswith("}t") and t.text)) if title_el is not None else ""  # 提取图表标题
                chart_title = title_txt or f"内嵌图表 {idx}"  # 缺省标题兜底
                series_list = croot.findall(f".//{c}ser")  # 提取所有数据系列 <c:ser>
                if not series_list:  # 无数据系列跳过
                    continue  # 下一图表
                cats: list[str] = []  # 横轴类目列表
                first_cat = series_list[0].find(f".//{c}cat")  # 从首个系列读取类目轴标签
                if first_cat is not None:  # 存在类目轴
                    cats = [clean_text(v.text or "") for v in first_cat.findall(f".//{c}v") if (v.text or "").strip()]  # 提取全部类目名
                ser_names: list[str] = []  # 系列列名列表
                ser_vals: list[list[str]] = []  # 各系列数值列
                for s_idx, ser in enumerate(series_list, start=1):  # 解析每个数据系列
                    tx_el = ser.find(f"{c}tx")  # 系列名称节点
                    sname = clean_text(" ".join(v.text or "" for v in tx_el.findall(f".//{c}v"))) if tx_el is not None else f"系列{s_idx}"  # 提取系列名
                    val_el = ser.find(f"{c}val")  # 数值节点
                    vals = [clean_text(v.text or "") for v in val_el.findall(f".//{c}v")] if val_el is not None else []  # 提取全部数值
                    if vals:  # 仅保留非空数据列
                        ser_names.append(sname or f"系列{s_idx}")  # 登记系列名
                        ser_vals.append(vals)  # 登记数值列
                if not ser_vals:  # 无有效数值跳过
                    continue  # 下一图表
                n_rows = max(len(cats), max(len(v) for v in ser_vals))  # 计算总数据行数
                matrix: list[list[str]] = [["类目"] + ser_names]  # 构造规整表头行
                for r in range(n_rows):  # 逐行填充二维矩阵
                    cat_lbl = cats[r] if r < len(cats) else f"项{r + 1}"  # 行类目名
                    row = [cat_lbl] + [sv[r] if r < len(sv) else "" for sv in ser_vals]  # 拼接各系列数值
                    matrix.append(row)  # 追加数据行
                charts.append((chart_title, matrix))  # 登记完整图表数据矩阵
    except Exception:  # 容错：ZIP/XML 异常绝不中断主解析
        pass  # 安全忽略扩展读取错误
    return notes, charts  # 返回脚注列表与图表数据矩阵列表


def probe_docx_visual_complexity(file_path: Path) -> dict[str, Any]:  # 毫秒级探查 .docx XML 复杂度，决定走原生无损 XML（路线 A）还是自动升级视觉大模型（路线 B）
    """快速扫描 .docx ZIP 内部 XML 特征，识别扫描型 Word、重 OMML 数学公式、SmartArt 或重度浮动文本框文档。"""  # 函数文档字符串
    probe: dict[str, Any] = {  # 初始化诊断报告字段
        "omath_count": 0,  # OMML 原生数学公式节点数（<m:oMath>）
        "smartart_count": 0,  # 内嵌 SmartArt 逻辑图数量（word/diagrams/data*.xml）
        "txbx_count": 0,  # 浮动文本框数量（去重 mc:Fallback 后的 <w:txbxContent>）
        "chart_count": 0,  # 内嵌 DrawingML 图表数量
        "image_count": 0,  # 正文内嵌图片节点数
        "body_text_chars": 0,  # 正文非空白纯文本字数（剔除自动目录）
        "has_footnotes": False,  # 是否包含脚注/尾注部件
        "escalation_reasons": [],  # 触发路线 B 视觉升级的具体原因列表
        "needs_visual_escalation": False,  # 是否必须升级至 LibreOffice -> PaddleOCR-VL 视觉路线 B
    }
    w, m = f"{{{W_NS}}}", f"{{{M_NS}}}"  # 命名空间前缀
    try:  # 只读打开 .docx ZIP 容器做轻量探针分析（通常 < 15ms）
        with zipfile.ZipFile(file_path, "r") as zf:  # 打开 ZIP
            names = zf.namelist()  # 获取部件列表
            probe["smartart_count"] = sum(1 for n in names if re.fullmatch(r"word/diagrams/data\d+\.xml", n))  # 统计 SmartArt
            probe["chart_count"] = sum(1 for n in names if re.fullmatch(r"word/charts/chart\d+\.xml", n))  # 统计内嵌图表
            probe["has_footnotes"] = ("word/footnotes.xml" in names) or ("word/endnotes.xml" in names)  # 检查脚注/尾注
            if "word/document.xml" in names:  # 扫描正文 XML 特征
                root = ET.fromstring(zf.read("word/document.xml"))  # 解析 document.xml
                body = root.find(f"{w}body")  # 定位正文体
                target = body if body is not None else root  # 兜底根节点

                omath_cnt = txbx_cnt = img_cnt = text_chars = 0  # 初始化计数器

                def _scan(node: Any) -> None:  # 递归扫描并裁剪 <mc:Fallback> 与 TOC 目录
                    nonlocal omath_cnt, txbx_cnt, img_cnt, text_chars  # 更新外层计数
                    for ch in node:  # 遍历子节点
                        tg = ch.tag  # 节点标签
                        if tg == MC_FALLBACK_TAG:  # 跳过兼容回退副本防双倍计数
                            continue  # 剪枝
                        if tg == f"{w}sdt" and _is_toc_sdt(ch):  # 跳过自动目录防虚假字数掩盖扫描件
                            continue  # 跳过目录
                        if tg == f"{m}oMath":  # 命中 OMML 数学公式
                            omath_cnt += 1  # 公式计数 +1
                            continue  # 公式内部不再重复计子节点
                        if tg == f"{w}txbxContent":  # 命中浮动文本框
                            txbx_cnt += 1  # 文本框计数 +1
                        elif tg in (NS_A_BLIP, NS_V_IMAGEDATA):  # 命中正文图片节点
                            img_cnt += 1  # 图片计数 +1
                        elif tg == f"{w}t" and ch.text:  # 累计非空白正文字数
                            text_chars += len(re.sub(r"\s+", "", ch.text))  # 计入有效字数
                        _scan(ch)  # 继续递归扫描

                _scan(target)  # 执行正文 XML 扫描
                probe["omath_count"] = omath_cnt  # 回填公式数
                probe["txbx_count"] = txbx_cnt  # 回填文本框数
                probe["image_count"] = img_cnt  # 回填图片数
                probe["body_text_chars"] = text_chars  # 回填正文字数
    except Exception:  # 异常时保守返回默认探针（交由常规 XML 引擎处理）
        return probe  # 返回默认报告

    reasons: list[str] = []  # 汇总触发视觉路线 B 升级的硬性条件
    if probe["image_count"] >= 2 and probe["body_text_chars"] < 200:  # 条件 1：纯扫描图粘贴型 Word（几乎无 XML 文本）
        reasons.append(f"scanned_word(imgs={probe['image_count']},chars={probe['body_text_chars']})")  # 记录扫描型触发原因
    if probe["omath_count"] >= 5:  # 条件 2：重度 OMML 公式型试卷/论文 Word（原生 XML 会丢失公式语义）
        reasons.append(f"heavy_omml_math(oMath={probe['omath_count']})")  # 记录重公式触发原因
    if probe["smartart_count"] >= 1:  # 条件 3：含 SmartArt 逻辑架构图 Word（原生 XML 无法还原拓扑关系）
        reasons.append(f"contains_smartart(diagrams={probe['smartart_count']})")  # 记录 SmartArt 触发原因
    if probe["txbx_count"] >= 6:  # 条件 4：重度浮动文本框/宣传册排版 Word（XML 流顺序易错乱）
        reasons.append(f"heavy_floating_textboxes(txbx={probe['txbx_count']})")  # 记录重度浮动排版触发原因

    probe["escalation_reasons"] = reasons  # 写入触发原因清单
    probe["needs_visual_escalation"] = bool(reasons)  # 命中任意硬性条件即自动升级视觉路线 B
    return probe  # 返回完整复杂度诊断报告


class DOCXVisualEscalationParser(BaseDocumentParser):  # Word (.docx) 复杂变异文档自动视觉升级解析器（路线 B）
    """复杂变异 DOCX 智能视觉升级器 v3.1：对常规线性 Word 零耗时直通原生 XML，对扫描/重公式/SmartArt/重浮动 Word 自动转 PDF 走 PaddleOCR-VL！"""  # 类文档字符串

    doc_type = "docx"  # 源格式标识
    parser_name = "docx_visual_vl_v3.1"  # 引擎版本号

    def __init__(
        self,
        model_client: ModelClientProtocol | None = None,
        *,
        paddle_client: Any | None = None,
        model: str | None = None,
        max_pages: int = 100,
        pending_fallback_s: float = 60.0,
        max_wait_s: float = 420.0,
    ) -> None:
        client = model_client or paddle_client
        self.model_client = client
        self.paddle_client = client
        cfg = getattr(client, "config", None)
        default_model = getattr(cfg, "paddle_ocr_vl_model", None) or getattr(client, "paddle_vl_model", None) or "PaddleOCR-VL-1.8"
        self.model = model or str(default_model)
        self.max_pages = max_pages
        self.pending_fallback_s = pending_fallback_s
        self.max_wait_s = max_wait_s

    def parse(  # 先探查 XML 复杂度：常规 Word 直通原生 XML v3.1；变异难检 Word 自动无头渲染 PDF -> PaddleOCR-VL
        self,  # 当前解析器实例
        file_path: Path,  # 待解析 .docx 路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        vlm_describer: Callable[[bytes, str], str] | None = None,  # 可选 VLM 图表理解回调
        llm_client: Any | None = None,  # 可选鲁棒 LLM 后处理器
        max_vlm_calls_per_doc: int = 36,  # 单文档 VLM 调用预算上限
        lease: Any | None = None,  # 可选 P2 超时租约
        **kwargs: Any,  # 兼容透传扩展参数
    ) -> ParsedDocumentResult:  # 返回标准双轨交付对象
        """先经毫秒级 XML 复杂度探针分流：常规文档最优路由原生 XML，变异高难 Word 升级走 LibreOffice + PaddleOCR-VL。"""  # 方法文档字符串
        probe = probe_docx_visual_complexity(file_path)  # 毫秒级探查 Word 视觉复杂度
        if not probe["needs_visual_escalation"]:  # 常规线性结构化 Word：原生 XML 无损且更快，主动分流（不计入降级告警！）
            raise make_fallback_error(
                "常规结构化 Word 文档未命中视觉升级条件，最优路由至无损原生 XML 解析器 v3.1。",  # 路由说明
                engine=self.parser_name,  # 引擎名
                reason="native_xml_preferred",  # 专属最优路由码（Router 记为 :route 而非 :fallback）
            )

        if not is_paddle_client_configured(self.model_client):  # 未配置视觉模型凭据时降级原生 XML
            raise make_fallback_error("未配置 PaddleOCR 云端 Token，变异 DOCX 自动回退原生 XML 解析器。", engine=self.parser_name, reason="unconfigured")  # 抛出降级
        soffice_bin = find_soffice_bin()  # 探测 LibreOffice 可执行路径
        if not soffice_bin:  # 宿主机无 LibreOffice 时降级原生 XML
            raise make_fallback_error("未检测到 LibreOffice (soffice)，变异 DOCX 自动回退原生 XML 解析器。", engine=self.parser_name, reason="soffice_missing")  # 抛出降级

        t0 = time.perf_counter()  # 计时起点
        out_md_path, _, _, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)  # 预解析标准相对路径

        with tempfile.TemporaryDirectory(prefix="gov_docx_vl_") as td:  # 在隔离临时目录执行无头转 PDF
            tmp_dir = Path(td)  # 临时目录 Path
            fc_path = _build_libreoffice_fontconfig(tmp_dir)  # 生成跨平台自包含中文字体配置
            lo_profile = tmp_dir / "lo_profile"  # 独立 LibreOffice 配置目录防并发锁死
            env = _build_libreoffice_env(fc_path)  # 挂载自包含中文字体配置并强制 UTF-8 Locale（防 Linux 中文路径失败）
            cmd = [  # 组装无头渲染命令
                soffice_bin, "--headless", "--norestore",  # 无头无恢复模式
                f"-env:UserInstallation={lo_profile.resolve().as_uri()}",  # 使用 RFC-3986 URI 隔离 Profile 防空格/中文路径报错
                "--convert-to", "pdf",  # 渲染为高保真矢量 PDF
                "--outdir", str(tmp_dir),  # 输出到临时目录
                str(file_path),  # 源 .docx 路径
            ]
            if lease is not None:  # 渲染前核验租约
                lease.check_timeout("docx_soffice_render")  # 租约校验
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False, env=env)  # 执行无头转 PDF
            rendered_pdf = tmp_dir / f"{file_path.stem}.pdf"  # 定位渲染出的同名 PDF
            if proc.returncode != 0 or not rendered_pdf.exists() or rendered_pdf.stat().st_size == 0:  # 渲染失败安全回退原生 XML
                raise make_fallback_error(
                    f"LibreOffice 无头渲染 DOCX 失败（code={proc.returncode}）：{proc.stderr.strip()[:200]}",  # 错误详情
                    engine=self.parser_name,  # 引擎名
                    reason="soffice_pdf_failed",  # 原因码
                )

            # 复用全套战斗级 PaddleOCRVLParser（含真实 bbox、公式 \tag{N}、跨页合表、吞字护栏与 VLM），直接落盘至 docx/ 目录
            pdf_delegate = PaddleOCRVLParser(  # 构建委托视觉解析器
                model_client=self.model_client,  # 透传统一模型客户端
                model=self.model,  # 透传视觉模型名
                max_pages=self.max_pages,  # 透传页数上限
                pending_fallback_s=self.pending_fallback_s,  # 透传排队阈值
                max_wait_s=self.max_wait_s,  # 透传总超时
            )
            pdf_delegate.doc_type = "docx"  # 覆写输出目标格式目录为 docx/
            pdf_delegate.parser_name = self.parser_name  # 统一审计引擎版本号
            res = pdf_delegate.parse(  # 执行路线 B 视觉大模型全套治理
                file_path=rendered_pdf,  # 传入高清渲染 PDF
                raw_root=tmp_dir,  # 临时根目录
                output_root=output_root,  # 目标治理输出根目录
                vlm_describer=vlm_describer,  # 透传 VLM 读图回调
                llm_client=llm_client,  # 透传 LLM 跨页单元格合并客户端
                max_vlm_calls_per_doc=max_vlm_calls_per_doc,  # 透传 VLM 预算上限
                lease=lease,  # 透传超时租约
                **kwargs,  # 透传其他扩展参数
            )

        # 用原始 .docx 的真实文件指纹与元数据回写 Frontmatter，并原子重写 .md 与 content_list.json 保证端到端 100% 溯源一致
        elapsed = time.perf_counter() - t0  # 计算含 LibreOffice 渲染在内的总耗时
        true_sha = compute_file_sha256(file_path)  # 计算原始 .docx 精确 SHA-256
        res.frontmatter["doc_id"] = true_sha[:16]  # 回填源 .docx 文档 ID
        res.frontmatter["file_name"] = file_path.name  # 回填源 .docx 文件名
        res.frontmatter["relative_source"] = rel_src  # 回填源 .docx 相对路径
        res.frontmatter["doc_type"] = "docx"  # 锁定真实格式 docx
        res.frontmatter["file_size_bytes"] = file_path.stat().st_size  # 回填源 .docx 字节大小
        res.frontmatter["file_sha256"] = true_sha  # 回填源 .docx 精确哈希
        res.frontmatter["parser_version"] = self.parser_name  # 锁定视觉升级引擎版本
        res.frontmatter["docx_route"] = "visual_escalation_route_b"  # 显式标明触发了视觉路线 B 升级
        res.frontmatter["complexity_probe"] = probe  # 附带 XML 复杂度探针诊断证据
        res.frontmatter["parse_elapsed_seconds"] = round(elapsed, 3)  # 回填总耗时

        raw_written = out_md_path.read_text(encoding="utf-8")  # 读取已落盘的同构正文
        m_body = re.match(r"^---\n.*?\n---\n+", raw_written, flags=re.S)  # 剥离临时 PDF Frontmatter
        body_only = raw_written[m_body.end():] if m_body else raw_written  # 提取洁净正文
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, res.frontmatter, body_only, res.pages)  # 原子重写双轨产物
        res.doc_id = true_sha[:16]  # 同步交付对象 ID
        res.source_path = rel_src  # 同步相对源路径
        res.doc_type = "docx"  # 同步格式
        res.content_list_path = cl_rel  # 同步清单路径
        res.elapsed_seconds = round(elapsed, 3)  # 同步耗时
        return res  # 返回完整视觉升级治理产物


class DOCXDocumentParser(BaseDocumentParser):  # Word (.docx) 严格保序无损原生 XML 多模态解析器 v3.1
    """Word (.docx) 生产主力原生 XML 解析器 v3.1（唯一 H1 + 零跳级标题树 + 原生多级列表 + 非 TOC SDT + 文本框/脚注/图表 + 预算受控多行 VLM + MD5 资产池）。"""  # 类文档字符串

    doc_type = "docx"  # 源格式标识
    parser_name = "docx_ordered_parser_v3.1"  # 引擎版本号

    def parse(  # Word 文档解析主入口
        self,  # 当前解析器实例
        file_path: Path,  # 待解析 .docx 路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        vlm_describer: Callable[[bytes, str], str] | None = None,  # 可选 VLM 读图回调
        max_vlm_calls_per_doc: int = 36,  # 单文档 VLM 读图预算上限（严格强制执行）
        **kwargs: Any,  # 预留扩展参数
    ) -> ParsedDocumentResult:  # 返回标准交付对象
        """按底层 XML 阅读顺序无损解析 .docx（含列表、SDT、文本框、合并表、脚注、内嵌图表与多模态插图）并原子双轨落盘。"""  # 方法文档字符串
        if DocxDocument is None:
            require_dependency("docx", "python-docx", feature="DOCX 原生 XML 解析")
        t0 = time.perf_counter()
        out_md_path, assets_dir, assets_rel_prefix, rel_src = self.resolve_output_paths(
            file_path, raw_root, output_root, create_assets_dir=False
        )
        asset_pool = self.create_asset_pool(assets_dir, assets_rel_prefix)
        probe = probe_docx_visual_complexity(file_path)
        numbering_map = _build_docx_numbering_map(file_path)
        extra_notes, extra_charts = _extract_docx_extras_from_zip(file_path)
        doc = DocxDocument(str(file_path))

        # 预扫描正文（跳过自动目录）图片引用频次（出现 >=3 次的图片判定为页眉/水印装饰 Logo 并彻底过滤）
        para_img_counter: Counter[str] = Counter()  # 统计正文图片出现频次
        for kind, el in _iter_docx_body_elements(doc.element.body):  # 保序扫描全部非 TOC 正文节点
            if kind != "p":  # 仅扫描段落内嵌图片
                continue  # 跳过表格
            for elem in el.iter(NS_A_BLIP):  # 扫描 <a:blip> 节点
                rid = elem.get(NS_R_EMBED)  # 提取关系 ID
                if rid and rid in doc.part.rels:  # 有效内部图资源
                    h = hashlib.sha256(doc.part.rels[rid].target_part.blob).hexdigest()[:16]  # 图像指纹
                    para_img_counter[h] += 1  # 累加频次
        repeated_logos = {h for h, cnt in para_img_counter.items() if cnt >= 3}  # 出现 >=3 次判定为装饰 Logo

        blocks: list[ParsedBlock] = []  # 全篇结构化内容块
        md_lines: list[str] = []  # Markdown 渲染行
        # 严格递增防跳级标题栈：每项为 (原始Word层级, 落盘Markdown层级, 标题文本)；文档主标题唯一占据 H1（raw=0, emitted=1）
        section_stack: list[tuple[int, int, str]] = [(0, 1, file_path.stem)]  # 唯一文档主标题栈底
        doc_h1 = ParsedBlock(  # 注册唯一文档 H1 主标题块
            block_id="docx_doc_title",  # 固定主标题块 ID
            block_type="heading",  # 标题类型
            page_num=1,  # 逻辑页
            bbox=[0, 0, 0, 0],  # 流式零框
            markdown=f"# {file_path.stem}",  # 唯一 H1 文档主标题
            section_path=file_path.stem,  # 根面包屑
            heading_level=1,  # 1 级标题
        )
        blocks.append(doc_h1)  # 登记主标题块
        md_lines.extend([self.format_anchor("section", {"level": 1, "title": file_path.stem, "section_path": file_path.stem}), doc_h1.markdown, ""])  # 输出唯一 H1 锚点与标题

        stats = {  # 全维度结构化治理统计字典
            "headings": 1,  # 含唯一文档 H1 主标题
            "paragraphs": 0,  # 普通正文段落数
            "list_items": 0,  # 原生有序/无序列表项数
            "tables": 0,  # 展开后的原生 Word 表格数
            "code_blocks": 0,  # 代码块数
            "textboxes": 0,  # 浮动文本框补充气泡数
            "charts": 0,  # 内嵌 DrawingML 图表还原表数
            "footnotes": 0,  # 脚注与尾注条目数
            "images": 0,  # 有效保留业务图片数
            "vlm_calls_used": 0,  # 实际消耗的 VLM 读图调用次数
            "logos_filtered": 0,  # 拦截的高频重复 Logo / 极小图标数
            "decorative_filtered": 0,  # 经 VLM `[DECORATIVE]` 哨兵过滤的纯装饰噪图数
            "asset_dedup_saved": 0,  # MD5 内容寻址去重节省次数
        }
        code_buf: list[str] = []  # 连续代码段落缓冲
        list_buf: list[str] = []  # 连续紧致列表行缓冲（同组列表行间不插空行，组前后留单空行）
        list_counters: dict[tuple[str, int], int] = {}  # 有序列表计数器：(num_id, ilvl) -> 当前序号
        active_list_num_id: str | None = None  # 当前正在延续的列表组 ID
        decorative_md5s: set[str] = set()  # 缓存已判为纯装饰的图像 MD5（避免重复调 VLM 且绝不写孤儿 PNG）
        vlm_calls_used = 0  # 已消耗 VLM 预算计数
        c_blk = c_tbl = c_img = c_list = c_tbx = 0  # 各语义块自增编号

        def _cur_section_path() -> str:  # 生成当前章节面包屑路径
            return " > ".join(item[2] for item in section_stack)  # 拼接栈内所有有效标题文本

        def _flush_code() -> None:  # 冲洗连续代码缓冲为一个完整自适应围栏代码块
            nonlocal c_blk  # 修改外层块计数
            if not code_buf:  # 空缓冲跳过
                return  # 直接返回
            code_txt = "\n".join(code_buf)  # 拼接代码行
            code_buf.clear()  # 清空缓冲
            lang = _guess_code_lang(code_txt)  # 推断语言
            c_blk += 1  # 递增编号
            stats["code_blocks"] += 1  # 累计代码块
            cur_sec = _cur_section_path()  # 面包屑路径
            fence = "````" if "```" in code_txt else "```"  # 源自 ApeRAG：代码块内含三反引号时自动升级四反引号防破坏围栏
            blk = ParsedBlock(  # 构造代码块对象
                block_id=f"docx_code_{c_blk:03d}",  # 唯一 ID
                block_type="code",  # 语义类型
                page_num=1,  # 逻辑页
                bbox=[0, 0, 0, 0],  # 流式零框
                markdown=f"{fence}{lang}\n{code_txt}\n{fence}",  # 自适应围栏代码
                section_path=cur_sec,  # 章节路径
                metadata={"code_lang": lang},  # 语言元数据
            )
            blocks.append(blk)  # 登记块
            md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), blk.markdown, ""])  # 输出锚点与代码

        def _flush_list() -> None:  # 冲洗连续列表缓冲为一个完整紧致 Markdown 列表块
            nonlocal c_list, active_list_num_id  # 修改外层计数与列表组状态
            if not list_buf:  # 空缓冲跳过
                return  # 直接返回
            list_md = "\n".join(list_buf)  # 紧致拼接列表项（无冗余空行）
            item_cnt = len(list_buf)  # 当前列表块条目数
            list_buf.clear()  # 清空缓冲
            active_list_num_id = None  # 重置当前活跃列表组
            c_list += 1  # 递增列表块编号
            cur_sec = _cur_section_path()  # 面包屑路径
            blk = ParsedBlock(  # 构造聚合列表语义块（保持下游切片器列表上下文完整）
                block_id=f"docx_list_{c_list:03d}",  # 唯一 ID
                block_type="text",  # 归属正文文本块
                page_num=1,  # 逻辑页
                bbox=[0, 0, 0, 0],  # 流式零框
                markdown=list_md,  # 紧致多级列表 Markdown
                section_path=cur_sec,  # 章节路径
                metadata={"is_list": True, "item_count": item_cnt},  # 列表结构元数据
            )
            blocks.append(blk)  # 登记列表块
            md_lines.extend([list_md, ""])  # 输出紧致列表并在块尾留单空行

        for kind, child in _iter_docx_body_elements(doc.element.body):  # 严格保序交错遍历段落、表格及非 TOC 内容控件
            if kind == "p":  # 段落分支
                para = DocxParagraph(child, doc)  # 包装为段落对象
                raw_txt = normalize_markdown_math(clean_text(para.text))  # 清洗段落文本与公式

                # 1) 先处理本段落文字（标题 / 代码 / 原生列表 / 普通正文），确保其挂载图片继承正确更新后的章节面包屑！
                if raw_txt:  # 段落包含有效文本
                    if _is_docx_code_para(para):  # 命中代码段落
                        _flush_list()  # 先闭合之前未冲洗的列表
                        code_buf.append(para.text.rstrip())  # 保留行首缩进暂存
                    else:  # 非代码段落：先冲洗未闭合代码缓冲
                        _flush_code()  # 冲洗代码缓冲
                        raw_lvl = _detect_docx_heading_level(para)  # 检测原始 Word 标题层级（1~5）
                        if raw_lvl > 0:  # 标题分支：执行严格无跳级层级归一化（H2..H6）
                            _flush_list()  # 遇到新章节立即闭合前置列表并重置有序计数器
                            list_counters.clear()  # 章节切换清空旧有序列表序号
                            # 若正文首标题与文档文件名主标题 H1 完全同名，跳过防重复 H1/H2
                            if not (raw_lvl == 1 and raw_txt == file_path.stem and stats["headings"] == 1):  # 非重复文档标题
                                while len(section_stack) > 1 and section_stack[-1][0] >= raw_lvl:  # 弹出同级或更深原级标题
                                    section_stack.pop()  # 退栈至真实逻辑父节点
                                parent_emitted = section_stack[-1][1]  # 读取父节点的真实落盘 Markdown 层级
                                target_lvl = min(6, raw_lvl + 1)  # 留出 H1 给文档根，原始 H1->H2, H2->H3...
                                emitted_lvl = min(6, target_lvl, parent_emitted + 1)  # 硬约束：子级最多比父级深 1 级，彻底杜绝跳级！
                                section_stack.append((raw_lvl, emitted_lvl, raw_txt))  # 压入新标题节点
                                cur_sec = _cur_section_path()  # 生成更新后的完整面包屑
                                stats["headings"] += 1  # 标题计数 +1
                                h_blk = ParsedBlock(  # 登记结构化标题块
                                    block_id=f"docx_heading_{stats['headings']:03d}",  # 唯一 ID
                                    block_type="heading",  # 标题类型
                                    page_num=1,  # 逻辑页
                                    bbox=[0, 0, 0, 0],  # 零框
                                    markdown=f"{'#' * emitted_lvl} {raw_txt}",  # 无跳级规范 Markdown 标题
                                    section_path=cur_sec,  # 完整面包屑
                                    heading_level=emitted_lvl,  # 落盘标题级别
                                )
                                blocks.append(h_blk)  # 登记标题块
                                md_lines.append(self.format_anchor("section", {"level": emitted_lvl, "title": raw_txt, "section_path": cur_sec}))  # 输出章节定位锚点
                                md_lines.extend([h_blk.markdown, ""])  # 输出标题行
                        else:  # 非标题正文：判定是否属于原生 Word 列表项（<w:numPr> / 列表样式）
                            list_info = _get_docx_list_info(para, numbering_map)  # 检测原生列表元信息
                            if list_info is not None:  # 命中原生列表段落
                                num_id, ilvl, is_ordered = list_info  # 解包列表 ID、缩进级与有序标志
                                if active_list_num_id is not None and active_list_num_id != num_id:  # 切换到不同列表实例时先闭合前组
                                    _flush_list()  # 冲洗前一组列表
                                active_list_num_id = num_id  # 记录当前活跃列表组 ID
                                item_txt = _LEADING_BULLET_RE.sub("", raw_txt).strip()  # 剥离文本头部冗余手工圆点
                                indent = "  " * ilvl  # 每级缩进 2 个空格（CommonMark 标准多级嵌套）
                                if is_ordered:  # 有序编号列表：递增当前层序号并清零更深子层
                                    for k_pair in [k for k in list_counters if k[0] == num_id and k[1] > ilvl]:  # 重置更深层级子编号
                                        list_counters.pop(k_pair, None)  # 清零子层计数
                                    seq = list_counters.get((num_id, ilvl), 0) + 1  # 递增当前层编号
                                    list_counters[(num_id, ilvl)] = seq  # 写回计数器
                                    list_buf.append(f"{indent}{seq}. {item_txt}")  # 格式化有序列表项
                                else:  # 无序项目符号列表
                                    list_buf.append(f"{indent}- {item_txt}")  # 格式化无序列表项
                                stats["list_items"] += 1  # 列表项总数 +1
                            else:  # 普通正文段落
                                _flush_list()  # 闭合前置列表
                                c_blk += 1  # 递增块号
                                stats["paragraphs"] += 1  # 段落计数 +1
                                cur_sec = _cur_section_path()  # 面包屑
                                blk = ParsedBlock(block_id=f"docx_text_{c_blk:03d}", block_type="text", page_num=1, bbox=[0, 0, 0, 0], markdown=raw_txt, section_path=cur_sec)  # 构造正文块
                                blocks.append(blk)  # 登记正文块
                                md_lines.extend([raw_txt, ""])  # 输出正文

                # 2) 提取该段落内嵌的浮动文本框气泡（<w:txbxContent>，已自动跳过 mc:Fallback 防重复）
                tbx_list = _extract_paragraph_textboxes(para._p)  # 抽取去重后的文本框内容
                if tbx_list:  # 存在浮动文本框内容时渲染为引用气泡
                    _flush_code()  # 先闭合代码缓冲
                    _flush_list()  # 先闭合列表缓冲
                    cur_sec = _cur_section_path()  # 当前章节路径
                    for tbx_txt in tbx_list:  # 逐个落盘文本框气泡
                        c_tbx += 1  # 递增文本框编号
                        stats["textboxes"] += 1  # 文本框计数 +1
                        tbx_md = format_vlm_blockquote("文本框补充", tbx_txt)  # 复用安全多行引用块渲染器
                        blk = ParsedBlock(  # 构造文本框块
                            block_id=f"docx_textbox_{c_tbx:03d}",  # 唯一 ID
                            block_type="text",  # 文本类型
                            page_num=1,  # 逻辑页
                            bbox=[0, 0, 0, 0],  # 流式零框
                            markdown=tbx_md,  # 引用块正文
                            section_path=cur_sec,  # 章节路径
                            metadata={"is_textbox": True},  # 标记来源为浮动文本框
                        )
                        blocks.append(blk)  # 登记块
                        md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), tbx_md, ""])  # 输出锚点与引用气泡

                # 3) 扫描段落内嵌图片（严格遵守 max_vlm_calls_per_doc 预算 + [DECORATIVE] 零孤儿过滤 + 多行 VLM 引用渲染）
                blips = list(para._p.iter(NS_A_BLIP))  # 收集当前段落内全部 <a:blip> 图片引用
                if blips:  # 存在内嵌图片时确保前置代码/列表已闭合
                    _flush_code()  # 闭合代码块
                    _flush_list()  # 闭合列表块
                for elem in blips:  # 逐图校验、理解与入池
                    rid = elem.get(NS_R_EMBED)  # 关系 ID
                    if not rid or rid not in doc.part.rels:  # 忽略外部链接图
                        continue  # 跳过
                    blob = doc.part.rels[rid].target_part.blob  # 读取原始二进制字节
                    h = hashlib.sha256(blob).hexdigest()[:16]  # 计算频次去重指纹
                    if h in repeated_logos:  # 拦截高频重复 Logo
                        stats["logos_filtered"] += 1  # 计数 +1
                        continue  # 跳过 Logo
                    try:  # 解码校验分辨率并先做装饰判别，再按需写入资产池（杜绝装饰孤儿 PNG！）
                        with Image.open(io.BytesIO(blob)) as im:  # 解码校验像素尺寸
                            w, h_px = im.width, im.height  # 读取宽高
                        if w < 60 or h_px < 40:  # 过滤极小图标/装饰条
                            stats["logos_filtered"] += 1  # 计入过滤
                            continue  # 跳过小图标

                        png_bytes = normalize_image_to_png(blob)  # 统一转为白底 RGB PNG 便于精确 MD5 索引与 VLM 读图
                        img_md5 = hashlib.md5(png_bytes).hexdigest()  # 计算规范化 PNG 精确 MD5
                        if img_md5 in decorative_md5s:  # 命中已过滤装饰图缓存，零成本跳过
                            stats["decorative_filtered"] += 1  # 计入装饰过滤
                            continue  # 跳过

                        cur_sec = _cur_section_path()  # 读取已更新的准确章节面包屑
                        already_in_pool = img_md5 in asset_pool._parts  # 检查是否已入池
                        vlm_desc = ""  # 初始化本次摘要
                        if not already_in_pool and vlm_describer is not None and vlm_calls_used < max_vlm_calls_per_doc:  # 仅新图且预算未耗尽时调用 VLM
                            vlm_desc = (vlm_describer(png_bytes, cur_sec) or "").strip()  # 执行 VLM 视觉语义理解
                            vlm_calls_used += 1  # 扣减预算计数
                            if _VLM_SKIP_SENTINEL_RE.search(vlm_desc):  # 命中 [DECORATIVE]/[NO_DIAGRAM] 哨兵：彻底跳过且不落盘孤儿图！
                                decorative_md5s.add(img_md5)  # 缓存装饰指纹
                                stats["decorative_filtered"] += 1  # 记录过滤数
                                continue  # 跳过该纯装饰图

                        c_img += 1  # 仅对真正保留的业务图递增编号（序号连续无断层）
                        stats["images"] += 1  # 累计保留业务图片数
                        part, is_new = asset_pool.register_image(png_bytes, name_hint=f"docx_img_{c_img:03d}", convert_to_png=False)  # MD5 去重原子落盘
                        if is_new and vlm_desc:  # 新图写入 VLM 摘要缓存
                            part.vlm_description = vlm_desc  # 存入资产对象供后续同图复用
                        final_vlm = part.vlm_description  # 读取最终摘要（新算或缓存命中）
                        quote_md = format_vlm_blockquote("视觉理解摘要", final_vlm)  # 渲染多行安全引用块（防内部 # 污染大纲）
                        md_img = f"![{Path(part.rel_path).name}]({part.rel_path})" + (f"\n\n{quote_md}" if quote_md else "")  # 组合图文块
                        blk = ParsedBlock(  # 构造图片块
                            block_id=f"docx_img_{c_img:03d}",  # 唯一 ID
                            block_type="image",  # 语义类型
                            page_num=1,  # 逻辑页
                            bbox=[0, 0, 0, 0],  # 流式零框
                            markdown=md_img,  # 图片与多行摘要正文
                            section_path=cur_sec,  # 准确章节面包屑
                            crop_image_path=part.rel_path,  # 相对路径
                            asset_uri=part.to_uri(),  # MD5 逻辑 URI
                            metadata={"width": w, "height": h_px, "vlm_description": final_vlm, "asset_dedup_hit": not is_new},  # 元数据（仅留 content_list，锚点自动精简）
                        )
                        blocks.append(blk)  # 登记块
                        md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), blk.markdown, ""])  # 输出精简锚点与图文块
                    except Exception:  # 跳过非光栅/损坏图
                        continue  # 容错继续

            elif kind == "tbl":  # 原生表格分支
                _flush_code()  # 先冲洗未闭合代码缓冲
                _flush_list()  # 先冲洗未闭合列表缓冲
                tbl = DocxTable(child, doc)  # 包装为表格对象
                matrix = _extract_docx_table_matrix(tbl)  # 完整展开水平/垂直合并单元格
                md_tbl, tbl_json = matrix_to_markdown_and_json(matrix)  # 双轨生成 GFM + table_json
                if md_tbl:  # 非空表落盘
                    c_tbl += 1  # 递增表号
                    stats["tables"] += 1  # 表格计数 +1
                    cur_sec = _cur_section_path()  # 面包屑
                    blk = ParsedBlock(  # 构造表格块
                        block_id=f"docx_table_{c_tbl:03d}",  # 唯一 ID
                        block_type="table",  # 语义类型
                        page_num=1,  # 逻辑页
                        bbox=[0, 0, 0, 0],  # 零框
                        markdown=md_tbl,  # GFM 表格
                        section_path=cur_sec,  # 章节路径
                        metadata={"row_count": tbl_json["row_count"], "col_count": tbl_json["col_count"], "table_json": tbl_json},  # 结构化表 JSON
                    )
                    blocks.append(blk)  # 登记块
                    md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_tbl, ""])  # 输出精简锚点与表

        _flush_code()  # 冲洗末尾代码缓冲
        _flush_list()  # 冲洗末尾列表缓冲

        # 4) 追加 Word 内嵌 DrawingML 图表数据表（word/charts/chart*.xml，仅当存在时追加）
        if extra_charts:  # 存在内嵌原生图表数据
            chart_sec = f"{file_path.stem} > 内嵌图表数据"  # 章节面包屑
            stats["headings"] += 1  # 标题计数 +1
            ch_h = ParsedBlock(block_id=f"docx_heading_{stats['headings']:03d}", block_type="heading", page_num=1, bbox=[0, 0, 0, 0], markdown="## 内嵌图表数据", section_path=chart_sec, heading_level=2)  # 构造 H2 节头
            blocks.append(ch_h)  # 登记块
            md_lines.extend([self.format_anchor("section", {"level": 2, "title": "内嵌图表数据", "section_path": chart_sec}), ch_h.markdown, ""])  # 输出章节锚点与标题
            for idx, (ctitle, cmatrix) in enumerate(extra_charts, start=1):  # 逐表渲染为 GFM 数据表
                md_ctbl, ctbl_json = matrix_to_markdown_and_json(cmatrix)  # 转 GFM + JSON
                if not md_ctbl:  # 跳过空表
                    continue  # 下一项
                stats["charts"] += 1  # 图表计数 +1
                sub_sec = f"{chart_sec} > {ctitle}"  # 图表子面包屑
                stats["headings"] += 1  # 子标题计数 +1
                sub_h = ParsedBlock(block_id=f"docx_heading_{stats['headings']:03d}", block_type="heading", page_num=1, bbox=[0, 0, 0, 0], markdown=f"### {ctitle}", section_path=sub_sec, heading_level=3)  # 图表 H3 标题
                blocks.append(sub_h)  # 登记标题
                md_lines.extend([self.format_anchor("section", {"level": 3, "title": ctitle, "section_path": sub_sec}), sub_h.markdown, ""])  # 输出图表标题
                c_blk_obj = ParsedBlock(  # 构造图表数据表块
                    block_id=f"docx_chart_{idx:03d}",  # 唯一 ID
                    block_type="table",  # 表格语义类型
                    page_num=1,  # 逻辑页
                    bbox=[0, 0, 0, 0],  # 零框
                    markdown=md_ctbl,  # GFM 数据表
                    section_path=sub_sec,  # 章节路径
                    metadata={"is_embedded_chart": True, "row_count": ctbl_json["row_count"], "col_count": ctbl_json["col_count"], "table_json": ctbl_json},  # 元数据
                )
                blocks.append(c_blk_obj)  # 登记块
                md_lines.extend([self.format_anchor("block", c_blk_obj.to_anchor_dict()), md_ctbl, ""])  # 输出数据表

        # 5) 追加 Word 脚注与尾注（word/footnotes.xml + endnotes.xml，仅当存在时追加）
        if extra_notes:  # 存在正文脚注/尾注
            note_sec = f"{file_path.stem} > 脚注与尾注"  # 章节面包屑
            stats["headings"] += 1  # 标题计数 +1
            nt_h = ParsedBlock(block_id=f"docx_heading_{stats['headings']:03d}", block_type="heading", page_num=1, bbox=[0, 0, 0, 0], markdown="## 脚注与尾注", section_path=note_sec, heading_level=2)  # 构造 H2 节头
            blocks.append(nt_h)  # 登记块
            md_lines.extend([self.format_anchor("section", {"level": 2, "title": "脚注与尾注", "section_path": note_sec}), nt_h.markdown, ""])  # 输出标题
            note_lines = [f"- **{lbl}**：{txt}" for lbl, txt in extra_notes]  # 格式化为紧致列表
            stats["footnotes"] = len(extra_notes)  # 记录脚注数
            nt_md = "\n".join(note_lines)  # 拼接脚注正文
            nt_blk = ParsedBlock(block_id="docx_footnotes_001", block_type="text", page_num=1, bbox=[0, 0, 0, 0], markdown=nt_md, section_path=note_sec, metadata={"footnote_count": len(extra_notes)})  # 构造脚注块
            blocks.append(nt_blk)  # 登记块
            md_lines.extend([nt_md, ""])  # 输出脚注列表

        stats["vlm_calls_used"] = vlm_calls_used  # 回填实际 VLM 消耗次数
        stats["asset_dedup_saved"] = asset_pool.dedup_hits  # 记录 MD5 去重节省次数
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()  # 规整空行
        elapsed = time.perf_counter() - t0  # 耗时统计
        pages = [ParsedPage(page_num=1, blocks=blocks)]  # 封装逻辑页
        fm = self.build_frontmatter(  # 构建标准 Frontmatter
            source_path=file_path,  # 源文件
            rel_src=rel_src,  # 相对路径
            body_text=body,  # 正文
            stats=stats,  # 全维度统计
            elapsed_seconds=elapsed,  # 耗时
            assets_rel_prefix=assets_rel_prefix if asset_pool.parts else None,  # 资产目录
            extra={"docx_route": "native_xml_lossless_v3.1", "complexity_probe": probe, "asset_dedup_saved": asset_pool.dedup_hits},  # 路由标识与复杂度探针
        )
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回治理交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 相对路径
            content_list_path=cl_rel,  # content_list.json 相对路径
            assets_dir=f"{self.doc_type}/{assets_rel_prefix}" if asset_pool.parts else "",  # 资产目录
            total_units=1,  # 单逻辑单元
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 状态成功
            frontmatter=fm,  # 文档头
            asset_dedup_saved=asset_pool.dedup_hits,  # 去重节省
            pages=pages,  # 逻辑页
            stats=stats,  # 统计
        )


# ==============================================================================
# 2. PowerPoint (.pptx) 视觉大模型主力解析器（路线 B）+ 离线兜底解析器 v3.1
# ==============================================================================

# 识别幻灯片正文内嵌入的原始 Prompt 模板标题行（如 "# 角色设定" / "## 任务" / "## English text"）
_PPT_PROMPT_DIRECTIVE_RE = re.compile(r"^#{1,3}\s+\S")  # 用于自动围栏隔离，防止污染文档主大纲树
# 识别常见纯页码或编号噪声块
_PPT_NOISE_LABELS = {"number", "page_number", "aside_text", "header_image", "footer_image"}  # 无条件剥离的版面噪声标签
_PPT_HEADING_LABELS = {"doc_title", "paragraph_title", "title", "section_title", "content_title"}  # 视觉标题标签
_PPT_VISUAL_LABELS = {"image", "chart", "figure", "seal"}  # 视觉图像与图表标签


def find_soffice_bin() -> str | None:  # 跨平台探测 LibreOffice 无头转换可执行文件（支持 PATH 与 macOS 标准 App 路径）
    """定位宿主机上的 LibreOffice soffice 可执行文件（兼容 Linux PATH 与 macOS /Applications 安装路径）。"""  # 函数文档字符串
    found = shutil.which("soffice") or shutil.which("libreoffice")  # 优先从系统 PATH 检索
    if found:  # PATH 命中直接返回
        return found  # 返回命令路径
    mac_app = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")  # macOS Homebrew Cask 标准安装位置
    if mac_app.exists():  # 命中 macOS 应用包内可执行文件
        return str(mac_app)  # 返回绝对路径
    return None  # 宿主机未安装 LibreOffice


def _build_libreoffice_env(fc_path: Path) -> dict[str, str]:  # 构造跨平台安全的 LibreOffice 子进程环境变量
    """注入自包含 FONTCONFIG_FILE 并强制 UTF-8 Locale，防止精简 Linux/Docker 下 LANG=C 导致中文文件名加载失败。"""  # 函数文档字符串
    env = dict(os.environ)  # 拷贝基础环境变量避免污染当前进程
    env["FONTCONFIG_FILE"] = str(fc_path)  # 强制 LibreOffice 加载自包含中文字体映射
    cur_lang = (env.get("LANG") or "").upper()  # 检查当前宿主机默认 Locale
    if "UTF-8" not in cur_lang and "UTF8" not in cur_lang:  # 非 UTF-8 环境（如容器默认 C/POSIX）显式补齐 C.UTF-8
        env["LANG"] = "C.UTF-8"  # 设置 UTF-8 语言环境保障中文路径正常编码
    cur_lc_all = (env.get("LC_ALL") or "").upper()  # 检查 LC_ALL 覆盖值
    if cur_lc_all and ("UTF-8" not in cur_lc_all and "UTF8" not in cur_lc_all):  # 防止非 UTF-8 的 LC_ALL 压制 LANG
        env["LC_ALL"] = "C.UTF-8"  # 修正为 C.UTF-8
    return env  # 返回加固后的子进程环境变量


def _build_libreoffice_fontconfig(tmp_dir: Path) -> Path:  # 生成自包含跨平台 Fontconfig 配置，彻底根治 macOS/Linux 无头渲染中文字体丢失
    """生成临时自包含 fonts.conf，仅挂载宿主机实际存在的系统/用户字体目录，并按 UID 隔离缓存与映射常见 Windows 中文字体。"""  # 函数文档字符串
    uid_tag = str(os.getuid()) if hasattr(os, "getuid") else "user"  # Linux 多用户下按 UID 隔离 /tmp 缓存防粘滞位权限冲突
    fc_cache = Path(tempfile.gettempdir()) / f"gov_libreoffice_fc_cache_{uid_tag}"  # 按当前用户隔离字体缓存加速渲染
    fc_cache.mkdir(parents=True, exist_ok=True)  # 确保字体缓存目录存在
    # 兼容 macOS（Hiragino Sans GB / Arial Unicode MS / STHeiti）与 Linux（Noto Sans CJK SC / WenQuanYi）
    prefer_cjk = (  # 定义跨平台高清无衬线中文字体优先回退链
        "<family>Noto Sans CJK SC</family>"  # Linux 思源黑体（云端无头渲染首选）
        "<family>WenQuanYi Zen Hei</family>"  # Linux 文泉驿正黑
        "<family>WenQuanYi Micro Hei</family>"  # Linux 文泉驿微米黑
        "<family>Hiragino Sans GB</family>"  # macOS 原生高清无衬线黑体（经实测 LibreOffice 完美嵌入）
        "<family>Arial Unicode MS</family>"  # macOS 全字符集兼容回退
        "<family>STHeiti</family>"  # macOS 华文黑体
    )
    alias_families = ("微软雅黑", "Microsoft YaHei", "Microsoft YaHei UI", "方正兰亭大黑简体", "FZLanTingHeiS-EB-GB", "FZLanTingHeiS-R-GB", "等线", "等线 Light", "DengXian", "SimHei", "黑体", "SimSun", "宋体", "sans-serif")  # 常见 Windows PPT 中文字体清单
    aliases_xml = "\n".join(f"  <alias><family>{fam}</family><prefer>{prefer_cjk}</prefer></alias>" for fam in alias_families)  # 批量生成字体别名映射规则
    candidate_dirs = [  # 覆盖 Linux（系统 + 用户）与 macOS 全部标准字体目录，仅写入真实存在的路径消除 fontconfig 告警
        Path("/usr/share/fonts"),  # Linux 系统级标准字体目录
        Path("/usr/local/share/fonts"),  # Linux 本地安装字体目录
        Path.home() / ".local/share/fonts",  # Linux XDG 用户级字体目录
        Path.home() / ".fonts",  # Linux 传统用户级字体目录
        Path("/System/Library/Fonts"),  # macOS 系统核心字体目录
        Path("/System/Library/Fonts/Supplemental"),  # macOS 系统补充字体目录
        Path("/Library/Fonts"),  # macOS 全局字体目录
        Path.home() / "Library/Fonts",  # macOS 用户字体目录
        Path("/Applications/LibreOffice.app/Contents/Resources/fonts/truetype"),  # macOS LibreOffice 内置字体
    ]
    existing_dirs_xml = "\n".join(f"  <dir>{d}</dir>" for d in candidate_dirs if d.exists())  # 仅挂载存在的字体目录
    fc_xml = (  # 拼装完整 Fontconfig XML 配置
        '<?xml version="1.0"?>\n'
        "<fontconfig>\n"
        f"{existing_dirs_xml}\n"
        f"  <cachedir>{fc_cache}</cachedir>\n"
        f"{aliases_xml}\n"
        "</fontconfig>\n"
    )
    fc_path = tmp_dir / "fonts.conf"  # 写入隔离临时目录，不污染宿主机全局配置
    fc_path.write_text(fc_xml, encoding="utf-8")  # 落盘 XML 配置
    return fc_path  # 返回配置文件路径


def _expand_narrow_nowrap_shapes(prs: Presentation) -> int:  # 在临时副本中放宽 wrap="none" 过窄文本框，根治 LibreOffice 组合内竖向叠字缺陷
    """在临时 PPTX 副本中按文本估算宽度等比放宽 wrap='none' 的过窄单行文本框（同步扩展外层 GROUP 防止子坐标偏移）。"""  # 函数文档字符串
    slide_w = int(prs.slide_width or 12192000)  # 幻灯片总宽（EMU）
    fixed = 0  # 记录修正的文本框总数

    def _est_needed_emu(sp: Any) -> int:  # 基于最大字号与中英文字符数估算单行不换行所需宽度（EMU）
        txt = (sp.text_frame.text or "").strip()  # 读取纯文本
        if not txt or "\n" in txt:  # 仅处理真正的单行文本
            return 0  # 返回 0 表示无需调整
        pt = 18.0  # 默认估算字号 18pt
        for para in sp.text_frame.paragraphs:  # 扫描段落与样式片段取最大字号
            if para.font and para.font.size:  # 段落级字号
                pt = max(pt, float(para.font.size.pt))  # 更新最大字号
            for run in para.runs:  # 片段级字号
                if run.font and run.font.size:  # 片段显式字号
                    pt = max(pt, float(run.font.size.pt))  # 更新最大字号
        cjk = sum(1 for c in txt if ord(c) > 127)  # 统计全角/中文字符数
        asc = len(txt) - cjk  # 统计半角 ASCII 字符数
        return int(((cjk * 1.15 + asc * 0.68) * pt + 28.0) * 12700)  # 换算为 EMU（1pt = 12700 EMU）并预留 28pt 余量

    def _walk(shapes: Any, parent_xfrm: Any = None) -> None:  # 递归巡检普通形状与组合图形
        nonlocal fixed  # 允许累加修复计数
        for sp in shapes:  # 遍历当前层级形状
            if sp.shape_type == MSO_SHAPE_TYPE.GROUP:  # 进入组合图形并传递外层 <a:xfrm> 句柄
                grp_xfrm = sp._element.find(f"{pptx_qn('p:grpSpPr')}/{pptx_qn('a:xfrm')}")  # 读取组合变换节点
                _walk(sp.shapes, parent_xfrm=grp_xfrm)  # 递归处理子形状
            elif getattr(sp, "has_text_frame", False):  # 文本框或带文字的 AutoShape
                bp = sp.text_frame._txBody.bodyPr  # 读取文本体属性节点
                if bp is not None and bp.get("wrap") == "none":  # 命中 PowerPoint 不换行单行框
                    need = _est_needed_emu(sp)  # 计算单行展示所需 EMU 宽度
                    sp_xfrm = sp._element.find(f"{pptx_qn('p:spPr')}/{pptx_qn('a:xfrm')}")  # 读取形状自身变换节点
                    if sp_xfrm is not None and need > 0:  # 存在合法尺寸节点
                        ext = sp_xfrm.find(pptx_qn("a:ext"))  # 形状宽高节点
                        off = sp_xfrm.find(pptx_qn("a:off"))  # 形状起点坐标节点
                        if ext is not None and off is not None:  # 校验属性完备
                            cur_cx = int(ext.get("cx", "0"))  # 当前宽度
                            cur_x = int(off.get("x", "0"))  # 当前左坐标
                            if need > cur_cx:  # 当前框宽不足以容纳单行文字时向右放宽
                                new_cx = min(need, max(cur_cx, slide_w - cur_x - 100000))  # 不超出幻灯片右边界
                                delta = new_cx - cur_cx  # 计算增量宽度
                                if delta > 0:  # 确需扩宽
                                    ext.set("cx", str(new_cx))  # 放宽子文本框宽度
                                    if parent_xfrm is not None:  # 若在组合内，按原缩放比同步放宽外层 ext.cx 与 chExt.cx，保持所有子元素绝对位置零偏移！
                                        p_ext = parent_xfrm.find(pptx_qn("a:ext"))  # 组合外框尺寸
                                        p_ch_ext = parent_xfrm.find(pptx_qn("a:chExt"))  # 组合内部坐标系尺寸
                                        if p_ext is not None and p_ch_ext is not None:  # 节点完整
                                            pe_cx = int(p_ext.get("cx", "0"))  # 外框原宽
                                            pce_cx = int(p_ch_ext.get("cx", "0"))  # 内坐标原宽
                                            if pce_cx > 0 and pe_cx > 0:  # 防除零
                                                scale = pe_cx / pce_cx  # 保持原有缩放比例
                                                p_ch_ext.set("cx", str(pce_cx + delta))  # 同步放宽内部坐标宽
                                                p_ext.set("cx", str(int(round(pe_cx + delta * scale))))  # 同步放宽外部物理宽
                                    fixed += 1  # 累加修复数

    for slide in prs.slides:  # 逐页巡检修复
        _walk(slide.shapes)  # 递归处理当前幻灯片全部形状
    return fixed  # 返回总修复数


def _extract_pptx_sidecar_metadata(file_path: Path) -> list[dict[str, Any]]:  # 轻量读取 PPTX XML 侧车元数据（隐藏页、演讲者备注、备选标题与图形复杂度）
    """用 python-pptx 快速提取每页隐藏状态、演讲者备注、谢幕页判定、备选大字号标题及 AutoShape/Line 复杂度。"""  # 函数文档字符串
    prs = Presentation(str(file_path))  # 加载 PPTX 演示文稿
    slide_h = float(prs.slide_height or 6858000)  # 幻灯片物理高度（EMU）
    metas: list[dict[str, Any]] = []  # 存放逐页侧车元数据

    for idx, slide in enumerate(prs.slides, start=1):  # 按 1-based 顺序遍历全部原始幻灯片
        is_hidden = str(slide._element.get("show", "1")) == "0"  # 检查是否隐藏草稿页（LibreOffice 导出 PDF 会自动跳过隐藏页！）
        native_title = clean_text(slide.shapes.title.text) if (slide.shapes.title and slide.shapes.title.text) else ""  # 原生 Title 占位符标题
        auto_cnt = line_cnt = group_cnt = pic_cnt = tbl_cnt = 0  # 统计图形复杂度与对象数
        xml_texts: list[str] = []  # 收集本页 XML 自有文本（不含母版 Logo 文字！）
        top_title_candidates: list[tuple[float, float, str]] = []  # (最大字号, -top, 文本) 用于无原生占位符时推断备选主标题

        for sp in _iter_ppt_shapes(slide.shapes):  # 递归扫描全部顶层与组合内形状
            st = sp.shape_type  # 形状类型
            if st == MSO_SHAPE_TYPE.AUTO_SHAPE:  # 自选图形卡片/框
                auto_cnt += 1  # 计数 +1
            elif st == MSO_SHAPE_TYPE.LINE:  # 连接线/箭头
                line_cnt += 1  # 计数 +1
            elif st == MSO_SHAPE_TYPE.GROUP:  # 组合框
                group_cnt += 1  # 计数 +1
            elif st == MSO_SHAPE_TYPE.PICTURE:  # 嵌入式图片
                pic_cnt += 1  # 计数 +1
            if getattr(sp, "has_table", False):  # 原生表格
                tbl_cnt += 1  # 计数 +1
            if getattr(sp, "has_text_frame", False):  # 提取文本框文字与顶部大字号候选标题
                txt = clean_text(" ".join(p.text.strip() for p in sp.text_frame.paragraphs if p.text.strip()))  # 拼合非空文本
                if txt:  # 非空入池
                    xml_texts.append(txt)  # 登记本页自有文本
                    top_r = float(getattr(sp, "top", 0) or 0) / max(slide_h, 1.0)  # 计算距顶归一化位置
                    if top_r <= 0.35 and 2 <= len(txt) <= 75 and not _PPT_PROMPT_DIRECTIVE_RE.match(txt):  # 位于顶部 35% 的短标题候选
                        max_pt = 0.0  # 提取该框最大字号
                        for para in sp.text_frame.paragraphs:  # 扫描段落字号
                            if para.font and para.font.size:  # 段落字号
                                max_pt = max(max_pt, float(para.font.size.pt))  # 更新字号
                            for run in para.runs:  # 片段字号
                                if run.font and run.font.size:  # 片段字号
                                    max_pt = max(max_pt, float(run.font.size.pt))  # 更新字号
                        top_title_candidates.append((max_pt, -top_r, txt))  # 记录候选标题

        fallback_title = native_title  # 优先采用原生 Title 占位符
        if not fallback_title and top_title_candidates:  # 无原生占位符时取顶部最大字号候选
            top_title_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)  # 按字号降序、更靠上优先排序
            fallback_title = top_title_candidates[0][2]  # 选取最优备选标题

        # 演讲者备注提取（PDF 渲染天然丢备注，必须靠 XML 侧车 100% 无损保真！）
        speaker_notes = ""  # 初始化备注为空
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:  # 存在备注页
            speaker_notes = clean_text(slide.notes_slide.notes_text_frame.text)  # 清洗备注文本

        joined_xml = " ".join(xml_texts).strip()  # 聚合本页全部 XML 文本
        is_end_slide = bool(END_SLIDE_RE.fullmatch(joined_xml) and tbl_cnt == 0 and pic_cnt == 0)  # 识别纯谢幕/致谢页（如 THANKS）
        # 判断是否为高度图形化的手绘架构图 / 能力矩阵 / 流程图页（供 VLM 补充视觉拓扑解读）
        is_diagram_slide = (auto_cnt >= 10 and line_cnt >= 2) or (auto_cnt >= 20) or (line_cnt >= 5)  # 图形复杂度判定
        metas.append(  # 登记本页完整侧车元数据
            {
                "slide_num": idx,  # 原始 1-based 页码
                "is_hidden": is_hidden,  # 是否隐藏草稿页
                "is_end_slide": is_end_slide,  # 是否纯谢幕页
                "fallback_title": fallback_title,  # XML 备选标题
                "speaker_notes": speaker_notes,  # 演讲者备注全文
                "xml_compact_text": re.sub(r"\s+", "", joined_xml).lower(),  # 用于判别母版品牌 Logo 文本（如不在自有 XML 里的“百度智能云”）
                "auto_shapes": auto_cnt,  # AutoShape 图形数
                "lines": line_cnt,  # 连线/箭头数
                "groups": group_cnt,  # 组合框数
                "pictures": pic_cnt,  # 嵌入式图片数
                "is_diagram_slide": is_diagram_slide,  # 是否手绘复杂图示页
                "diagram_score": line_cnt * 4 + auto_cnt,  # 视觉拓扑复杂度得分（用于 VLM 预算优先级排序）
            }
        )
    return metas  # 返回全幻灯片侧车元数据列表


def _render_pptx_to_pdf_via_libreoffice(file_path: Path, tmp_dir: Path, timeout_s: int = 120) -> tuple[Path, int]:  # 预处理并无头渲染 PPTX 为高保真 PDF
    """先在临时副本中修复 wrap='none' 叠字，再通过带自包含 Fontconfig 的 LibreOffice 无头渲染为高清 PDF。"""  # 函数文档字符串
    soffice_bin = find_soffice_bin()  # 探测 LibreOffice 可执行路径
    if not soffice_bin:  # 未安装 LibreOffice 时抛出标准降级异常
        raise make_fallback_error(
            "未检测到 LibreOffice (soffice)，PPTX 自动降级至纯 Python 结构化解析器（Linux 可执行 apt-get install -y libreoffice fonts-noto-cjk，macOS 可执行 brew install --cask libreoffice 启用路线 B）。",  # 指引说明
            engine="pptx_visual_vl_v3.1",  # 引擎标识
            reason="soffice_missing",  # 原因码
        )

    # 1. 在临时副本中修复 wrap="none" 过窄文本框，绝不修改用户原始 PPTX！
    prs = Presentation(str(file_path))  # 读取原始 PPTX
    nowrap_fixed = _expand_narrow_nowrap_shapes(prs)  # 等比扩宽过窄单行框
    patched_pptx = tmp_dir / file_path.name  # 临时修复后 PPTX 路径
    prs.save(str(patched_pptx))  # 落盘至隔离临时目录

    # 2. 构造自包含 Fontconfig 配置与独立 LibreOffice Profile 目录，避免字体丢失与并发锁冲突
    fc_path = _build_libreoffice_fontconfig(tmp_dir)  # 生成临时 fonts.conf
    lo_profile = tmp_dir / "lo_profile"  # 隔离用户配置目录
    env = _build_libreoffice_env(fc_path)  # 挂载自包含字体映射并保障 UTF-8 Locale

    cmd = [  # 组装标准无头转 PDF 命令
        soffice_bin, "--headless", "--norestore",  # 无头无恢复模式
        f"-env:UserInstallation={lo_profile.resolve().as_uri()}",  # 使用 RFC-3986 URI 隔离 Profile 防进程锁死与特殊字符报错
        "--convert-to", "pdf",  # 渲染为高保真矢量 PDF
        "--outdir", str(tmp_dir),  # 输出至临时目录
        str(patched_pptx),  # 输入修复后的临时 PPTX
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False, env=env)  # 执行渲染
    out_pdf = tmp_dir / f"{file_path.stem}.pdf"  # 定位产出的 PDF 文件
    if proc.returncode != 0 or not out_pdf.exists() or out_pdf.stat().st_size == 0:  # 渲染失败时安全降级
        raise make_fallback_error(
            f"LibreOffice 无头渲染 PPTX 失败（code={proc.returncode}）：{proc.stderr.strip()[:200]}",  # 错误详情
            engine="pptx_visual_vl_v3.1",  # 引擎标识
            reason="soffice_pdf_failed",  # 原因码
        )
    return out_pdf, nowrap_fixed  # 返回渲染后的临时 PDF 路径及修复的单行框数量


def _aggregate_prompt_fences(raw_items: list[dict[str, Any]], page_w: float) -> list[dict[str, Any]]:  # 将幻灯片内连续的 Prompt 模板块（# 角色设定 / ## 任务）聚合为标准 ```markdown 代码围栏
    """将幻灯片内含 `# ` / `## ` 指令的连续 Prompt 示例块聚合为单个 ```markdown 围栏块，彻底根治标题树污染！"""  # 函数文档字符串
    out: list[dict[str, Any]] = []  # 存放聚合后的最终块流
    i, n = 0, len(raw_items)  # 扫描游标
    while i < n:  # 顺序扫描当前页全部逻辑项
        it = raw_items[i]  # 当前块
        kind = it["kind"]  # 块语义类型
        md_txt = str(it.get("markdown") or it.get("title") or "").strip()  # 提取文本内容
        # 触发条件：仅对普通正文/公式块中以 `# ` / `## ` / `### ` 开头的原始 Prompt 指令触发围栏聚合（绝不误伤已规范化的 subheading！）
        is_prompt_start = kind in ("text", "formula") and any(_PPT_PROMPT_DIRECTIVE_RE.match(ln.strip()) for ln in md_txt.splitlines())  # 检测 Prompt 标题指令
        if not is_prompt_start:  # 非 Prompt 模板块直接原样保留
            out.append(it)  # 入队
            i += 1  # 推进游标
            continue  # 下一项

        # 开启同栏连续 Prompt 示例聚合缓冲区（以起始块左边界与右边界判定同卡片归属）
        fence_lines: list[str] = [md_txt]  # 收集聚合后的 Prompt 原文行
        bb = list(it["bbox"])  # 合并后外接物理框
        anchor_x0 = bb[0]  # 卡片左边界基准
        prev_y0 = bb[1]  # 上一块纵坐标
        j = i + 1  # 向后探查同卡片后续块
        while j < n:  # 吸收属于同一 Prompt 示例卡片的连续文本/指令块
            nxt = raw_items[j]  # 候选后续块
            nk = nxt["kind"]  # 候选类型
            if nk not in ("text", "formula"):  # 遇到图片、表格或正常小标题立即闭合围栏
                break  # 终止聚合
            n_txt = str(nxt.get("markdown") or "").strip()  # 候选文本
            n_bb = nxt["bbox"]  # 候选坐标框
            same_col = abs(n_bb[0] - anchor_x0) <= max(page_w * 0.08, 45.0) and (n_bb[1] >= prev_y0 - 15.0)  # 同列且向下顺序排列
            if not same_col:  # 跨列切换（如进入右侧另一张四要素卡片）立即闭合当前围栏
                break  # 闭合当前 Prompt 围栏
            fence_lines.append(n_txt)  # 吸收当前块进 Prompt 围栏
            bb = [min(bb[0], n_bb[0]), min(bb[1], n_bb[1]), max(bb[2], n_bb[2]), max(bb[3], n_bb[3])]  # 扩展外接框
            prev_y0 = n_bb[1]  # 更新纵坐标
            j += 1  # 继续吸收下一块

        prompt_body = "\n".join(fence_lines).strip()  # 拼合完整 Prompt 模板全文
        fence_tok = "````" if "```" in prompt_body else "```"  # 若 Prompt 原文内含三反引号则自动升级为四反引号防围栏击穿
        out.append({"kind": "prompt_code", "bbox": [round(v, 1) for v in bb], "markdown": f"{fence_tok}markdown\n{prompt_body}\n{fence_tok}"})  # 输出干净的 fenced Markdown 代码块
        i = j  # 推进游标至已消费块之后
    return out  # 返回围栏隔离后的块流


class PPTXVisualVLParser(BaseDocumentParser):  # 商业一线路线 B：LibreOffice 无头转 PDF -> PaddleOCR-VL 视觉版面大模型 -> VLM 图表/流程增强 -> XML 备注无损回填
    """PowerPoint (.pptx) 视觉大模型主力解析器 v3.1（路线 B：OCR + VLM + 真实 bbox + Prompt 围栏隔离 + XML 演讲者备注 + 全页视觉索引）。"""  # 类文档字符串

    doc_type = "pptx"  # 声明源格式标识
    parser_name = "pptx_visual_vl_v3.1"  # 引擎版本号

    def __init__(
        self,
        model_client: ModelClientProtocol | None = None,
        *,
        paddle_client: Any | None = None,
        model: str | None = None,
        max_pages: int = 120,
        pending_fallback_s: float = 60.0,
        max_wait_s: float = 480.0,
    ) -> None:
        client = model_client or paddle_client
        self.model_client = client
        self.paddle_client = client
        cfg = getattr(client, "config", None)
        default_model = getattr(cfg, "paddle_ocr_vl_model", None) or getattr(client, "paddle_vl_model", None) or "PaddleOCR-VL-1.8"
        self.model = model or str(default_model)
        self.max_pages = max_pages
        self.pending_fallback_s = pending_fallback_s
        self.max_wait_s = max_wait_s

    def parse(  # 执行“XML 侧车 -> LibreOffice 无头转 PDF -> PaddleOCR-VL 视觉解析 -> 双阶段 VLM 增强 -> XML 备注融合 -> 三轨原子落盘”
        self,  # 当前解析器实例
        file_path: Path,  # 待解析 .pptx 路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        vlm_describer: Callable[[bytes, str], str] | None = None,  # 可选 VLM 视觉理解回调（deepseek-flash）
        max_vlm_calls_per_doc: int = 36,  # 单份 PPT 的 VLM 预算上限
        enable_vision_index: bool = False,  # 是否同步导出全页幻灯片视觉 PNG 索引（对接 58 号多模态 RAG）
        vision_index_max_pages: int = 100,  # 视觉索引最大导出页数
        lease: Any | None = None,  # 可选 P2 单文档超时租约
        **_: Any,  # 兼容透传其他扩展参数
    ) -> ParsedDocumentResult:  # 返回标准三轨交付对象
        """按商业平台主流路线 B 解析复杂 PPTX：无头渲染保真版面，视觉模型还原顺序与图示，XML 侧车无损回填演讲者备注。"""  # 方法文档字符串
        if not is_paddle_client_configured(self.model_client):  # 未配置视觉模型凭据时抛出降级异常
            raise make_fallback_error("未配置 PaddleOCR 云端 Token，PPTX 自动降级至离线结构化解析器。", engine=self.parser_name, reason="unconfigured")  # 抛出降级异常

        t0 = time.perf_counter()  # 计时起点
        out_md_path, assets_dir, assets_rel_prefix, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)  # 规划输出路径与无空格资产目录
        asset_pool = self.create_asset_pool(assets_dir, assets_rel_prefix)  # 创建单文档 MD5 内容寻址资产池

        if Presentation is None:
            require_dependency("pptx", "python-pptx", feature="PPTX 视觉解析侧车元数据抽取")
        if pymupdf is None:
            import_pymupdf(feature="PPTX 视觉解析渲染读取")

        vision_manifest_rel = ""
        with tempfile.TemporaryDirectory(prefix="gov_pptx_vl_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            with _open_pptx_memory_safe(file_path, strip_av_media=True) as (safe_pptx_path, _av_meta):
                all_slide_metas = _extract_pptx_sidecar_metadata(safe_pptx_path)
                visible_metas = [m for m in all_slide_metas if not m["is_hidden"]]
                hidden_skipped = len(all_slide_metas) - len(visible_metas)
                if len(visible_metas) > self.max_pages:
                    raise make_fallback_error(
                        f"PPTX 共 {len(visible_metas)} 页超过视觉模型上限（{self.max_pages} 页），自动降级。",
                        engine=self.parser_name,
                        reason="max_pages_exceeded",
                    )
                if lease is not None:
                    lease.check_timeout("pptx_libreoffice_render")
                rendered_pdf, nowrap_fixed = _render_pptx_to_pdf_via_libreoffice(safe_pptx_path, tmp_dir)

            # 可选三轨扩展：趁渲染好的高保真 PDF 仍在临时目录，直接同步导出全页幻灯片视觉 PNG（供 58 号多模态 RAG 使用！）
            if enable_vision_index:  # 开启视觉索引时导出全页幻灯片 PNG
                v_info = export_vision_index_pages(rendered_pdf, output_root, dpi=120, max_pages=vision_index_max_pages)  # 导出逐页视觉图与清单
                vision_manifest_rel = str(v_info.get("manifest_rel_path", ""))  # 记录清单相对路径

            pdf_doc = pymupdf.open(str(rendered_pdf))  # 打开渲染后的高保真 PDF
            total_pdf_pages = len(pdf_doc)  # 实际渲染出的 PDF 页数
            native_text = "\n".join(pdf_doc[i].get_text("text") or "" for i in range(total_pdf_pages))  # 提取 PDF 原生文本作为防吞字安全护栏基准
            page_rects = [(float(pdf_doc[i].rect.width), float(pdf_doc[i].rect.height)) for i in range(total_pdf_pages)]  # 缓存每页物理尺寸（pt）

            # 阶段 3：提交整份渲染 PDF 给 PaddleOCR-VL-1.8 视觉版面大模型并执行 MinerU 吞字安全护栏验收
            try:  # 容错调用云端异步版面解析接口
                if lease is not None:  # 提交前核验租约
                    lease.check_timeout("pptx_paddle_ocr_submit")  # 租约校验
                assert self.model_client is not None
                raw_res = self.model_client.parse_with_paddle_ocr(
                    file_path_or_url=str(rendered_pdf),
                    model=self.model,
                    poll_interval_s=3.0,
                    pending_fallback_s=self.pending_fallback_s,
                    max_wait_s=self.max_wait_s,
                )
            except LeaseExpiredError:
                pdf_doc.close()
                raise
            except ConfigurationError as exc:
                pdf_doc.close()
                raise make_fallback_error(
                    f"PaddleOCR 凭据未就绪，PPTX 自动降级：{exc}",
                    engine=self.parser_name,
                    reason="unconfigured",
                    cause=exc,
                ) from exc
            except Exception as exc:
                pdf_doc.close()
                raise make_fallback_error(
                    f"PPTX 视觉大模型解析异常，自动降级：{exc}",
                    engine=self.parser_name,
                    reason="cloud_error",
                    cause=exc,
                ) from exc

            res = normalize_ocr_result(raw_res, default_model=self.model)
            cloud_full_md = res["full_markdown"]
            pages_blocks: list[list[dict[str, Any]]] = res["pages_blocks"]
            pages_images: list[dict[str, str]] = res["pages_images"]
            pages_sizes: list[tuple[int, int]] = res["pages_sizes"]
            actual_model = res["model"]

            is_safe, guard_report = check_replacement_safety(native_text, cloud_full_md)  # MinerU 吞字安全护栏校验
            if not is_safe:  # 若视觉模型吞字 >=30% 则坚决拦截降级
                pdf_doc.close()  # 关闭句柄
                raise make_fallback_error(
                    f"PPTX 视觉模型吞字护栏触发（原生={guard_report['native_chars']}字, 模型={guard_report['external_chars']}字, 损失={guard_report['loss_ratio']:.1%}）",  # 护栏告警
                    engine=self.parser_name,  # 引擎标识
                    reason="safety_guard_failed",  # 原因码
                )

            stats: dict[str, Any] = {  # 汇总 PPTX 路线 B 全链路统计看板
                "total_slides": len(all_slide_metas),  # 原始总幻灯片数
                "visible_slides": 0,  # 最终输出的有效幻灯片数
                "hidden_skipped": hidden_skipped,  # 跳过隐藏草稿页数
                "end_slides_skipped": 0,  # 跳过谢幕页数
                "nowrap_shapes_fixed": nowrap_fixed,  # 预修复的 wrap="none" 过窄文本框数
                "cloud_model": actual_model,  # 视觉版面模型
                "chrome_blocks_removed": 0,  # 剔除的母版品牌角标与页码数
                "prompt_fences_isolated": 0,  # 围栏隔离防标题污染的 Prompt 代码块数
                "tables": 0,  # 还原的 GFM 表格数
                "degenerate_diagrams_rescued": 0,  # 自愈抢救的退化架构图数
                "images_localized": 0,  # 本地化入池业务图数
                "images_vlm": 0,  # 经过 VLM 完整视觉理解的图表数
                "diagram_slides_vlm": 0,  # 经过 VLM 补充视觉流程/拓扑解读的复杂图示页数
                "decorative_images_skipped": 0,  # 自动过滤的纯装饰插画/人像图数
                "speaker_notes": 0,  # XML 侧车无损回填的演讲者备注页数
                "asset_dedup_saved": 0,  # MD5 去重节省次数
            }

            # 预扫描跨页逐字完全相同的顶部母版页眉文本（保留数字不替换为 #，避免误杀“实操训练 1..4”系列真实标题！）
            top_exact_pages: dict[str, set[int]] = {}  # 精确去空白顶部短文本 -> 出现页码集合
            for p_i, blks in enumerate(pages_blocks, 1):  # 扫描各页顶部边距
                _, ih = pages_sizes[p_i - 1] if p_i - 1 < len(pages_sizes) else (0, 0)  # 页高
                if ih <= 0:  # 跳过无尺寸页
                    continue  # 下一页
                for b in blks:  # 遍历块
                    bb = b.get("block_bbox")  # 像素框
                    txt = str(b.get("block_content", "") or "").strip()  # 文本
                    if bb and len(bb) >= 4 and txt and len(txt) <= 25 and (float(bb[3]) / ih) <= 0.15:  # 顶部 15% 短文字
                        exact_k = re.sub(r"\s+", "", clean_text(txt)).lower()  # 保留数字做逐字精确匹配
                        if exact_k:  # 登记出现页码
                            top_exact_pages.setdefault(exact_k, set()).add(p_i)  # 记录页码
            repeated_top_exact = {s for s, ps in top_exact_pages.items() if len(ps) >= 3}  # 至少跨 3 页逐字完全相同的固定页眉/角标

            # 阶段 4：逐页解析结构化块流（收集嵌入式视觉槽位与复杂图示页候选，随后按两阶段预算执行 VLM 增强！）
            slide_records: list[dict[str, Any]] = []  # 按页暂存结构化块流，便于两阶段优先分配 VLM 预算
            embedded_visual_jobs: list[dict[str, Any]] = []  # Pass 1 最高优先级：PaddleOCR 切出的真实业务图/截图/架构图
            diagram_supplement_jobs: list[dict[str, Any]] = []  # Pass 2 次优先级：高复杂度手绘流程图/卡片矩阵页补充解读

            try:  # 确保关闭 PDF 与 HTTP 客户端
                with httpx.Client(timeout=30.0, follow_redirects=True) as http_cli:  # 复用连接下载云端切图
                    # 统计云端切图字节哈希跨页频次，过滤重复母版装饰图（>=3 页相同图直接跳过）
                    slide_img_cache: dict[tuple[int, int], bytes] = {}  # (p_idx, blk_idx) -> 原始图像字节
                    blob_page_counter: Counter[str] = Counter()  # MD5 -> 出现页数

                    for p_idx in range(1, total_pdf_pages + 1):  # 逐页预拉取视觉块图像并筛查跨页重复母版装饰图
                        p_blks = pages_blocks[p_idx - 1] if p_idx - 1 < len(pages_blocks) else []  # 当前页块列表
                        p_imgs = pages_images[p_idx - 1] if p_idx - 1 < len(pages_images) else {}  # 当前页切图字典
                        img_w, img_h = pages_sizes[p_idx - 1] if p_idx - 1 < len(pages_sizes) else (0, 0)  # 渲染像素尺寸
                        pw, ph = page_rects[p_idx - 1]  # PDF 物理宽高
                        seen_md5_in_slide: set[str] = set()  # 单页去重集合
                        for b_idx, blk in enumerate(p_blks):  # 遍历视觉块
                            lb = str(blk.get("block_label", "")).lower()  # 标签
                            px_bb = blk.get("block_bbox")  # 像素框
                            if lb not in _PPT_VISUAL_LABELS:  # 仅处理视觉图像块
                                continue  # 跳过
                            if px_bb and len(px_bb) >= 4 and ((px_bb[2] - px_bb[0]) < 55 or (px_bb[3] - px_bb[1]) < 40):  # 过滤极小角标
                                continue  # 跳过小图标
                            raw_b: bytes | None = None  # 图像字节
                            url = _match_cloud_image_url(px_bb, p_imgs)  # 匹配云端签名 URL
                            if url:  # 优先拉取云端切图
                                try:  # 容错下载
                                    resp_i = http_cli.get(url)  # 拉取
                                    if resp_i.status_code == 200 and len(resp_i.content) > 200:  # 核验载荷
                                        raw_b = resp_i.content  # 采纳
                                except Exception:  # 失败走本地裁剪
                                    raw_b = None  # 清空
                            if raw_b is None:  # 本地 PyMuPDF 150 DPI 按框重裁兜底
                                pdf_bb = _pixel_bbox_to_pdf_bbox(px_bb, img_w, img_h, pw, ph)  # 映射坐标
                                clip_r = pymupdf.Rect(*pdf_bb) & pdf_doc[p_idx - 1].rect  # 合法裁剪区
                                if clip_r.width >= 35.0 and clip_r.height >= 25.0:  # 合法尺寸
                                    raw_b = pdf_doc[p_idx - 1].get_pixmap(dpi=150, clip=clip_r).tobytes("png")  # 高清光栅化
                            if raw_b:  # 缓存并统计跨页出现次数
                                slide_img_cache[(p_idx, b_idx)] = raw_b  # 暂存图像字节
                                h16 = hashlib.md5(raw_b).hexdigest()[:16]  # 图像指纹
                                if h16 not in seen_md5_in_slide:  # 单页去重计次
                                    seen_md5_in_slide.add(h16)  # 登记
                                    blob_page_counter[h16] += 1  # 跨页计数 +1

                    repeated_visual_hashes = {h for h, cnt in blob_page_counter.items() if cnt >= 3}  # 跨 >=3 页相同母版图黑名单

                    for p_idx in range(1, total_pdf_pages + 1):  # 逐页将视觉块流整理为结构化幻灯片记录
                        if lease is not None:  # 每页检查超时租约
                            lease.check_timeout(f"pptx_vl_slide_{p_idx}")  # 租约校验
                        meta = visible_metas[p_idx - 1] if p_idx - 1 < len(visible_metas) else {"slide_num": p_idx, "is_end_slide": False, "fallback_title": "", "speaker_notes": "", "xml_compact_text": "", "is_diagram_slide": False, "diagram_score": 0}  # 精确对齐 XML 侧车元数据
                        if meta["is_end_slide"]:  # 主动跳过纯谢幕页（如 THANKS）
                            stats["end_slides_skipped"] += 1  # 谢幕跳过 +1
                            continue  # 跳过该页

                        orig_snum = int(meta["slide_num"])  # 原始幻灯片页码
                        pw, ph = page_rects[p_idx - 1]  # 物理宽高（pt）
                        img_w, img_h = pages_sizes[p_idx - 1] if p_idx - 1 < len(pages_sizes) else (0, 0)  # 渲染像素尺寸
                        p_blks = pages_blocks[p_idx - 1] if p_idx - 1 < len(pages_blocks) else []  # 当前页视觉块
                        xml_compact = str(meta.get("xml_compact_text", ""))  # 当前页 XML 自有文本（不含母版 Logo）

                        slide_title = ""  # 当前页真实主标题
                        raw_items: list[dict[str, Any]] = []  # 当前页净化后的有序块流
                        max_visual_area_ratio = 0.0  # 记录本页 PaddleOCR 已捕获的最大视觉图占页面积比

                        for b_idx, blk in enumerate(p_blks):  # 按视觉模型阅读顺序逐块转化
                            lb = str(blk.get("block_label", "text")).lower()  # 版面标签
                            px_bb = blk.get("block_bbox")  # 像素框
                            pdf_bb = _pixel_bbox_to_pdf_bbox(px_bb, img_w, img_h, pw, ph)  # 真实 PDF 点坐标（pt）
                            raw_c = str(blk.get("block_content", "") or "").strip()  # 原始文本
                            y0_r = (pdf_bb[1] / ph) if ph > 0 else 0.0  # 顶边距比
                            y1_r = (pdf_bb[3] / ph) if ph > 0 else 1.0  # 底边距比

                            if lb in _PPT_NOISE_LABELS:  # 跳过页码、header_image 品牌 Logo 与边注
                                stats["chrome_blocks_removed"] += 1  # 去噪计数 +1
                                continue  # 跳过
                            if raw_c:  # 检查顶部母版品牌文字（如 Slide 4 左上角“百度智能云”——不在 XML 自有文本里！）
                                compact_c = re.sub(r"\s+", "", clean_text(raw_c)).lower()  # 紧凑文本（保留数字，绝不误杀“实操训练 1..4”）
                                if y1_r <= 0.16 and len(compact_c) <= 15 and ((xml_compact and compact_c not in xml_compact) or compact_c in repeated_top_exact):  # 命中母版角标/品牌文字
                                    stats["chrome_blocks_removed"] += 1  # 去噪计数 +1
                                    continue  # 剥离品牌角标
                                if lb == "header" and y1_r <= 0.14 and len(raw_c) <= 80:  # 显式顶部页眉
                                    stats["chrome_blocks_removed"] += 1  # 去噪计数 +1
                                    continue  # 剥离
                                if lb == "footer" and y0_r >= 0.91 and len(raw_c) <= 60:  # 底部页脚
                                    stats["chrome_blocks_removed"] += 1  # 去噪计数 +1
                                    continue  # 剥离

                            # 视觉图像 / 图表 / 截图块：登记至 Pass 1 最高优先级 VLM 任务池
                            if lb in _PPT_VISUAL_LABELS:  # 图像块
                                raw_b = slide_img_cache.get((p_idx, b_idx))  # 取预拉取图像字节
                                if not raw_b:  # 无有效字节跳过
                                    continue  # 跳过
                                if hashlib.md5(raw_b).hexdigest()[:16] in repeated_visual_hashes:  # 拦截重复母版图
                                    stats["chrome_blocks_removed"] += 1  # 计入过滤
                                    continue  # 跳过
                                area_r = ((pdf_bb[2] - pdf_bb[0]) * (pdf_bb[3] - pdf_bb[1])) / max(pw * ph, 1.0)  # 计算占页视觉面积比
                                max_visual_area_ratio = max(max_visual_area_ratio, area_r)  # 更新本页最大图面积比
                                item_ref: dict[str, Any] = {"kind": "visual_slot", "bbox": pdf_bb, "markdown": "", "crop_image_path": "", "asset_uri": "", "vlm_description": "", "skip": False}  # 占位引用
                                raw_items.append(item_ref)  # 原位占位保持阅读顺序
                                embedded_visual_jobs.append({"item": item_ref, "raw_bytes": raw_b, "slide_num": orig_snum, "kind_tag": "cloud_fig", "area_ratio": area_r})  # 加入 Pass 1 高优 VLM 队列
                                continue  # 下一块

                            # HTML 表格块：展开 rowspan/colspan 转 GFM 表格（退化超大 1 行空表自动抢救为架构图！）
                            if lb == "table":  # 表格块
                                mat = _expand_html_table_to_matrix(raw_c) if "<table" in raw_c.lower() else []  # 展开矩阵
                                uniq_chars = sum(len(s) for s in {c.strip() for r in mat for c in r if c.strip()})  # 独立文本字数
                                w_r = (pdf_bb[2] - pdf_bb[0]) / max(pw, 1.0)  # 宽度比
                                h_r = (pdf_bb[3] - pdf_bb[1]) / max(ph, 1.0)  # 高度比
                                if len(mat) <= 1 and uniq_chars < 60 and w_r >= 0.35 and h_r >= 0.25:  # 命中退化架构图
                                    clip_r = pymupdf.Rect(*pdf_bb) & pdf_doc[p_idx - 1].rect  # 合法裁剪区
                                    if clip_r.width >= 80.0 and clip_r.height >= 60.0:  # 合法尺寸
                                        png_b = pdf_doc[p_idx - 1].get_pixmap(dpi=150, clip=clip_r).tobytes("png")  # 高清重裁
                                        max_visual_area_ratio = max(max_visual_area_ratio, w_r * h_r)  # 更新图面积比
                                        item_ref = {"kind": "visual_slot", "bbox": pdf_bb, "markdown": "", "crop_image_path": "", "asset_uri": "", "vlm_description": "", "skip": False}  # 占位引用
                                        raw_items.append(item_ref)  # 占位
                                        embedded_visual_jobs.append({"item": item_ref, "raw_bytes": png_b, "slide_num": orig_snum, "kind_tag": "rescued_diag", "area_ratio": w_r * h_r})  # 入队 Pass 1
                                        stats["degenerate_diagrams_rescued"] += 1  # 自愈计数 +1
                                        continue  # 下一块
                                if mat:  # 有效数据表格
                                    md_t, t_json = matrix_to_markdown_and_json(mat)  # 转 GFM + JSON
                                    if md_t:  # 非空表入队
                                        stats["tables"] += 1  # 表格计数 +1
                                        raw_items.append({"kind": "table", "bbox": pdf_bb, "markdown": md_t, "table_json": t_json})  # 登记表格块
                                continue  # 下一块

                            if not raw_c:  # 跳过空块
                                continue  # 下一块

                            norm_c = _strip_trailing_chrome_lines(_normalize_cloud_markdown_math(raw_c), repeated_top_exact)  # 清洗公式与尾行页码
                            if not norm_c:  # 清洗后为空跳过
                                continue  # 下一块

                            # 标题块识别：顶部首个非 Prompt 指令标题直接作为本页 H2 主标题，其余页内子标题一律归为 H3！
                            if lb in _PPT_HEADING_LABELS:  # 视觉标题块
                                if _PPT_PROMPT_DIRECTIVE_RE.match(norm_c):  # Prompt 示例里的 `## 任务` / `# 角色设定` 绝不当章节标题，交由围栏聚合器！
                                    raw_items.append({"kind": "text", "bbox": pdf_bb, "markdown": norm_c})  # 按普通块入队等待围栏聚合
                                    continue  # 下一块
                                clean_h = clean_text(norm_c)  # 清洗单行标题
                                if not slide_title and y0_r <= 0.28 and len(clean_h) <= 90:  # 顶部 28% 内首个主标题 -> 升级为本页 H2！
                                    slide_title = clean_h  # 设为本页真实标题（不重复输出）
                                    continue  # 下一块
                                raw_items.append({"kind": "subheading", "bbox": pdf_bb, "title": clean_h, "markdown": f"### {clean_h}"})  # 页内子标题严格钳位 H3
                                continue  # 下一块

                            # 普通正文 / 公式 / 图注块
                            b_kind = "formula" if ("$" in norm_c and has_math_content(norm_c)) else "text"  # 区分公式与文本
                            raw_items.append({"kind": b_kind, "bbox": pdf_bb, "markdown": norm_c})  # 入队

                        # 兜底确定本页真实主标题（彻底告别“Slide N：Slide N”！）
                        if not slide_title:  # 视觉块顶部未命中标题时，依次尝试目录页判定与 XML 备选大字号标题
                            joined_preview = " ".join(str(x.get("markdown", "")) for x in raw_items[:6])  # 取前几块预览
                            if len(re.findall(r"\b0[1-9]\b", joined_preview)) >= 4 and len(raw_items) <= 10:  # 典型多条目编号目录页（如 Slide 4）
                                slide_title = "课程目录"  # 语义化目录标题
                            elif meta.get("fallback_title"):  # 使用 XML 最大字号顶部标题
                                slide_title = str(meta["fallback_title"])  # 采纳 XML 备选标题
                            else:  # 极端空白页兜底
                                slide_title = f"Slide {orig_snum}"  # 兜底页号

                        # Prompt 模板代码围栏聚合（把连续的 `# 角色设定` / `## 任务` 打包进单个 ```markdown 代码块！）
                        merged_items = _aggregate_prompt_fences(raw_items, page_w=pw)  # 聚合并围栏隔离 Prompt 模板
                        stats["prompt_fences_isolated"] += sum(1 for x in merged_items if x["kind"] == "prompt_code")  # 统计隔离的 Prompt 代码块

                        rec = {  # 登记本页结构化渲染上下文
                            "p_idx": p_idx,  # PDF 页序
                            "slide_num": orig_snum,  # 原始幻灯片页码
                            "title": slide_title,  # 真实主标题
                            "pw": pw,  # 页宽（pt）
                            "ph": ph,  # 页高（pt）
                            "items": merged_items,  # 围栏隔离后的块流
                            "speaker_notes": str(meta.get("speaker_notes", "")),  # XML 侧车演讲者备注
                            "supplement_slot": None,  # 可选 Pass 2 视觉流程补充槽位
                        }
                        # 若本页属于高复杂度手绘流程图/能力矩阵页，且 PaddleOCR 未切出占页 >=20% 的整图，则登记 Pass 2 视觉流程补充候选
                        if meta.get("is_diagram_slide") and max_visual_area_ratio < 0.20 and vlm_describer is not None:  # 命中复杂无图手绘页
                            supp_clip = pymupdf.Rect(0.0, ph * 0.14, pw, ph * 0.99) & pdf_doc[p_idx - 1].rect  # 裁去顶部重复标题与品牌角标，聚焦主体图示区
                            supp_png = pdf_doc[p_idx - 1].get_pixmap(dpi=140, clip=supp_clip).tobytes("png")  # 140 DPI 高清渲染主体区
                            supp_slot: dict[str, Any] = {"kind": "diagram_vlm", "bbox": [round(supp_clip.x0, 1), round(supp_clip.y0, 1), round(supp_clip.x1, 1), round(supp_clip.y1, 1)], "markdown": "", "crop_image_path": "", "asset_uri": "", "vlm_description": "", "skip": True}  # 默认跳过，仅 VLM 确认有图解才启用
                            rec["supplement_slot"] = supp_slot  # 挂载补充槽位
                            diagram_supplement_jobs.append({"slot": supp_slot, "raw_bytes": supp_png, "slide_num": orig_snum, "title": slide_title, "score": int(meta.get("diagram_score", 0))})  # 入队 Pass 2
                        slide_records.append(rec)  # 登记当前页

                # 阶段 5：两阶段预算优先级 VLM 视觉理解（Pass 1 优先保障全部真实嵌入图/课表/账单不饿死；Pass 2 剩余预算按复杂度给手绘流程图补强！）
                vlm_budget_used = 0  # 记录已消耗 VLM 次数
                # Pass 1：优先处理全部 PaddleOCR 切出的真实业务图与自愈架构图
                for job in embedded_visual_jobs:  # 逐张嵌入图入 MD5 池并调 VLM
                    if lease is not None:  # 检查租约
                        lease.check_timeout(f"pptx_vlm_embed_s{job['slide_num']}")  # 租约校验
                    s_num = job["slide_num"]  # 页码
                    it_ref = job["item"]  # 对应块槽位
                    part, is_new = asset_pool.register_image(job["raw_bytes"], name_hint=f"slide{s_num:02d}_{job['kind_tag']}")  # MD5 去重原子落盘
                    desc = part.vlm_description  # 命中去重直接复用
                    if is_new and vlm_describer is not None and vlm_budget_used < max_vlm_calls_per_doc:  # 新图且有预算
                        try:  # 容错调用 VLM
                            png_disk = (assets_dir / Path(part.rel_path).name).read_bytes()  # 读取规范化白底 PNG
                            desc = vlm_describer(png_disk, f"{file_path.name} Slide {s_num} 业务图表/截图完整信息提取")  # 调用无截断 VLM 回调
                            part.vlm_description = desc  # 写入资产池缓存
                            vlm_budget_used += 1  # 扣减预算
                        except Exception:  # 单次失败降级
                            desc = ""  # 清空
                    if desc and _VLM_SKIP_SENTINEL_RE.search(desc):  # VLM 明确判定为纯装饰人物肖像/抽象齿轮插画：不注入噪声描述！
                        stats["decorative_images_skipped"] += 1  # 记录已拦截装饰噪图
                        it_ref["skip"] = True  # 标记跳过，保持正文 100% 高信噪比
                        # 删除无引用的装饰图文件防止留下孤立 PNG 资产
                        try:  # 清理装饰图磁盘文件与池记录
                            (assets_dir / Path(part.rel_path).name).unlink(missing_ok=True)  # 删孤立图
                            asset_pool._parts.pop(part.asset_id, None)  # 移出资产池
                        except Exception:  # 忽略清理异常
                            pass  # 跳过
                        continue  # 处理下一张图
                    stats["images_localized"] += 1  # 真实业务图入池计数 +1
                    if desc:  # 统计有效 VLM 增强数
                        stats["images_vlm"] += 1  # VLM 计数 +1
                    it_ref["crop_image_path"] = part.rel_path  # 记录相对路径
                    it_ref["asset_uri"] = part.to_uri()  # 记录 MD5 URI
                    it_ref["vlm_description"] = desc  # 记录完整 VLM 摘要
                    vlm_quote = format_vlm_blockquote("PPT 图表视觉理解", desc) if desc else ""  # 安全多行引用块渲染
                    it_ref["markdown"] = f"![{Path(part.rel_path).name}]({part.rel_path})" + (f"\n\n{vlm_quote}" if vlm_quote else "")  # 拼装标准图文块

                # Pass 2：使用剩余 VLM 预算，按视觉复杂度降序为无整图的手绘流程图/架构卡片页补充视觉拓扑解读（上限 12 页防耗时过长）
                diagram_supplement_jobs.sort(key=lambda x: x["score"], reverse=True)  # 优先挑连线与图形最密集的页面
                max_supp = min(12, max(0, max_vlm_calls_per_doc - vlm_budget_used))  # 控制补充图解预算上限
                for job in diagram_supplement_jobs[:max_supp]:  # 逐页调用 VLM 判别并解读流程图/拓扑关系
                    if lease is not None:  # 核验租约
                        lease.check_timeout(f"pptx_vlm_diag_s{job['slide_num']}")  # 租约校验
                    prompt_hint = (  # 定制 PPT 视觉拓扑补充提示词（纯文字页强制返回 [NO_DIAGRAM] 绝不废话！）
                        f"请用精炼中文补充解读这页 PPT（Slide {job['slide_num']}《{job['title']}》）中的视觉流程图、架构拓扑、"
                        "箭头指向关系或分栏卡片归属层级（不超过 220 字，避免机械重复已提取的纯文字正文）。"
                        "如果本页只是普通纯文字列表或左右文字卡片、没有需要视觉补充的箭头/流程图/矩阵层级，请仅回复 [NO_DIAGRAM]。"
                    )
                    try:  # 调用 VLM 判别视觉拓扑
                        desc = vlm_describer(job["raw_bytes"], prompt_hint) if vlm_describer else ""  # 获取视觉拓扑解读
                        vlm_budget_used += 1  # 扣减预算
                    except Exception:  # 单次失败静默跳过
                        desc = ""  # 清空
                    if not desc or _VLM_SKIP_SENTINEL_RE.search(desc):  # 无实质流程图/拓扑语义时跳过，不产生冗余截图
                        continue  # 下一页
                    part, _ = asset_pool.register_image(job["raw_bytes"], name_hint=f"slide{job['slide_num']:02d}_diagram")  # 仅对有价值图示页落盘截图
                    part.vlm_description = desc  # 缓存摘要
                    slot = job["slot"]  # 回填槽位
                    slot["skip"] = False  # 激活输出
                    slot["crop_image_path"] = part.rel_path  # 记录相对路径
                    slot["asset_uri"] = part.to_uri()  # 记录 URI
                    slot["vlm_description"] = desc  # 记录视觉解读
                    slot["markdown"] = f"![{Path(part.rel_path).name}]({part.rel_path})\n\n{format_vlm_blockquote('PPT 视觉版面与流程解读', desc)}"  # 拼装图文块
                    stats["images_localized"] += 1  # 业务图 +1
                    stats["images_vlm"] += 1  # VLM +1
                    stats["diagram_slides_vlm"] += 1  # 图示增强页 +1
            finally:  # 无论成功异常确保释放本地渲染 PDF 句柄
                pdf_doc.close()  # 关闭 PDF

        # 阶段 6：渲染最终同构 Markdown（严格保证：全篇唯一 H1 + 每页唯一 H2 + 100% 真实 pt 级 bbox + XML 备注挂载）
        md_lines: list[str] = [f"# {file_path.stem}", ""]  # 全篇唯一一级文档主标题
        pages: list[ParsedPage] = []  # 收集全部逻辑页对象

        for rec in slide_records:  # 逐页输出标准同构 Markdown 与 ParsedPage
            orig_snum = rec["slide_num"]  # 原始 1-based 幻灯片号
            heading = rec["title"]  # 真实主标题
            pw, ph = rec["pw"], rec["ph"]  # 物理页尺寸（pt）
            sec_path = f"{file_path.stem} > Slide {orig_snum}: {heading}"  # 完整章节面包屑
            stats["visible_slides"] += 1  # 可见有效页 +1

            md_lines.append(self.format_anchor("slide", {"slide_num": orig_snum, "title": heading, "width": round(pw, 1), "height": round(ph, 1), "section_path": sec_path}))  # 页级锚点
            md_lines.extend([f"## Slide {orig_snum}：{heading}", ""])  # 每页唯一 H2 幻灯片标题
            pg_blocks: list[ParsedBlock] = [  # 先登记幻灯片 H2 标题块
                ParsedBlock(
                    block_id=f"s{orig_snum:02d}_heading",  # 标题块 ID
                    block_type="heading",  # 语义类型
                    page_num=orig_snum,  # 幻灯片号
                    bbox=[0.0, 0.0, round(pw, 1), round(min(ph * 0.16, 90.0), 1)],  # 顶部标题物理框
                    markdown=f"## Slide {orig_snum}：{heading}",  # 标题文本
                    section_path=sec_path,  # 面包屑
                    heading_level=2,  # H2 层级
                    pdf_source_map=[{"page_idx": rec["p_idx"] - 1, "bbox": [0.0, 0.0, round(pw, 1), round(min(ph * 0.16, 90.0), 1)]}],  # 溯源映射
                    metadata={"cloud_model": actual_model},  # 视觉模型标识
                )
            ]

            c_blk = c_tbl = c_img = 0  # 页内分类计数器
            for it in rec["items"]:  # 逐项输出结构化内容块
                if it.get("skip"):  # 跳过已过滤的纯装饰噪图
                    continue  # 下一项
                kind = it["kind"]  # 语义类型
                bb = it["bbox"]  # 真实 PDF 点坐标（pt）
                src_map = [{"page_idx": rec["p_idx"] - 1, "bbox": bb}]  # 物理坐标溯源

                if kind == "visual_slot":  # 业务图/截图块
                    if not it.get("markdown"):  # 空槽位跳过
                        continue  # 下一项
                    c_img += 1  # 图片计数 +1
                    blk = ParsedBlock(  # 封装视觉图表块
                        block_id=f"s{orig_snum:02d}_img_{c_img:02d}",  # 块 ID
                        block_type="chart",  # 语义类型
                        page_num=orig_snum,  # 幻灯片号
                        bbox=bb,  # 真实物理坐标框
                        markdown=it["markdown"],  # 图链 + VLM 摘要
                        section_path=sec_path,  # 面包屑
                        crop_image_path=it.get("crop_image_path") or None,  # 相对图片路径
                        asset_uri=it.get("asset_uri") or None,  # MD5 URI
                        pdf_source_map=src_map,  # 溯源映射
                        metadata={"cloud_model": actual_model, "vlm_description": it.get("vlm_description", "")},  # 扩展元数据
                    )
                    pg_blocks.append(blk)  # 入页列表
                    md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), blk.markdown, ""])  # 输出锚点与图文块
                    continue  # 下一项

                if kind == "table":  # GFM 表格块
                    c_tbl += 1  # 表格号 +1
                    t_json = it["table_json"]  # 表格结构化 JSON
                    blk = ParsedBlock(  # 封装表格块
                        block_id=f"s{orig_snum:02d}_table_{c_tbl:02d}",  # 块 ID
                        block_type="table",  # 语义类型
                        page_num=orig_snum,  # 幻灯片号
                        bbox=bb,  # 真实坐标框
                        markdown=it["markdown"],  # GFM 表正文
                        section_path=sec_path,  # 面包屑
                        pdf_source_map=src_map,  # 溯源映射
                        metadata={"cloud_model": actual_model, "row_count": t_json["row_count"], "col_count": t_json["col_count"], "table_json": t_json},  # 元数据
                    )
                    pg_blocks.append(blk)  # 入页列表
                    md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), blk.markdown, ""])  # 输出锚点与表格
                    continue  # 下一项

                if kind == "prompt_code":  # 围栏隔离后的 Prompt 模板代码块
                    c_blk += 1  # 块号 +1
                    blk = ParsedBlock(  # 封装代码块
                        block_id=f"s{orig_snum:02d}_code_{c_blk:02d}",  # 块 ID
                        block_type="code",  # 语义类型
                        page_num=orig_snum,  # 幻灯片号
                        bbox=bb,  # 真实坐标框
                        markdown=it["markdown"],  # fenced ```markdown 块
                        section_path=sec_path,  # 面包屑
                        pdf_source_map=src_map,  # 溯源映射
                        metadata={"cloud_model": actual_model, "code_lang": "markdown", "prompt_fence": True},  # 标注 Prompt 围栏保护
                    )
                    pg_blocks.append(blk)  # 入页列表
                    md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), blk.markdown, ""])  # 输出锚点与代码块
                    continue  # 下一项

                if kind == "subheading":  # 页内子标题（严格 H3 绝不污染 H1/H2 大纲！）
                    c_blk += 1  # 块号 +1
                    blk = ParsedBlock(  # 封装 H3 子标题块
                        block_id=f"s{orig_snum:02d}_subh_{c_blk:02d}",  # 块 ID
                        block_type="heading",  # 语义类型
                        page_num=orig_snum,  # 幻灯片号
                        bbox=bb,  # 真实坐标框
                        markdown=it["markdown"],  # ### 子标题
                        section_path=f"{sec_path} > {it['title']}",  # 子面包屑
                        heading_level=3,  # H3 层级
                        pdf_source_map=src_map,  # 溯源映射
                        metadata={"cloud_model": actual_model},  # 模型元数据
                    )
                    pg_blocks.append(blk)  # 入页列表
                    md_lines.extend([blk.markdown, ""])  # 输出子标题
                    continue  # 下一项

                # 普通正文或公式块（兜底防线：严禁正文行以 `# ` 或 `## ` 开头污染目录树！）
                c_blk += 1  # 块号 +1
                safe_md = re.sub(r"^(#{1,2})\s+", r"### ", it["markdown"], flags=re.M)  # 双重兜底防 H1/H2 泄露
                blk = ParsedBlock(  # 封装正文/公式块
                    block_id=f"s{orig_snum:02d}_{kind}_{c_blk:02d}",  # 块 ID
                    block_type=kind,  # 语义类型（text / formula）
                    page_num=orig_snum,  # 幻灯片号
                    bbox=bb,  # 真实坐标框
                    markdown=safe_md,  # 洁净正文
                    section_path=sec_path,  # 面包屑
                    pdf_source_map=src_map,  # 溯源映射
                    metadata={"cloud_model": actual_model},  # 模型元数据
                )
                pg_blocks.append(blk)  # 入页列表
                if kind == "formula":  # 公式块附带定位锚点
                    md_lines.append(self.format_anchor("block", blk.to_anchor_dict()))  # 输出公式锚点
                md_lines.extend([safe_md, ""])  # 输出正文

            # 若 Pass 2 为本复杂图示页补充了视觉流程图/拓扑解读，挂载在页末备注前
            supp = rec.get("supplement_slot")  # 取出补充图示槽位
            if supp and not supp.get("skip") and supp.get("markdown"):  # 确认已激活
                c_img += 1  # 图号 +1
                s_blk = ParsedBlock(  # 封装视觉流程补充块
                    block_id=f"s{orig_snum:02d}_diagram_{c_img:02d}",  # 块 ID
                    block_type="chart",  # 语义类型
                    page_num=orig_snum,  # 幻灯片号
                    bbox=supp["bbox"],  # 主体区坐标框
                    markdown=supp["markdown"],  # 截图 + 流程拓扑解读
                    section_path=sec_path,  # 面包屑
                    crop_image_path=supp.get("crop_image_path") or None,  # 相对路径
                    asset_uri=supp.get("asset_uri") or None,  # MD5 URI
                    pdf_source_map=[{"page_idx": rec["p_idx"] - 1, "bbox": supp["bbox"]}],  # 溯源映射
                    metadata={"cloud_model": actual_model, "vlm_diagram_supplement": True, "vlm_description": supp.get("vlm_description", "")},  # 元数据
                )
                pg_blocks.append(s_blk)  # 入页列表
                md_lines.extend([self.format_anchor("block", s_blk.to_anchor_dict()), s_blk.markdown, ""])  # 输出

            # XML 侧车无损回填演讲者备注（多行备注每行加 `> `，含 Prompt 参考答案 `#/##` 时自动围栏隔离防污染标题树！）
            note_txt = rec.get("speaker_notes", "").strip()  # 读取演讲者备注
            if note_txt:  # 非空备注挂载
                stats["speaker_notes"] += 1  # 备注计数 +1
                if any(_PPT_PROMPT_DIRECTIVE_RE.match(ln.strip()) for ln in note_txt.splitlines()):  # 备注内含 Prompt 模板参考答案（如 Slide 33）
                    nf_tok = "````" if "```" in note_txt else "```"  # 防嵌套反引号击穿
                    quoted_body = "\n".join(f"> {ln}" if ln.strip() else ">" for ln in [f"{nf_tok}markdown", *note_txt.splitlines(), nf_tok])  # 包装在引用块 + 围栏代码块内
                    note_md = f"> **[演讲者备注]**：\n>\n{quoted_body}"  # 既完整保留参考 Prompt 又 100% 不污染 H1/H2 大纲树
                elif "\n" in note_txt:  # 多行普通备注：逐行加引用前缀防漏出 blockquote
                    note_lines = note_txt.splitlines()  # 拆行
                    note_md = f"> **[演讲者备注]**：{note_lines[0]}\n" + "\n".join(f"> {ln}" if ln.strip() else ">" for ln in note_lines[1:])  # 全部包裹在引用块内
                else:  # 单行备注简洁输出
                    note_md = f"> **[演讲者备注]**：{note_txt}"  # 标准单行备注引用块
                n_blk = ParsedBlock(  # 封装备注块
                    block_id=f"s{orig_snum:02d}_notes",  # 块 ID
                    block_type="notes",  # 语义类型
                    page_num=orig_snum,  # 幻灯片号
                    bbox=[0.0, round(ph, 1), round(pw, 1), round(ph, 1)],  # 页末备注虚拟定位
                    markdown=note_md,  # 洁净备注正文
                    section_path=sec_path,  # 面包屑
                    metadata={"source": "pptx_xml_sidecar"},  # 标注来自 XML 侧车回填
                )
                pg_blocks.append(n_blk)  # 入页列表
                md_lines.extend([self.format_anchor("block", n_blk.to_anchor_dict()), n_blk.markdown, ""])  # 输出锚点与备注

            pages.append(ParsedPage(page_num=orig_snum, page_width=pw, page_height=ph, page_layout="pptx_visual_vl", unit_title=heading, blocks=pg_blocks))  # 登记本页对象

        stats["asset_dedup_saved"] = asset_pool.dedup_hits  # 回填 MD5 去重节省数
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()  # 合成完整同构正文
        elapsed = time.perf_counter() - t0  # 计算总耗时
        fm = self.build_frontmatter(  # 构建标准 YAML Frontmatter
            source_path=file_path,  # 源 PPTX 路径
            rel_src=rel_src,  # 脱敏相对路径
            body_text=body,  # 正文（用于计算 SimHash）
            stats=stats,  # 全流程统计看板
            elapsed_seconds=elapsed,  # 耗时
            assets_rel_prefix=assets_rel_prefix if asset_pool.parts else None,  # 资产目录
            extra={  # 写入视觉模型、护栏、VLM 预算与三轨视觉索引路径
                "cloud_model": actual_model,  # 视觉版面模型
                "vlm_calls_used": vlm_budget_used,  # VLM 总消耗
                "asset_dedup_saved": asset_pool.dedup_hits,  # MD5 去重节省数
                "safety_guard": guard_report,  # 吞字护栏验收报告
                **({"vision_index_manifest": vision_manifest_rel} if vision_manifest_rel else {}),  # 同步挂接三轨视觉索引清单
            },
        )
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回三轨交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对路径
            doc_type=self.doc_type,  # 格式标识
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 相对路径
            content_list_path=cl_rel,  # content_list 相对路径
            assets_dir=f"{self.doc_type}/{assets_rel_prefix}" if asset_pool.parts else "",  # 资产目录
            total_units=stats["visible_slides"],  # 有效幻灯片数
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 成功终态
            frontmatter=fm,  # 文档头
            asset_dedup_saved=asset_pool.dedup_hits,  # MD5 去重数
            pages=pages,  # 逻辑页列表
            stats=stats,  # 统计字典
        )


def _iter_ppt_shapes(shapes: Any) -> Any:  # 递归展开组合图形内部全部子形状
    """递归展开 PPT 组合图形（GROUP）内部所有子形状，防止遗漏嵌套文本框或表格。"""  # 函数文档字符串
    for sp in shapes:  # 遍历形状
        yield sp  # 产出当前形状
        if sp.shape_type == MSO_SHAPE_TYPE.GROUP:  # 命中组合图形
            yield from _iter_ppt_shapes(sp.shapes)  # 递归展开子形状


def _xy_sort_ppt_boxes(items: list[dict[str, Any]], slide_w: float) -> list[dict[str, Any]]:  # 双栏感知 XY 阅读序重排
    """对 PPT 页面文本框执行双栏感知 XY 排序（先左栏自上而下，再右栏自上而下）。"""  # 函数文档字符串
    if len(items) <= 1:  # 单框无需重排
        return items  # 原样返回
    mid = slide_w * 0.5  # 中轴线
    left = [it for it in items if it["x1"] <= mid + slide_w * 0.03]  # 左栏候选
    right = [it for it in items if it["x0"] >= mid - slide_w * 0.03]  # 右栏候选
    if left and right and (len(left) + len(right) == len(items)):  # 标准双栏
        left.sort(key=lambda x: (round(x["y0"], 0), x["x0"]))  # 左栏排布
        right.sort(key=lambda x: (round(x["y0"], 0), x["x0"]))  # 右栏排布
        return left + right  # 先左后右
    return sorted(items, key=lambda x: (int(x["y0"] / max(slide_w * 0.025, 1.0)), x["x0"]))  # 行带排序


class PPTXDocumentParser(BaseDocumentParser):
    """PowerPoint (.pptx) 离线结构化解析器（内存安全剥离音视频 + max_pages 截断 + 隐藏/谢幕过滤 + 双栏排序 + 演讲者备注 + MD5 资产池）。"""

    doc_type = "pptx"
    parser_name = "pptx_structured_parser_v3.2"

    def parse(
        self,
        file_path: Path,
        raw_root: Path,
        output_root: Path,
        vlm_describer: Callable[[bytes, str], str] | None = None,
        max_pages: int | None = None,
        max_vlm_calls_per_doc: int = 24,
        pptx_strip_av_media: bool = True,
        pptx_max_image_pixels: int = 2400,
        lease: Any | None = None,
        **kwargs: Any,
    ) -> ParsedDocumentResult:
        """解析 `.pptx` 可见幻灯片并双轨原子落盘同构 Markdown 与 `content_list.json`（内置超大 PPTX 内存防 OOM 保护）。"""
        if Presentation is None:
            require_dependency("pptx", "python-pptx", feature="PPTX 离线结构化解析")
        if Image is None:
            require_dependency("PIL.Image", "pillow", feature="PPTX 嵌入式图片解析")

        t0 = time.perf_counter()
        out_md_path, assets_dir, assets_rel_prefix, rel_src = self.resolve_output_paths(
            file_path, raw_root, output_root, create_assets_dir=False
        )
        asset_pool = self.create_asset_pool(
            assets_dir, assets_rel_prefix, max_image_side=pptx_max_image_pixels
        )

        if lease is not None:
            lease.check_timeout("pptx_open")

        with _open_pptx_memory_safe(file_path, strip_av_media=pptx_strip_av_media) as (safe_path, av_meta):
            prs = Presentation(str(safe_path))
            slide_w = float(prs.slide_width or 9144000)
            all_slides = list(prs.slides)
            total_slides = len(all_slides)
            limit = min(total_slides, max_pages) if max_pages else total_slides
            truncated = limit < total_slides
            target_slides = all_slides[:limit]

            hash_pages: Counter[str] = Counter()
            for sl in target_slides:
                seen_s: set[str] = set()
                for sp in _iter_ppt_shapes(sl.shapes):
                    if sp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                        try:
                            blob = sp.image.blob
                            h = hashlib.sha256(blob).hexdigest()[:16]
                            del blob
                            if h not in seen_s:
                                seen_s.add(h)
                                hash_pages[h] += 1
                        except Exception:
                            continue
            repeated_logos = {h for h, cnt in hash_pages.items() if cnt >= 3}

            pages: list[ParsedPage] = []
            md_lines: list[str] = [f"# {file_path.stem}", ""]
            stats: dict[str, Any] = {
                "total_slides": total_slides,
                "slides_scanned": len(target_slides),
                "visible_slides": 0,
                "hidden_skipped": 0,
                "end_slides_skipped": 0,
                "truncated_by_max_pages": truncated,
                "av_media_stripped_count": av_meta["av_media_stripped_count"],
                "av_media_stripped_mb": round(av_meta["av_media_stripped_bytes"] / (1024 * 1024), 2),
                "tables": 0,
                "images": 0,
                "images_vlm": 0,
                "logos_filtered": 0,
                "speaker_notes": 0,
                "asset_dedup_saved": 0,
            }
            c_img = c_tbl = vlm_used = 0

            for idx, slide in enumerate(target_slides, start=1):
                if lease is not None:
                    lease.check_timeout(f"pptx_slide_{idx}")
                if str(slide._element.get("show", "1")) == "0":
                    stats["hidden_skipped"] += 1
                    continue

                slide_title = clean_text(slide.shapes.title.text) if (slide.shapes.title and slide.shapes.title.text) else ""
                text_boxes: list[dict[str, Any]] = []
                slide_tables: list[tuple[str, dict[str, Any]]] = []
                slide_img_entries: list[tuple[Any, bool, int, int]] = []

                for sp in _iter_ppt_shapes(slide.shapes):
                    if sp.has_table:
                        mat = [[clean_text(cell.text or "") for cell in row.cells] for row in sp.table.rows]
                        md_t, t_json = matrix_to_markdown_and_json(mat)
                        if md_t:
                            slide_tables.append((md_t, t_json))
                    elif sp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                        try:
                            blob = sp.image.blob
                            h = hashlib.sha256(blob).hexdigest()[:16]
                            if h in repeated_logos:
                                stats["logos_filtered"] += 1
                                del blob
                                continue
                            with Image.open(io.BytesIO(blob)) as im:
                                w, h_px = im.width, im.height
                            if w < 60 or h_px < 40:
                                stats["logos_filtered"] += 1
                                del blob
                                continue
                            c_img += 1
                            part, is_new = asset_pool.register_image(
                                blob, name_hint=f"slide{idx:02d}_img_{c_img:02d}"
                            )
                            del blob
                            slide_img_entries.append((part, is_new, w, h_px))
                        except Exception:
                            continue
                    elif sp.has_text_frame:
                        txt = clean_text("\n".join(p.text for p in sp.text_frame.paragraphs if p.text.strip()))
                        if not txt or txt == slide_title:
                            continue
                        x0 = round(float(getattr(sp, "left", 0) or 0) / 12700.0, 1)
                        y0 = round(float(getattr(sp, "top", 0) or 0) / 12700.0, 1)
                        w_pt = round(float(getattr(sp, "width", 0) or 0) / 12700.0, 1)
                        h_pt = round(float(getattr(sp, "height", 0) or 0) / 12700.0, 1)
                        text_boxes.append(
                            {"x0": x0, "y0": y0, "x1": round(x0 + w_pt, 1), "y1": round(y0 + h_pt, 1), "text": txt}
                        )

                all_slide_txt = (slide_title + " " + " ".join(b["text"] for b in text_boxes)).strip()
                if END_SLIDE_RE.fullmatch(all_slide_txt) and not slide_tables and not slide_img_entries:
                    stats["end_slides_skipped"] += 1
                    continue

                stats["visible_slides"] += 1
                if not slide_title and text_boxes:
                    top_sorted = sorted(text_boxes, key=lambda b: (b["y0"], b["x0"]))
                    if len(top_sorted[0]["text"]) <= 75 and not _PPT_PROMPT_DIRECTIVE_RE.match(top_sorted[0]["text"]):
                        slide_title = top_sorted[0]["text"]
                        text_boxes.remove(top_sorted[0])
                heading = slide_title or f"Slide {idx}"
                sec_path = f"{file_path.stem} > Slide {idx}: {heading}"
                md_lines.append(self.format_anchor("slide", {"slide_num": idx, "title": heading, "section_path": sec_path}))
                md_lines.extend([f"## Slide {idx}：{heading}", ""])

                pg_blocks: list[ParsedBlock] = [
                    ParsedBlock(
                        block_id=f"s{idx:02d}_heading",
                        block_type="heading",
                        page_num=idx,
                        bbox=[0.0, 0.0, 0.0, 0.0],
                        markdown=f"## Slide {idx}：{heading}",
                        section_path=sec_path,
                        heading_level=2,
                    )
                ]
                slide_w_pt = round(slide_w / 12700.0, 1)
                for t_idx, box in enumerate(_xy_sort_ppt_boxes(text_boxes, slide_w_pt), start=1):
                    txt_safe = box["text"]
                    if any(_PPT_PROMPT_DIRECTIVE_RE.match(ln.strip()) for ln in txt_safe.splitlines()):
                        txt_safe = f"```markdown\n{txt_safe}\n```"
                    blk = ParsedBlock(
                        block_id=f"s{idx:02d}_text_{t_idx:02d}",
                        block_type="text",
                        page_num=idx,
                        bbox=[box["x0"], box["y0"], box["x1"], box["y1"]],
                        markdown=txt_safe,
                        section_path=sec_path,
                    )
                    pg_blocks.append(blk)
                    md_lines.extend([txt_safe, ""])

                for md_t, t_json in slide_tables:
                    c_tbl += 1
                    stats["tables"] += 1
                    blk = ParsedBlock(
                        block_id=f"s{idx:02d}_table_{c_tbl:02d}",
                        block_type="table",
                        page_num=idx,
                        bbox=[0.0, 0.0, 0.0, 0.0],
                        markdown=md_t,
                        section_path=sec_path,
                        metadata={"row_count": t_json["row_count"], "col_count": t_json["col_count"], "table_json": t_json},
                    )
                    pg_blocks.append(blk)
                    md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_t, ""])

                for local_img_i, (part, is_new, w, h_px) in enumerate(slide_img_entries, start=1):
                    stats["images"] += 1
                    if is_new and vlm_describer is not None and vlm_used < max_vlm_calls_per_doc:
                        try:
                            part.vlm_description = vlm_describer(
                                (assets_dir / Path(part.rel_path).name).read_bytes(), sec_path
                            )
                            vlm_used += 1
                            stats["images_vlm"] += 1
                        except Exception:
                            part.vlm_description = ""
                    vlm_desc = part.vlm_description
                    vlm_quote = format_vlm_blockquote("PPT 图表视觉理解", vlm_desc) if vlm_desc else ""
                    md_img = f"![{Path(part.rel_path).name}]({part.rel_path})" + (f"\n\n{vlm_quote}" if vlm_quote else "")
                    blk = ParsedBlock(
                        block_id=f"s{idx:02d}_img_{local_img_i:02d}",
                        block_type="chart",
                        page_num=idx,
                        bbox=[0.0, 0.0, 0.0, 0.0],
                        markdown=md_img,
                        section_path=sec_path,
                        crop_image_path=part.rel_path,
                        asset_uri=part.to_uri(),
                        metadata={"width": w, "height": h_px, "vlm_description": vlm_desc, "asset_dedup_hit": not is_new},
                    )
                    pg_blocks.append(blk)
                    md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_img, ""])

                if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                    note_txt = clean_text(slide.notes_slide.notes_text_frame.text)
                    if note_txt:
                        stats["speaker_notes"] += 1
                        blk = ParsedBlock(
                            block_id=f"s{idx:02d}_notes",
                            block_type="notes",
                            page_num=idx,
                            bbox=[0.0, 0.0, 0.0, 0.0],
                            markdown=f"> **[演讲者备注]**：{note_txt}",
                            section_path=sec_path,
                        )
                        pg_blocks.append(blk)
                        md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), blk.markdown, ""])

                pages.append(ParsedPage(page_num=idx, unit_title=heading, blocks=pg_blocks))

        quality_issues: list[str] = []
        if truncated:
            quality_issues.append(f"truncated_by_max_pages:{limit}/{total_slides}")

        stats["asset_dedup_saved"] = asset_pool.dedup_hits
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()
        elapsed = time.perf_counter() - t0
        fm = self.build_frontmatter(
            source_path=file_path,
            rel_src=rel_src,
            body_text=body,
            stats=stats,
            elapsed_seconds=elapsed,
            assets_rel_prefix=assets_rel_prefix if asset_pool.parts else None,
            extra={"asset_dedup_saved": asset_pool.dedup_hits},
        )
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)
        return ParsedDocumentResult(
            doc_id=fm["doc_id"],
            source_path=rel_src,
            doc_type=self.doc_type,
            output_md_path=str(out_md_path.relative_to(output_root)),
            content_list_path=cl_rel,
            assets_dir=f"{self.doc_type}/{assets_rel_prefix}" if asset_pool.parts else "",
            total_units=stats["visible_slides"],
            elapsed_seconds=round(elapsed, 3),
            governance_status="ok",
            frontmatter=fm,
            asset_dedup_saved=asset_pool.dedup_hits,
            pages=pages,
            stats=stats,
            quality_issues=quality_issues,
        )


# ==============================================================================
# 3. Excel (.xlsx) 合并展开 + 双视图（GFM 总表 + 分组语义卡片）解析器 v3.0
# ==============================================================================


def _fmt_excel_val(val: Any) -> str:  # 将 Excel 单元格原始 Python 值规范化为干净文本
    """将 Excel 单元格原始值清洗为规范文本（统一日期格式与整数浮点尾巴）。"""  # 函数文档字符串
    if val is None:  # 空单元格
        return ""  # 返回空串
    if isinstance(val, dt.datetime):  # 日期时间对象
        return val.strftime("%Y-%m-%d") if (val.hour == 0 and val.minute == 0) else val.strftime("%Y-%m-%d %H:%M")  # 规整格式
    if isinstance(val, dt.date):  # 纯日期对象
        return val.strftime("%Y-%m-%d")  # YYYY-MM-DD
    if isinstance(val, float) and val.is_integer():  # 去除整值浮点的 .0
        return str(int(val))  # 整数文本
    return clean_text(str(val))  # 常规清洗


def _expand_xlsx_sheet(ws: Any) -> tuple[list[list[str]], int]:  # 提取单个工作表并完整展开合并单元格
    """提取单个工作表并完整向下/向右展开全部合并单元格，自动裁除尾部空行与全空列。"""  # 函数文档字符串
    max_r, max_c = ws.max_row or 0, ws.max_column or 0  # 有效维度
    if max_r == 0 or max_c == 0:  # 空 Sheet
        return [], 0  # 返回空
    grid = [[_fmt_excel_val(ws.cell(r, c).value) for c in range(1, max_c + 1)] for r in range(1, max_r + 1)]  # 全网格读取
    expanded_cnt = 0  # 展开计数
    for rng in ws.merged_cells.ranges:  # 遍历全部合并区域
        r1, c1, r2, c2 = rng.min_row - 1, rng.min_col - 1, min(rng.max_row - 1, max_r - 1), min(rng.max_col - 1, max_c - 1)  # 0-based 坐标
        top_val = grid[r1][c1]  # 左上角主值
        if top_val:  # 主值非空广播回填
            for rr in range(r1, r2 + 1):  # 纵向遍历
                for cc in range(c1, c2 + 1):  # 横向遍历
                    if not grid[rr][cc]:  # 填充空白子格
                        grid[rr][cc] = top_val  # 回填主值
            expanded_cnt += 1  # 展开数 +1
    while grid and not any(grid[-1]):  # 裁除底部全空行
        grid.pop()  # 弹出空行
    if not grid:  # 全空返回
        return [], expanded_cnt  # 返回空矩阵
    non_empty_cols = [c for c in range(len(grid[0])) if any(row[c] for row in grid)]  # 有效列索引
    if not non_empty_cols:  # 无有效列
        return [], expanded_cnt  # 返回空
    c_min, c_max = non_empty_cols[0], non_empty_cols[-1]  # 裁除左右空白边列
    trimmed = [row[c_min : c_max + 1] for row in grid if any(row[c_min : c_max + 1])]  # 裁剪有效矩形区
    return trimmed, expanded_cnt  # 返回紧凑矩阵与展开计数


class XLSXDocumentParser(BaseDocumentParser):  # Excel (.xlsx) 双视图结构化解析器 v3.0
    """Excel (.xlsx) 双视图治理引擎 v3.0（合并单元格展开 + GFM 总表与主键语义卡片 + 原子双轨落盘）。"""  # 类文档字符串

    doc_type = "xlsx"  # 源格式标识
    parser_name = "xlsx_dual_view_parser_v3.0"  # 引擎版本号

    def parse(  # Excel 解析主入口
        self,  # 当前解析器实例
        file_path: Path,  # 待解析 .xlsx 路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        **kwargs: Any,  # 扩展参数
    ) -> ParsedDocumentResult:  # 返回交付对象
        """解析全部 Sheet，双视图收敛为同构 Markdown 与 content_list.json。"""  # 方法文档字符串
        if openpyxl is None:
            require_dependency("openpyxl", "openpyxl", feature="XLSX 多 Sheet 双视图解析")
        t0 = time.perf_counter()
        out_md_path, _, _, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)
        wb = openpyxl.load_workbook(str(file_path), data_only=True)

        pages: list[ParsedPage] = []  # 工作表逻辑页列表
        md_lines: list[str] = [f"# {file_path.stem}", ""]  # 一级标题
        stats = {"sheets": len(wb.sheetnames), "tables": 0, "merged_cells_expanded": 0, "semantic_cards": 0, "narrative_sheets": 0}  # 统计指标

        for s_idx, sheet_name in enumerate(wb.sheetnames, start=1):  # 逐 Sheet 解析
            ws = wb[sheet_name]  # 获取工作表
            grid, expanded_cnt = _expand_xlsx_sheet(ws)  # 展开合并单元格并去空边
            stats["merged_cells_expanded"] += expanded_cnt  # 累计展开数
            if not grid:  # 空表跳过
                continue  # 下一 Sheet
            sec_base = f"{file_path.stem} > Sheet {s_idx}: {sheet_name}"  # 章节面包屑
            md_lines.append(self.format_anchor("sheet", {"sheet_index": s_idx, "sheet_name": sheet_name}))  # Sheet 锚点
            md_lines.extend([f"## Sheet {s_idx}：{sheet_name}", ""])  # 二级 Sheet 标题
            pg_blocks: list[ParsedBlock] = []  # 当前 Sheet 内容块列表

            banner = ""  # 探测首行整行合并 Banner 总标题
            if len(grid[0]) >= 3 and len({c for c in grid[0] if c}) == 1:  # 首行全格同值
                banner = next(c for c in grid[0] if c)  # 提取 Banner
                md_lines.extend([f"> **工作表总标题（Banner）**：{banner}", ""])  # 输出 Banner 引用
                grid = grid[1:]  # 剥离 Banner 使下一行成为表头
            if not grid:  # 无剩余数据跳过
                continue  # 下一 Sheet

            is_narrative = len(grid[0]) <= 2 or (sum(1 for r in grid if len({c for c in r if c}) <= 2) / len(grid) >= 0.80)  # 判定说明型 Sheet
            if is_narrative:  # 说明/配置键值型 Sheet
                stats["narrative_sheets"] += 1  # 统计 +1
                kv_lines = []  # 键值对列表
                for row in grid:  # 逐行保序去重
                    uniq = list(dict.fromkeys(c for c in row if c))  # 去重非空值
                    if len(uniq) == 2:  # 双值渲染为键值对
                        kv_lines.append(f"- **{uniq[0]}**：{uniq[1]}")  # 键值项
                    elif len(uniq) == 1:  # 单值渲染为普通列表项
                        kv_lines.append(f"- {uniq[0]}")  # 单项
                md_kv = "\n".join(kv_lines)  # 拼装列表
                blk = ParsedBlock(block_id=f"xlsx_s{s_idx}_narrative", block_type="list", page_num=s_idx, bbox=[0, 0, 0, 0], markdown=md_kv, section_path=sec_base, metadata={"sheet_mode": "narrative_kv"})  # 构造说明块
                pg_blocks.append(blk)  # 加入页块
                md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_kv, ""])  # 输出
                pages.append(ParsedPage(page_num=s_idx, unit_title=sheet_name, blocks=pg_blocks))  # 登记 Sheet 页
                continue  # 下一 Sheet

            md_tbl, tbl_json = matrix_to_markdown_and_json(grid)  # 视图一：完整 GFM 总表 + table_json
            stats["tables"] += 1  # 表格统计 +1
            tbl_blk = ParsedBlock(block_id=f"xlsx_s{s_idx}_table", block_type="table", page_num=s_idx, bbox=[0, 0, 0, 0], markdown=md_tbl, section_path=f"{sec_base} > 完整结构化总表", metadata={"sheet_name": sheet_name, "banner": banner, "table_json": tbl_json})  # 构造总表块
            pg_blocks.append(tbl_blk)  # 入页列表
            md_lines.extend(["### 完整结构化总表", self.format_anchor("block", tbl_blk.to_anchor_dict()), md_tbl, ""])  # 输出总表

            headers = tbl_json["headers"]  # 视图二：按逻辑主键分组的高召回语义卡片
            group_idx = next((i for i, h in enumerate(headers) if any(k in h.lower() for k in GROUP_COL_HINTS)), 0)  # 选定分组主键列
            groups: OrderedDict[str, list[dict[str, str]]] = OrderedDict()  # 保序分组
            group_col = headers[group_idx]  # 主键列名
            for row_dict in tbl_json["rows"]:  # 归集明细行
                g_key = row_dict.get(group_col, "未分组") or "未分组"  # 主键值
                groups.setdefault(g_key, []).append(row_dict)  # 追加分组

            md_lines.extend([f"### 按「{group_col}」分组语义摘要卡片", ""])  # 卡片总标题
            for g_i, (g_key, items) in enumerate(groups.items(), start=1):  # 逐组渲染自包含表头卡片
                stats["semantic_cards"] += 1  # 卡片数 +1
                card_lines = [f"#### {group_col}：{g_key}（共 {len(items)} 项）"]  # 组标题
                for item in items:  # 展开每条明细为键值对串
                    kv_str = "；".join(f"{k}={v}" for k, v in item.items() if k != group_col and v)  # 绑定表头防丢失
                    card_lines.append(f"- {kv_str}")  # 追加明细行
                card_md = "\n".join(card_lines)  # 合并卡片
                card_blk = ParsedBlock(block_id=f"xlsx_s{s_idx}_card_{g_i:02d}", block_type="text", page_num=s_idx, bbox=[0, 0, 0, 0], markdown=card_md, section_path=f"{sec_base} > {group_col}: {g_key}", metadata={"view": "semantic_card", "group_col": group_col, "group_key": g_key})  # 构造卡片块
                pg_blocks.append(card_blk)  # 入页列表
                md_lines.extend([self.format_anchor("block", card_blk.to_anchor_dict()), card_md, ""])  # 输出卡片
            pages.append(ParsedPage(page_num=s_idx, unit_title=sheet_name, blocks=pg_blocks))  # 登记逻辑页

        wb.close()  # 关闭工作簿句柄
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()  # 合成正文
        elapsed = time.perf_counter() - t0  # 耗时统计
        fm = self.build_frontmatter(file_path, rel_src, body, stats, elapsed)  # 构建标准 Frontmatter
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 路径
            content_list_path=cl_rel,  # content_list 路径
            assets_dir="",  # 无图
            total_units=stats["sheets"],  # Sheet 总数
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 状态成功
            frontmatter=fm,  # 文档头
            pages=pages,  # 逻辑页列表
            stats=stats,  # 统计
        )


# ==============================================================================
# 4. 旧版二进制 Office (.doc / .ppt / .xls) 自动无头转换解析器（P1，源自 ApeRAG）
# ==============================================================================


class LegacyOfficeParser(BaseDocumentParser):  # 源自 ApeRAG utils.py：通过 LibreOffice soffice 无头转换旧版 Office
    """旧版二进制 Office（.doc/.ppt/.xls）解析器：调用 soffice --headless 转现代 OOXML 后无缝移交原生引擎。"""  # 类文档字符串

    doc_type = "legacy_office"  # 默认格式标识（运行时按具体后缀覆写为 doc/ppt/xls）
    parser_name = "legacy_office_soffice_v3.0"  # 引擎版本号
    _TARGET_MAP = {".doc": ("docx", DOCXDocumentParser), ".ppt": ("pptx", PPTXDocumentParser), ".xls": ("xlsx", XLSXDocumentParser)}  # 转换目标映射表

    def parse(  # 转换并委派现代 Office 解析器，缺失 soffice 时抛出 FallbackError
        self,  # 当前解析器实例
        file_path: Path,  # 旧版 Office 文件路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        **kwargs: Any,  # 透传参数
    ) -> ParsedDocumentResult:  # 返回标准交付对象
        """检测系统 LibreOffice soffice 工具，无头转换后委派现代解析器；不可用时抛出 FallbackError 触发降级链。"""  # 方法文档字符串
        soffice_bin = find_soffice_bin()  # 跨平台探测 LibreOffice 可执行文件（含 macOS App 包路径）
        if not soffice_bin:  # 宿主机未安装 LibreOffice，显式抛出标准降级异常交由回退链处理
            raise make_fallback_error(  # 延续当前语句参数与表达式配置
                f"未检测到 LibreOffice (soffice)，无法转换旧版二进制 Office 文件 {file_path.name}（Linux 可执行 apt-get install -y libreoffice fonts-noto-cjk，macOS 可执行 brew install --cask libreoffice）。",  # 拼接格式化文本或提示内容
                engine=self.parser_name,  # 标记触发异常或降级的引擎名称
                reason="soffice_missing",  # 记录机器可读的降级/失败原因码
            )

        ext = file_path.suffix.lower()  # 读取小写扩展名
        target_ext, parser_cls = self._TARGET_MAP.get(ext, ("docx", DOCXDocumentParser))  # 查找目标现代格式与解析器类
        with tempfile.TemporaryDirectory(prefix="gov_soffice_") as tmp_dir:  # 在隔离临时目录中执行无头格式转换
            tmp_p = Path(tmp_dir)  # 转为 Path
            fc_path = _build_libreoffice_fontconfig(tmp_p)  # 挂载系统与用户中文字体配置
            env = _build_libreoffice_env(fc_path)  # 注入自包含字体配置并强制 UTF-8 Locale
            lo_prof = tmp_p / "lo_prof"  # 隔离 LibreOffice Profile 目录
            cmd = [soffice_bin, "--headless", "--norestore", f"-env:UserInstallation={lo_prof.resolve().as_uri()}", "--convert-to", target_ext, "--outdir", tmp_dir, str(file_path)]  # 构造标准无头转换命令
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False, env=env)  # 执行转换并限制超时 60 秒
            converted = Path(tmp_dir) / f"{file_path.stem}.{target_ext}"  # 定位转换后的现代 OOXML 文件路径
            if proc.returncode != 0 or not converted.exists():  # 转换失败则抛出标准降级异常
                raise make_fallback_error(  # 延续当前语句参数与表达式配置
                    f"soffice 转换 {file_path.name} 失败（code={proc.returncode}）：{proc.stderr.strip()[:200]}",  # 拼接格式化文本或提示内容
                    engine=self.parser_name,  # 标记触发异常或降级的引擎名称
                    reason="soffice_convert_failed",  # 记录机器可读的降级/失败原因码
                )
            sub_parser = parser_cls()  # 实例化对应的现代 OOXML 原生解析器
            res = sub_parser.parse(converted, Path(tmp_dir), output_root, **kwargs)  # 无缝执行深度结构化解析与双轨落盘
            res.source_path = str(file_path.resolve().relative_to(raw_root.resolve())) if raw_root in file_path.parents else file_path.name  # 回填原始旧版源路径
            res.frontmatter["converted_from_legacy"] = ext.lstrip(".")  # 记录历史旧版格式来源
            return res  # 返回转换解析后的同构产物


__all__ = [
    "DOCXDocumentParser",
    "DOCXVisualEscalationParser",
    "LegacyOfficeParser",
    "PPTXDocumentParser",
    "PPTXVisualVLParser",
    "XLSXDocumentParser",
    "find_soffice_bin",
    "probe_docx_visual_complexity",
]
