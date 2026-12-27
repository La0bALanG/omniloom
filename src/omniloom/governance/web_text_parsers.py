"""企业级 Web、标记语言与长尾多格式深度解析引擎 v3.0（P0 + P1 全覆盖）。

融合 ApeRAG + MinerU 核心架构升级：
1. MarkdownNormalizer（P0 全面重构为真 AST 引擎，源自 ApeRAG parse_md.py）：
   - 抛弃脆弱正则，改用 `markdown-it-py` (`MarkdownIt("gfm-like")`) 真 AST 解析 Token 流；
   - 支持自适应反引号代码围栏升级（代码内含 ``` 自动升 ````）、表格内嵌图片 PauseExtraction 保护、
     Setext 标题归一化、内联 Base64 `data:image/...` 自动解包入 MD5 资产池与本地断链审计；
2. HTMLDocumentParser（v3.1 全面重构：三阶段 DOM-to-IR + 全来源多模态 VLM + LLM 正文图文净化门禁）：
   - 阶段 1 抽取 JSON-LD / OpenGraph / Meta / Canonical / H1 完整元信息并自动回填 Frontmatter 的 `doc_date`、作者与来源 URL；
   - 阶段 2 执行防误杀中英文门户噪声 DOM 预剪枝 + 三层正文子树锚定（高置信语义容器 -> Trafilatura 高保真 TEI XML 转 DOM -> 文本密度打分）；
   - 阶段 3 统一高保真 DOM -> 块级 IR 渲染（支持 CMS 伪小标题、多级嵌套列表、合并表、自适应围栏代码、行内格式与 Base64/本地相对/SSRF 防护外链全来源多模态图片 + VLM）；
   - 阶段 4 接入零幻觉 `llm_prune_html_main_content` 语言模型正文图文净化门禁，按块索引剔除非正文广告/推荐流/二维码/落款并自动删盘清理孤儿图片，最后重构唯一 H1 + 零跳级标题树双轨落盘；
3. XMLDocumentParser（P0 升级）：命名空间剥离 + 树形层级 + 重复同构节点自动表格化 + 原子双轨输出；
4. CSVTSVDocumentParser（P1 新增）：`chardet` 自动编码嗅探（无缝支持 GBK/GB18030/UTF-8-SIG）+ `csv.Sniffer` 分隔符探测 +
   小表全量 GFM/JSON 双轨输出 + 超大表 Schema 摘要与统计卡片防上下文爆炸；
5. EPUBDocumentParser（P1 新增）：解析 `META-INF/container.xml` -> OPF `spine` 正确阅读顺序 + Zip-Slip 安全校验 + 按章收敛；
6. ImageDocumentParser（P1 新增，源自 ApeRAG image_parser.py）：独立图片（PNG/JPG/WEBP）透明通道安全转白底 RGB + MD5 资产池 + VLM/OCR 直接转同构 Markdown；
7. MarkItDownFallbackParser（P1 新增，源自 ApeRAG markitdown_parser.py）：面向 RTF/未知长尾格式的通用保底解析器。
"""

from __future__ import annotations  # 启用延迟类型注解解析

import base64  # 解码 HTML 内联 Base64 图像字节
import csv  # 解析 CSV / TSV 结构化纯文本表格
import io  # 将解码后的 CSV 文本包装为内存流供 csv.reader 读取
import ipaddress  # 校验远程图片目标 IP，落实 SSRF 防护禁止访问私网与回环地址
import json  # 解析网页 JSON-LD 结构化元数据
import re  # 正则清洗与模式匹配
import socket  # 解析域名 IP 用于远程图片抓取前的 SSRF 安全核验
import time  # 统计单文档解析耗时
import urllib.parse  # 解析相对链接、协议相对 URL 与 Referer 站点来源
import xml.etree.ElementTree as ET  # 标准库安全解析 XML、Trafilatura TEI XML 与 EPUB OPF 清单
import zipfile  # 解析 EPUB 标准 ZIP 容器
from collections.abc import Callable
from pathlib import Path  # 统一跨平台路径管理
from typing import Any  # 严格类型标注

import httpx
from markdown_it import MarkdownIt

from .base_parser import BaseDocumentParser
from .extensions import slice_tall_image
from .file_detector import safe_resolve_under
from .models import ParsedBlock, ParsedDocumentResult, ParsedPage, make_fallback_error
from .postprocessor import ResilientLLMPostprocessor, llm_prune_html_main_content
from .text_utils import (
    clean_text,
    extract_data_uris_to_pool,
    format_vlm_blockquote,
    matrix_to_markdown_and_json,
    normalize_kangxi_radicals,
    normalize_markdown_math,
    require_dependency,
)

# 可选扩展依赖按需导入（缺失时在调用对应解析器时抛出 OptionalDependencyError）
try:
    import chardet
except ImportError:  # pragma: no cover
    chardet = None  # type: ignore[assignment]

try:
    import trafilatura
except ImportError:  # pragma: no cover
    trafilatura = None  # type: ignore[assignment]

try:
    from bs4 import BeautifulSoup, Comment, NavigableString, Tag
except ImportError:  # pragma: no cover
    BeautifulSoup = None  # type: ignore[assignment]
    Comment = None  # type: ignore[assignment]
    NavigableString = None  # type: ignore[assignment]
    Tag = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")  # 匹配 Markdown 图片引用语法
NOISE_HTML_TAGS = (  # 非正文噪声标签集合（注意 <header> 需结合是否在正文内单独判断防误杀）
    "script", "style", "noscript", "nav", "footer", "aside", "iframe",  # 脚本样式导航侧栏
    "svg", "form", "button", "input", "select", "textarea", "template", "dialog", "canvas",  # 表单交互与画布模板
)
HTML_NOISE_ATTR_RE = re.compile(  # 中英文门户与技术站点高频噪声容器 class/id 匹配正则
    r"(?:^|[\s_-])("  # 延续拼接模式串或提示文本
    r"vip[-_]?class|app[-_]?viplive|wxfollow|appendqr|qr[-_]?code|qrcode|erweima|kaihu[-_]?qr|finance[-_]?app|"  # 延续拼接模式串或提示文本
    r"hqimg[-_]?related|hot[-_]?news|hot[-_]?list|recommend|related[-_]?|guess[-_]?like|extend[-_]?read|"  # 延续拼接模式串或提示文本
    r"comment|reply[-_]?list|share[-_]?bar|share[-_]?box|toolbar|tool[-_]?bar|breadcrumb|crumb|"  # 延续拼接模式串或提示文本
    r"sidebar|side[-_]?bar|banner[-_]?ad|ad[-_]?box|ad[-_]?wrap|ad[-_]?slot|promo|cookie|popup|modal|"  # 延续拼接模式串或提示文本
    r"login[-_]?|signup|register|footer|navbar|nav[-_]?bar|top[-_]?bar|pagination|pager|prev[-_]?next|"  # 延续拼接模式串或提示文本
    r"copyright|disclaimer|author[-_]?card|feed[-_]?list|rank[-_]?list|article[-_]?bottom|art[-_]?bottom|"  # 延续拼接模式串或提示文本
    r"bottom[-_]?ad|sina[-_]?ad|ent[-_]?ad|show[-_]?author|article[-_]?editor|statement|feedback"  # 延续拼接模式串或提示文本
    r")(?:$|[\s_-])",  # 延续拼接模式串或提示文本
    re.I,  # 正则忽略大小写或多行标志
)
HTML_MAIN_SELECTORS = (  # 高置信度语义正文容器与主流中英文站点选择器（按精准度降序）
    "#artibody",  # 新浪财经/新浪新闻正文容器
    "#js_content",  # 微信公众号文章正文容器
    ".rich_media_content",  # 微信公众号文章正文容器（class）
    ".markdown-body",  # GitHub / 技术文档站点正文容器
    "#article_content",  # CSDN / 门户技术博客正文容器
    "#cnblogs_post_body",  # 博客园文章正文容器
    "[itemprop='articleBody']",  # Schema.org 标准正文属性
    ".article-content",  # 通用门户正文 class
    ".article-body",  # 通用文章正文 class
    ".post-content",  # 通用技术博客正文 class
    ".entry-content",  # WordPress / 资讯站正文 class
    ".detail-content",  # 资讯详情页正文 class
    ".news-content",  # 新闻正文 class
    ".doc-content",  # 知识库/文档中心正文 class
    "article",  # HTML5 标准语义文章标签
    "main",  # HTML5 标准主内容区域标签
)
HTML_IMG_NOISE_HINT_RE = re.compile(  # 明显为追踪像素、图标、头像、二维码或横幅广告的图片路径/属性提示词
    r"(?:spacer|1x1|blank|transparent|pixel|avatar|favicon|emoji|smiley|loading|spinner|"  # 延续拼接模式串或提示文本
    r"qrcode|qr[-_]?code|erweima|wx[-_]?qr|app[-_]?download|banner[-_]?ad|ad[-_]?img|btn[-_]?icon)",  # 延续拼接模式串或提示文本
    re.I,  # 正则忽略大小写或多行标志
)
HTML_TITLE_SUFFIX_RE = re.compile(  # 剥离网页 <title> 尾部常见 SEO 站点名后缀（如 _新浪财经_新浪网 / - 知乎）
    r"\s*(?:[_|｜—–·-]\s*[^_|｜—–·-]{1,20}){1,3}\s*$"  # 延续拼接模式串或提示文本
)
HTML_META_LINE_PREFIX_RE = re.compile(  # 识别不应被误判为正文章节小标题的元信息/落款/导流短行
    r"^(?:来源|作者|记者|编辑|责任编辑|实习生|责编|校对|审校|发布时间|时间|原标题|原载|注|图|图注|提示|声明|免责声明|版权声明|风险提示|海量资讯|扫码|点击|关注|推荐阅读|相关阅读|延伸阅读|上一篇|下一篇)\s*[：:｜|]?",  # 延续拼接模式串或提示文本
    re.I,  # 正则忽略大小写或多行标志
)
HTML_REMOTE_IMG_HEADERS = {  # 拉取网页外链图片时使用的标准桌面浏览器请求头
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",  # 通用现代桌面浏览器 UA
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",  # 声明接受常见图片格式
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",  # 语言偏好
}


def _adaptive_code_fence(code_text: str, lang: str = "") -> str:  # 源自 ApeRAG _to_code_content：自适应反引号围栏升级防嵌套破坏
    """计算安全代码围栏：若代码内部已包含 N 个连续反引号，外层围栏自动升级为 max(3, N+1) 个反引号。"""  # 函数文档字符串：彻底杜绝嵌套代码围栏配平失败
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", code_text)), default=0)  # 扫描代码内最长连续反引号串
    fence = "`" * max(3, max_ticks + 1)  # 围栏长度至少比内部最长反引号多 1 个
    return f"{fence}{lang}\n{code_text.rstrip()}\n{fence}"  # 返回绝对不会与内部冲突的规范代码块


def _decode_bytes_smart(raw_bytes: bytes) -> tuple[str, str]:  # 结合 BOM 与 chardet 自动嗅探最佳文本编码（完美兼容 GBK / UTF-8-SIG）
    """按 UTF-8-SIG -> UTF-8 -> chardet 嗅探（优先 GB18030）顺序无损解码任意中文企业 CSV/HTML/XML 字节流。"""  # 函数文档字符串
    if raw_bytes.startswith(b"\xef\xbb\xbf"):  # 显式 UTF-8 BOM 头
        return raw_bytes.decode("utf-8-sig", errors="replace"), "utf-8-sig"  # 剥离 BOM 解码
    try:  # 优先尝试严格 UTF-8 解码
        return raw_bytes.decode("utf-8"), "utf-8"  # 标准 UTF-8 成功
    except UnicodeDecodeError:  # 遇到非 UTF-8（典型 Windows Excel 导出的 GBK/GB18030 CSV）
        if chardet is not None:
            det = chardet.detect(raw_bytes[:65536])
            enc = (det.get("encoding") or "gb18030").lower()
        else:
            enc = "gb18030"
        if enc in ("gb2312", "gbk"):  # 统一升级为超集 gb18030 防生僻字报错
            enc = "gb18030"  # 升级为超集编码
        try:  # 按嗅探结果解码
            return raw_bytes.decode(enc, errors="replace"), enc  # 返回解码文本与编码名
        except LookupError:  # 未知编码名时兜底
            return raw_bytes.decode("utf-8", errors="replace"), "utf-8-fallback"  # 安全兜底


# ==============================================================================
# 1. Markdown (.md) 真 AST 标准化与增强解析器（源自 ApeRAG markdown-it-py 架构）
# ==============================================================================


class MarkdownNormalizer(BaseDocumentParser):  # 基于 markdown-it-py 真 AST 的 Markdown 标准化治理器 v3.0
    """原生 Markdown 真 AST 标准化器 v3.0（自适应反引号围栏 + Base64 解包 + 表格 PauseExtraction + 双轨落盘）。"""  # 类文档字符串

    doc_type = "md"  # 源格式标识
    parser_name = "md_ast_normalizer_v3.0"  # 引擎版本号

    def parse(  # 执行真 AST 级 Markdown 清洗、Base64 图片解包与结构化提取
        self,  # 当前解析器实例
        file_path: Path,  # 待治理 .md 文件路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        **kwargs: Any,  # 扩展参数
    ) -> ParsedDocumentResult:  # 返回标准交付对象
        """基于 markdown-it-py 解析 GFM Token 流，输出同构 Markdown + content_list.json。"""  # 方法文档字符串
        t0 = time.perf_counter()  # 计时起点
        out_md_path, assets_dir, assets_rel_prefix, rel_src = self.resolve_output_paths(  # 规划输出路径
            file_path, raw_root, output_root, create_assets_dir=False  # 有 Base64 内嵌图时才按需建目录
        )
        asset_pool = self.create_asset_pool(assets_dir, assets_rel_prefix)  # 创建 MD5 资产池承接解包后的 Base64 图片
        raw_text, detected_enc = _decode_bytes_smart(file_path.read_bytes())  # 智能编码解码
        stripped = re.sub(r"^---\r?\n.*?\r?\n---\r?\n+", "", raw_text, count=1, flags=re.DOTALL)  # 剥离旧版 Frontmatter 统一重写
        body_raw = normalize_kangxi_radicals(stripped).replace("\r\n", "\n").strip()  # 康熙部首/连字规整

        # 先将文内内联 data:image/...;base64,... 解包转存至 MD5 内容寻址资产池，彻底消除 Base64 撑爆切片上下文！
        body_raw, unpacked_b64 = extract_data_uris_to_pool(body_raw, asset_pool, name_prefix="md_b64")  # 延续当前语句参数与表达式配置

        stats: dict[str, Any] = {  # 统计指标字典
            "headings": 0,  # 标题数
            "code_blocks": 0,  # 代码块数
            "fences_upgraded": 0,  # 触发自适应围栏升级（``` -> ````）的次数
            "tables": 0,  # 表格数
            "base64_images_unpacked": unpacked_b64,  # 剥离解包的内联 Base64 图片数
            "missing_images": 0,  # 本地断链图片数
            "asset_dedup_saved": 0,  # MD5 去重节省数
            "char_count": len(body_raw),  # 正文字符数
        }

        if len(body_raw) < 20:  # 空文件或极短截断脏文件直接门禁拦截
            elapsed = time.perf_counter() - t0  # 拦截耗时
            fm = self.build_frontmatter(file_path, rel_src, body_raw, stats, elapsed, governance_status="skipped_empty")  # 审计头部
            return ParsedDocumentResult(  # 返回拦截结果不落盘
                doc_id=fm["doc_id"],  # 文档 ID
                source_path=rel_src,  # 相对源路径
                doc_type=self.doc_type,  # 格式
                output_md_path="",  # 未落盘
                assets_dir="",  # 无资产
                total_units=0,  # 0 单元
                elapsed_seconds=round(elapsed, 3),  # 耗时
                governance_status="skipped_empty",  # 门禁跳过状态
                frontmatter=fm,  # 审计头
                stats=stats,  # 统计
                quality_issues=["empty_or_truncated_source_blocked"],  # 拦截原因
            )

        # 使用 markdown-it-py（CommonMark + GFM 表格与删除线，零 linkify-it-py 额外依赖）构建真 AST Token 序列！
        md_parser = MarkdownIt("commonmark").enable(["table", "strikethrough"])  # 启用 GFM 表格与删除线扩展，彻底取代脆弱的逐行正则状态机
        tokens = md_parser.parse(body_raw)  # 解析全文为精确 Token 列表

        out_lines: list[str] = []  # 标准化输出行列表
        blocks: list[ParsedBlock] = []  # 结构化 IR 内容块列表
        section_stack: list[tuple[int, str]] = [(1, file_path.stem)]  # 章节面包屑栈
        issues: list[str] = []  # 断链等质量审计告警
        c_tbl = c_code = c_blk = 0  # 递增编号
        idx = 0  # Token 扫描游标

        while idx < len(tokens):  # 按 AST 结构顺序消费 Token 流
            tok = tokens[idx]  # 当前 Token
            t_type = tok.type  # Token 类型

            if t_type == "heading_open":  # 标题节点（同时天然支持 ATX # 与 Setext ===/--- 下划线标题归一化！）
                lvl = min(6, max(1, int(tok.tag[1])))  # 从 h1..h6 提取整数层级
                title_txt = clean_text(tokens[idx + 1].content) if (idx + 1 < len(tokens)) else ""  # 提取 inline 标题文本
                if title_txt:  # 有效标题
                    while section_stack and section_stack[-1][0] >= lvl:  # 维护严格层级栈
                        section_stack.pop()  # 退栈
                    section_stack.append((lvl, title_txt))  # 压栈
                    cur_sec = " > ".join(x[1] for x in section_stack)  # 更新面包屑
                    stats["headings"] += 1  # 标题数 +1
                    h_blk = ParsedBlock(block_id=f"md_heading_{stats['headings']:03d}", block_type="heading", page_num=1, bbox=[0, 0, 0, 0], markdown=f"{'#' * lvl} {title_txt}", section_path=cur_sec, heading_level=lvl)  # 标题块
                    blocks.append(h_blk)  # 登记 IR
                    out_lines.append(self.format_anchor("section", {"level": lvl, "title": title_txt, "section_path": cur_sec}))  # 章节锚点
                    out_lines.extend([h_blk.markdown, ""])  # 输出标准 ATX 标题
                idx += 3  # 跳过 heading_open + inline + heading_close
                continue  # 继续下一 AST 节点

            if t_type in ("fence", "code_block"):  # 代码块节点（自动执行 ApeRAG 自适应反引号围栏升级！）
                lang = (tok.info or "").strip().split()[0] if tok.info else "text"  # 提取语言标识
                code_body = tok.content.rstrip("\n")  # 完整保留内部缩进与 $ / # 字符
                md_code = _adaptive_code_fence(code_body, lang)  # 自适应升级反引号围栏防内部 ``` 冲突
                if md_code.startswith("````"):  # 记录发生了围栏自适应升级
                    stats["fences_upgraded"] += 1  # 升级计数 +1
                c_code += 1  # 代码块编号 +1
                stats["code_blocks"] += 1  # 代码块统计 +1
                cur_sec = " > ".join(x[1] for x in section_stack)  # 面包屑
                blk = ParsedBlock(block_id=f"md_code_{c_code:03d}", block_type="code", page_num=1, bbox=[0, 0, 0, 0], markdown=md_code, section_path=cur_sec, metadata={"code_lang": lang})  # 构造代码块
                blocks.append(blk)  # 登记 IR
                out_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_code, ""])  # 输出锚点与代码
                idx += 1  # 消费单个代码 Token
                continue  # 下一节点

            if t_type == "table_open":  # GFM 表格节点（内置 ApeRAG PauseExtraction 保护：表内图片不打散列结构！）
                matrix: list[list[str]] = []  # 收集表格二维矩阵
                cur_row: list[str] = []  # 当前行单元格列表
                idx += 1  # 进入 table_open 内部
                while idx < len(tokens) and tokens[idx].type != "table_close":  # 遍历表内全部行列 Token
                    sub = tokens[idx]  # 子 Token
                    if sub.type == "tr_open":  # 新行开始
                        cur_row = []  # 重置当前行
                    elif sub.type in ("th_open", "td_open"):  # 单元格开始（读取紧随的 inline 内容，表内图片保原位不拆块）
                        cell_content = tokens[idx + 1].content if (idx + 1 < len(tokens) and tokens[idx + 1].type == "inline") else ""  # 提取单元格内容
                        cur_row.append(clean_text(cell_content))  # 清洗单元格文本
                    elif sub.type == "tr_close":  # 行结束
                        if cur_row:  # 非空行入矩阵
                            matrix.append(cur_row)  # 追加行
                    idx += 1  # 推进表内游标
                md_t, t_json = matrix_to_markdown_and_json(matrix)  # 双轨生成标准 GFM + table_json
                if t_json["col_count"] >= 2:  # 有效表格登记块与锚点
                    c_tbl += 1  # 表编号 +1
                    stats["tables"] += 1  # 表格数 +1
                    cur_sec = " > ".join(x[1] for x in section_stack)  # 面包屑
                    blk = ParsedBlock(block_id=f"md_table_{c_tbl:03d}", block_type="table", page_num=1, bbox=[0, 0, 0, 0], markdown=md_t, section_path=cur_sec, metadata={"row_count": t_json["row_count"], "col_count": t_json["col_count"], "table_json": t_json})  # 表格块
                    blocks.append(blk)  # 登记 IR
                    out_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_t, ""])  # 输出锚点与表
                idx += 1  # 越过 table_close
                continue  # 下一节点

            if t_type == "blockquote_open":  # 引用块/Callout 节点
                bq_parts: list[str] = []  # 收集引用块文本
                idx += 1  # 进入引用块
                while idx < len(tokens) and tokens[idx].type != "blockquote_close":  # 收集内部 inline
                    if tokens[idx].type == "inline" and tokens[idx].content.strip():  # 有效文本
                        bq_parts.append(normalize_markdown_math(clean_text(tokens[idx].content)))  # 规范化数学公式
                    idx += 1  # 推进
                if bq_parts:  # 渲染引用块
                    out_lines.extend([f"> {' '.join(bq_parts)}", ""])  # 输出 Markdown 引用
                idx += 1  # 越过 blockquote_close
                continue  # 下一节点

            if t_type in ("bullet_list_open", "ordered_list_open"):  # 有序/无序列表节点
                is_ordered = t_type == "ordered_list_open"  # 判断列表类型
                close_t = "ordered_list_close" if is_ordered else "bullet_list_close"  # 配对闭标签
                list_items: list[str] = []  # 列表项集合
                depth = 1  # 处理嵌套列表深度
                idx += 1  # 进入列表
                while idx < len(tokens) and depth > 0:  # 消费完整列表子树
                    sub = tokens[idx]  # 子 Token
                    if sub.type == t_type:  # 同类嵌套加深
                        depth += 1  # 深度 +1
                    elif sub.type == close_t:  # 遇到闭标签
                        depth -= 1  # 深度 -1
                    elif sub.type == "inline" and sub.content.strip():  # 提取列表项文本
                        list_items.append(normalize_markdown_math(clean_text(sub.content)))  # 清洗并规范公式
                    idx += 1  # 推进
                if list_items:  # 渲染标准列表
                    for l_i, it in enumerate(list_items, start=1):  # 逐项输出
                        out_lines.append(f"{l_i}. {it}" if is_ordered else f"- {it}")  # 序号或短横线
                    out_lines.append("")  # 列表后空行
                continue  # 下一节点

            if t_type == "paragraph_open":  # 普通正文段落（含本地图片断链审计与 LaTeX 统一）
                p_txt = tokens[idx + 1].content if (idx + 1 < len(tokens) and tokens[idx + 1].type == "inline") else ""  # 提取段落文本
                for m_img in MD_IMG_RE.finditer(p_txt):  # 审计段落中全部图片引用可达性
                    raw_target = m_img.group(2).strip()  # 提取图片目标路径
                    if not raw_target.startswith(("http://", "https://", "data:", assets_rel_prefix)):  # 仅审计本地原始相对图片路径
                        if not (file_path.parent / raw_target).exists():  # 本地断链告警
                            stats["missing_images"] += 1  # 断链数 +1
                            issues.append(f"missing_local_image:{raw_target}")  # 记录告警
                            out_lines.append(self.format_anchor("block", {"type": "image_ref", "image_status": "missing", "raw_src": raw_target}))  # 植入断链锚点
                norm_p = normalize_markdown_math(clean_text(p_txt))  # 规范化公式与文本
                if norm_p:  # 非空段落入 IR 并输出
                    c_blk += 1  # 段落号 +1
                    cur_sec = " > ".join(x[1] for x in section_stack)  # 面包屑
                    blk = ParsedBlock(block_id=f"md_text_{c_blk:03d}", block_type="text", page_num=1, bbox=[0, 0, 0, 0], markdown=norm_p, section_path=cur_sec)  # 构造正文块
                    blocks.append(blk)  # 登记 IR
                    out_lines.extend([norm_p, ""])  # 输出正文
                idx += 3  # 跳过 paragraph_open + inline + paragraph_close
                continue  # 下一节点

            idx += 1  # 忽略其余辅助 Token（如 hr/html_block 留空推进）

        stats["asset_dedup_saved"] = asset_pool.dedup_hits  # 回填资产去重计数
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()  # 合成规整正文
        elapsed = time.perf_counter() - t0  # 耗时统计
        pages = [ParsedPage(page_num=1, blocks=blocks)]  # 封装逻辑页
        fm = self.build_frontmatter(  # 构建标准 Frontmatter
            source_path=file_path,  # 源文件
            rel_src=rel_src,  # 相对路径
            body_text=body,  # 正文
            stats=stats,  # 统计
            elapsed_seconds=elapsed,  # 耗时
            assets_rel_prefix=assets_rel_prefix if asset_pool.parts else None,  # 资产目录
            extra={"source_encoding": detected_enc, "asset_dedup_saved": asset_pool.dedup_hits},  # 扩展元数据
        )
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 路径
            content_list_path=cl_rel,  # content_list 路径
            assets_dir=f"{self.doc_type}/{assets_rel_prefix}" if asset_pool.parts else "",  # 资产目录
            total_units=1,  # 单单元
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 成功状态
            frontmatter=fm,  # 文档头
            asset_dedup_saved=asset_pool.dedup_hits,  # 去重节省
            pages=pages,  # 逻辑页
            stats=stats,  # 统计
            quality_issues=issues,  # 断链告警
        )


# ==============================================================================
# 2. HTML (.html / .htm) 两阶段正文去噪（trafilatura）+ DOM 合并表展开解析器 v3.0
# ==============================================================================


def _expand_html_table_tag(table_tag: Tag) -> list[list[str]]:  # 将含 colspan/rowspan 的 HTML 表格展开为规整二维矩阵
    """完整展开 HTML <table> 中的 colspan 与 rowspan 跨行跨列合并单元格，输出规整二维矩阵。"""  # 函数文档字符串
    grid: list[list[str]] = []  # 二维结果矩阵
    occupied: dict[tuple[int, int], str] = {}  # 记录上方 rowspan 占用坐标与继承值
    for r_idx, tr in enumerate(table_tag.find_all("tr")):  # 遍历每一行
        row_vals: list[str] = []  # 当前行逻辑单元格
        c_idx = 0  # 列指针
        cells = tr.find_all(["th", "td"], recursive=False) or tr.find_all(["th", "td"])  # 优先直接子格避免嵌套子表干扰
        for cell in cells:  # 遍历物理单元格
            while (r_idx, c_idx) in occupied:  # 先填充被上方 rowspan 占用的列位
                row_vals.append(occupied[(r_idx, c_idx)])  # 回填继承值
                c_idx += 1  # 列指针右移
            txt = clean_text(cell.get_text(" ", strip=True))  # 清洗单元格文本
            colspan = max(1, int(cell.get("colspan", 1) or 1))  # 跨列数
            rowspan = max(1, int(cell.get("rowspan", 1) or 1))  # 跨行数
            for dr in range(rowspan):  # 展开跨行
                for dc in range(colspan):  # 展开跨列
                    if dr == 0:  # 当前行直接落格
                        row_vals.append(txt)  # 填入当前行
                    else:  # 未来行写入继承表
                        occupied[(r_idx + dr, c_idx + dc)] = txt  # 登记占用
            c_idx += colspan  # 推进列指针
        while (r_idx, c_idx) in occupied:  # 补齐行尾 rowspan 遗留列
            row_vals.append(occupied[(r_idx, c_idx)])  # 回填继承值
            c_idx += 1  # 列指针右移
        if any(row_vals):  # 过滤全空行
            grid.append(row_vals)  # 追加有效行
    return grid  # 返回规整二维矩阵


def _normalize_date_str(raw: str) -> str | None:  # 将网页 ISO8601 或中文日期规范化为 YYYY-MM-DD
    """从网页发布时间字符串（ISO8601 / 斜杠 / 中文年月日）中提取标准 YYYY-MM-DD 日期。"""  # 函数文档字符串
    s = clean_text(raw or "")  # 清洗空白与特殊字符
    if not s:  # 空串返回 None
        return None  # 无日期
    m = re.search(r"((?:19|20)\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})", s)  # 匹配常见公历年月日格式
    if not m:  # 未命中日期模式
        return None  # 无日期
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))  # 转换为整数校验边界
    if 1 <= mo <= 12 and 1 <= d <= 31:  # 基本合法日期范围校验
        return f"{y:04d}-{mo:02d}-{d:02d}"  # 返回标准化 ISO 日期
    return None  # 非法日期回退 None


def _strip_html_title_suffix(title: str) -> str:  # 剥离网页 <title> 末尾常见的 SEO 站点名后缀
    """温和剥离网页 <title> 末尾的“_新浪财经_新浪网”“- 博客园”“| 知乎”等站点名后缀，避免污染 H1。"""  # 函数文档字符串
    t = clean_text(title or "")  # 清洗原标题
    if not t:  # 空标题直接返回
        return ""  # 空串
    stripped = HTML_TITLE_SUFFIX_RE.sub("", t).strip()  # 按站点后缀正则剥离
    return stripped if len(stripped) >= 6 else t  # 仅当剩余正文标题足够完整时采用剥离结果


def _extract_html_metadata(soup: BeautifulSoup, file_path: Path) -> dict[str, Any]:  # 阶段 1：抽取 JSON-LD / OpenGraph / Meta / H1 全量元数据
    """按 JSON-LD -> OpenGraph/Meta -> 正文 H1 -> 清洗后 <title> 优先级抽取网页结构化元数据。"""  # 函数文档字符串
    meta: dict[str, Any] = {  # 初始化元数据容器
        "title": "",  # 最终纯净标题
        "author": "",  # 作者或发布机构
        "site_name": "",  # 来源站点名称
        "source_url": "",  # Canonical / OG 原始来源 URL
        "base_url": "",  # 用于补全相对链接与相对图片的基准 URL
        "published_at": "",  # 原始发布时间字符串
        "doc_date": None,  # 标准化 YYYY-MM-DD 发布日期
        "description": "",  # 页面摘要描述
        "keywords": "",  # 页面关键词标签
    }

    # 1A. 优先扫描 <script type="application/ld+json"> 结构化数据
    ld_title = ld_author = ld_pub = ld_url = ld_desc = ld_kw = ld_site = ""  # JSON-LD 候选项
    for sc in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):  # 遍历全部 JSON-LD 脚本块
        raw_js = (sc.string or sc.get_text() or "").strip()  # 读取原始 JSON 文本
        if not raw_js:  # 空块跳过
            continue  # 继续下一块
        try:  # 容错解析 JSON-LD（部分站点存在非标准注释或尾逗号）
            parsed = json.loads(raw_js)  # 解析 JSON
        except Exception:  # 畸形 JSON 静默跳过不阻断主流程
            continue  # 跳过畸形块
        nodes: list[dict[str, Any]] = []  # 展开单对象、列表或 @graph 容器
        if isinstance(parsed, dict):  # 顶层为字典
            if isinstance(parsed.get("@graph"), list):  # 展开 @graph 数组
                nodes.extend(x for x in parsed["@graph"] if isinstance(x, dict))  # 收集图节点
            nodes.append(parsed)  # 同时纳入顶层对象
        elif isinstance(parsed, list):  # 顶层为对象数组
            nodes.extend(x for x in parsed if isinstance(x, dict))  # 收集所有字典节点
        for obj in nodes:  # 查找文章类结构化对象
            otype = obj.get("@type", "")  # 读取 @type 声明
            otype_str = " ".join(otype) if isinstance(otype, list) else str(otype)  # 统一转为字符串
            if not re.search(r"(Article|BlogPosting|WebPage|Report|TechArticle)", otype_str, re.I):  # 过滤非正文元信息节点
                continue  # 跳过组织/面包屑等节点
            if not ld_title and obj.get("headline"):  # 提取新闻/文章标题
                ld_title = clean_text(str(obj["headline"]))  # 保存 headline
            elif not ld_title and obj.get("name"):  # 兜底提取 name
                ld_title = clean_text(str(obj["name"]))  # 保存 name
            if not ld_pub and (obj.get("datePublished") or obj.get("dateCreated")):  # 提取发布时间
                ld_pub = clean_text(str(obj.get("datePublished") or obj.get("dateCreated")))  # 保存发布时间
            if not ld_author and obj.get("author"):  # 提取作者（兼容 str / dict / list）
                au = obj["author"]  # 读取作者节点
                if isinstance(au, str):  # 纯字符串作者
                    ld_author = clean_text(au)  # 保存作者
                elif isinstance(au, dict) and au.get("name"):  # 对象形式作者
                    ld_author = clean_text(str(au["name"]))  # 保存作者名
                elif isinstance(au, list):  # 多作者数组
                    names = [clean_text(str(x.get("name") if isinstance(x, dict) else x)) for x in au]  # 展开作者名列表
                    ld_author = ", ".join(n for n in names if n)  # 逗号拼接
            if not ld_site and isinstance(obj.get("publisher"), dict) and obj["publisher"].get("name"):  # 提取发布机构站点名
                ld_site = clean_text(str(obj["publisher"]["name"]))  # 保存站点名
            if not ld_url:  # 提取规范链接
                mep = obj.get("mainEntityOfPage")  # 读取 mainEntityOfPage
                cand_u = obj.get("url") or (mep.get("@id") if isinstance(mep, dict) else (mep if isinstance(mep, str) else ""))  # 兼容对象与字符串
                if cand_u and str(cand_u).startswith(("http://", "https://")):  # 仅保留绝对 URL
                    ld_url = str(cand_u).strip()  # 保存来源 URL
            if not ld_desc and obj.get("description"):  # 提取摘要
                ld_desc = clean_text(str(obj["description"]))[:260]  # 截断保存摘要
            if not ld_kw and obj.get("keywords"):  # 提取关键词
                kw_val = obj["keywords"]  # 读取关键词字段
                ld_kw = clean_text(", ".join(kw_val) if isinstance(kw_val, list) else str(kw_val))[:200]  # 规整关键词

    # 1B. 扫描 OpenGraph / Twitter / 标准 <meta> 与 <link rel="canonical">
    def _meta_val(*keys: str) -> str:  # 按 property 或 name 顺序检索首个非空 meta content
        for k in keys:  # 逐键查找
            tag = soup.find("meta", attrs={"property": re.compile(f"^{re.escape(k)}$", re.I)}) or soup.find(  # 配置参数 tag
                "meta", attrs={"name": re.compile(f"^{re.escape(k)}$", re.I)}  # 延续拼接模式串或提示文本
            )  # 同时兼容 property 与 name 属性
            if tag and tag.get("content"):  # 命中非空 content
                val = clean_text(str(tag["content"]))  # 清洗内容
                if val:  # 非空即返回
                    return val  # 返回首个有效值
        return ""  # 未找到返回空串

    og_title = _meta_val("og:title", "twitter:title")  # 社交分享标题（通常无站点冗余后缀）
    og_pub = _meta_val("article:published_time", "publishdate", "pubdate", "weibo:article:create_at", "DC.date.issued", "date")  # 发布时间
    og_author = _meta_val("article:author", "author", "mediaid")  # 作者或媒体源
    og_site = _meta_val("og:site_name", "application-name")  # 站点名
    og_url = _meta_val("og:url")  # OpenGraph 规范地址
    og_desc = _meta_val("og:description", "description")[:260]  # 页面描述
    og_kw = _meta_val("keywords")[:200]  # 关键词
    canon_tag = soup.find("link", attrs={"rel": lambda v: bool(v) and ("canonical" in ([x.lower() for x in v] if isinstance(v, list) else str(v).lower()))})  # 规范链接标签
    canon_url = str(canon_tag.get("href", "")).strip() if canon_tag and canon_tag.get("href") else ""  # 提取 canonical href
    base_tag = soup.find("base", href=True)  # 检查显式 <base href> 标签
    base_href = str(base_tag["href"]).strip() if base_tag and base_tag.get("href") else ""  # 提取基准路径

    # 1C. 提取正文主 H1 与清洗后的 <title>
    h1_title = ""  # 候选正文 H1 标题
    for sel in ("h1.main-title", "article h1", "main h1", "#artibody h1", "h1"):  # 优先命中文章主标题 H1
        h1_node = soup.select_one(sel)  # 执行 CSS 选择器查询
        if h1_node:  # 命中 H1 节点
            cand = _clean_heading_text(h1_node)  # 清洗文本并剥离可能附带的锚点符号 #/¶
            if 3 <= len(cand) <= 180:  # 过滤过短品牌 Logo 词或畸形超长容器
                h1_title = cand  # 确认主 H1
                break  # 命中即停
    raw_title = clean_text(soup.title.string) if soup.title and soup.title.string else ""  # 读取原始 <title>
    clean_doc_title = _strip_html_title_suffix(raw_title)  # 剥离站点 SEO 后缀

    # 汇总高置信元数据（优先级：H1 / JSON-LD / OG -> 清洗后 <title> -> 文件名）
    final_title = h1_title or ld_title or _strip_html_title_suffix(og_title) or clean_doc_title or file_path.stem  # 确定唯一纯净 H1 主标题
    final_pub = og_pub or ld_pub  # 合并发布时间
    final_url = canon_url or og_url or ld_url  # 合并规范来源 URL
    if final_url.startswith("//"):  # 协议相对规范链接自动补全 https:
        final_url = f"https:{final_url}"  # 补全协议头
    meta["title"] = final_title  # 写入最终标题
    meta["author"] = og_author or ld_author  # 写入作者
    meta["site_name"] = og_site or ld_site  # 写入站点名
    meta["source_url"] = final_url  # 写入来源 URL
    meta["base_url"] = base_href or final_url  # 确定相对路径解析基准 URL
    meta["published_at"] = final_pub  # 写入原始发布时间
    meta["doc_date"] = _normalize_date_str(final_pub)  # 规范化 YYYY-MM-DD 用于回填 Frontmatter doc_date
    meta["description"] = og_desc or ld_desc  # 写入摘要
    meta["keywords"] = og_kw or ld_kw  # 写入关键词
    return meta  # 返回完整网页元数据字典


def _is_safe_public_http_url(url: str) -> bool:  # SSRF 防护门禁：禁止拉取私网、回环、链路本地与保留 IP 资源
    """校验远程图片 URL 是否为安全的公网 HTTP/HTTPS 地址（内置 DNS 解析与私网/回环 IP 拦截）。"""  # 函数文档字符串
    try:  # 容错解析 URL 与 DNS
        parsed = urllib.parse.urlparse(url)  # 拆解 URL 组件
        if parsed.scheme not in ("http", "https"):  # 严禁 file://、ftp://、gopher:// 等非 HTTP 协议
            return False  # 拒绝非 HTTP 协议
        host = (parsed.hostname or "").strip().lower()  # 提取主机名
        if not host or host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith((".local", ".internal")):  # 显式拦截本机与内网域名
            return False  # 拒绝本机/内网目标
        port = parsed.port or (443 if parsed.scheme == "https" else 80)  # 推断目标端口
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)  # 解析全部关联 IP 地址
        if not infos:  # 无法解析主机名
            return False  # 拒绝访问
        for info in infos:  # 逐一校验解析出的每个 IP 必须均为公网可路由地址
            ip_obj = ipaddress.ip_address(info[4][0])  # 构造 IP 对象
            if (  # 延续当前多行参数或列表项
                ip_obj.is_private  # 延续当前多行参数或列表项
                or ip_obj.is_loopback  # 延续多行布尔条件判断
                or ip_obj.is_link_local  # 延续多行布尔条件判断
                or ip_obj.is_multicast  # 延续多行布尔条件判断
                or ip_obj.is_reserved  # 延续多行布尔条件判断
                or ip_obj.is_unspecified  # 延续多行布尔条件判断
            ):  # 拦截一切私网、回环、元数据服务（169.254.169.254）与保留地址段
                return False  # 触发 SSRF 拦截
        return True  # 全部解析 IP 均为安全公网地址
    except Exception:  # DNS 异常或畸形 URL 一律保守拦截
        return False  # 安全拒绝


def _fetch_remote_image_bytes(  # 带 SSRF 校验、重定向复核、防盗链 Referer 与字节上限的安全远程拉图函数
    url: str,  # 目标图片绝对 HTTP/HTTPS 地址
    referer: str = "",  # 可选站点 Referer 头（解决图床防盗链 403）
    timeout: float = 12.0,  # 单图下载超时上限（秒）
    max_bytes: int = 10 * 1024 * 1024,  # 单图体积上限（默认 10 MB 防内存耗尽）
) -> bytes | None:  # 返回原始图像字节流，失败或被拦截时返回 None
    """安全流式下载单张公网图片：逐跳校验 SSRF，携带合理 Referer，限制最大字节数防止大文件拖垮内存。"""  # 函数文档字符串
    curr_url = url  # 初始化当前请求 URL
    headers = dict(HTML_REMOTE_IMG_HEADERS)  # 复制桌面浏览器默认请求头
    if referer and referer.startswith(("http://", "https://")):  # 若已知来源站点则附带 Origin 级 Referer
        p_ref = urllib.parse.urlparse(referer)  # 解析来源站点
        if p_ref.scheme and p_ref.netloc:  # 仅发送 scheme://host/ 降低隐私暴露
            headers["Referer"] = f"{p_ref.scheme}://{p_ref.netloc}/"  # 注入站点级 Referer
    try:  # 安全发起流式请求
        with httpx.Client(follow_redirects=False, timeout=timeout, headers=headers) as client:  # 禁用自动重定向以便逐跳复核 SSRF
            for _ in range(4):  # 最多允许 3 次安全重定向（共 4 跳）
                if not _is_safe_public_http_url(curr_url):  # 每跳请求前必须通过公网 SSRF 校验
                    return None  # 命中私网拦截立即终止
                with client.stream("GET", curr_url) as resp:  # 流式拉取响应体
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):  # 处理 HTTP 重定向
                        curr_url = urllib.parse.urljoin(curr_url, resp.headers["location"].strip())  # 解析绝对重定向目标
                        continue  # 进入下一跳并复核 SSRF
                    if resp.status_code != 200:  # 非 200 响应放弃
                        return None  # 下载失败
                    ctype = (resp.headers.get("content-type") or "").lower()  # 检查响应 MIME 类型
                    if ctype and not (ctype.startswith("image/") or "octet-stream" in ctype):  # 排除误返 HTML 错误页或 JSON
                        return None  # 非图像响应
                    buf = bytearray()  # 分块累积字节缓冲
                    for chunk in resp.iter_bytes(chunk_size=16384):  # 流式读取 16KB 分块
                        buf.extend(chunk)  # 追加字节
                        if len(buf) > max_bytes:  # 超过单图体积上限立即熔断
                            return None  # 防止内存溢出
                    return bytes(buf) if len(buf) >= 64 else None  # 返回有效图像字节流
    except Exception:  # 超时/断网/TLS 失败时优雅降级不中断网页解析
        return None  # 安全返回 None
    return None  # 超过最大重定向次数时返回 None


def _extract_img_raw_src(img_tag: Tag) -> str:  # 按懒加载属性优先级提取 <img> 真实图片源地址
    """优先提取懒加载属性（data-original/data-src/data-actualsrc），跳过 1x1 占位符与无效空串。"""  # 函数文档字符串
    candidates: list[str] = []  # 收集候选图片地址
    for attr in ("data-original", "data-src", "data-actualsrc", "data-lazy-src", "data-url", "src"):  # 懒加载属性优先于占位 src
        val = img_tag.get(attr)  # 读取属性值
        if isinstance(val, str) and val.strip():  # 非空字符串候选
            candidates.append(val.strip())  # 加入候选队列
    srcset = img_tag.get("srcset")  # 兜底检查响应式 srcset
    if isinstance(srcset, str) and srcset.strip():  # 存在 srcset 声明
        first_part = srcset.split(",")[0].strip().split()[0] if srcset.split(",")[0].strip() else ""  # 取首个 URL
        if first_part:  # 非空即入队
            candidates.append(first_part)  # 追加候选
    for cand in candidates:  # 跳过明显 1x1 空白 GIF 占位与 javascript 伪协议
        low = cand.lower()  # 转小写判断
        if low.startswith(("javascript:", "about:", "#")):  # 过滤非法协议
            continue  # 跳过
        if low.startswith("data:image/gif;base64,r0lgod") and len(cand) < 120:  # 跳过常见 1x1 透明懒加载占位 GIF
            continue  # 继续找真实图地址
        if low.startswith("data:image/svg+xml"):  # 跳过内联小图标 SVG 占位
            continue  # 跳过矢量图标
        return cand  # 返回首个有效图片地址
    return ""  # 未找到有效源


def _tei_xml_to_html_soup(tei_xml: str) -> Tag | None:  # 将 Trafilatura 高保真 TEI XML 无损转换为标准 HTML DOM 子树
    """将 Trafilatura 输出的 TEI XML 正文（含标题/段落/列表/表格/代码/引用/图片/行内格式）转回标准 HTML Tag，统一接入 DOM->IR 管线。"""  # 函数文档字符串
    if not tei_xml or not tei_xml.strip():  # 空 XML 直接返回 None
        return None  # 无正文
    try:  # 安全解析 TEI XML 树
        root = ET.fromstring(tei_xml)  # 解析 XML 根节点
    except Exception:  # XML 解析失败时返回 None 交由密度打分兜底
        return None  # 安全回退
    main_el = root.find("main") or root  # 定位 <main> 正文容器

    def _esc(txt: str) -> str:  # 转义 HTML 特殊字符防破坏标签结构
        return txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")  # 标准 HTML 实体转义

    def _conv(el: ET.Element) -> str:  # 递归将 TEI 节点转换为标准语义 HTML 片段
        tag = el.tag.lower()  # 小写标签名
        inner = _esc(el.text or "") + "".join(_conv(c) + _esc(c.tail or "") for c in el)  # 递归拼装子节点与 tail 文本
        if tag == "head":  # 标题节点（解析 rend="h1".."h6"）
            rend = (el.attrib.get("rend") or "h2").lower()  # 读取层级提示
            m_h = re.match(r"h([1-6])", rend)  # 匹配标准 h1..h6
            htag = f"h{m_h.group(1)}" if m_h else "h2"  # 默认 H2
            return f"<{htag}>{inner}</{htag}>"  # 输出 HTML 标题
        if tag == "p":  # 正文段落
            return f"<p>{inner}</p>"  # 输出段落
        if tag == "quote":  # 引用块
            return f"<blockquote>{inner}</blockquote>"  # 输出引用
        if tag == "code":  # 代码块或行内代码
            return f"<pre><code>{inner}</code></pre>" if ("\n" in inner or len(inner) > 60) else f"<code>{inner}</code>"  # 区分多行代码块与行内代码
        if tag == "list":  # 有序/无序列表
            ltag = "ol" if (el.attrib.get("rend") or "").lower() == "ol" else "ul"  # 还原列表类型
            return f"<{ltag}>{inner}</{ltag}>"  # 输出列表
        if tag == "item":  # 列表项
            return f"<li>{inner}</li>"  # 输出列表项
        if tag == "table":  # 表格
            return f"<table>{inner}</table>"  # 输出表格
        if tag == "row":  # 表格行
            return f"<tr>{inner}</tr>"  # 输出行
        if tag == "cell":  # 表格单元格（区分表头与数据格）
            ctag = "th" if (el.attrib.get("role") or "").lower() == "head" else "td"  # 还原 th/td
            return f"<{ctag}>{inner}</{ctag}>"  # 输出单元格
        if tag == "graphic":  # 图片节点
            src = _esc(el.attrib.get("src") or "")  # 提取图片源
            alt = _esc(el.attrib.get("alt") or el.attrib.get("title") or "")  # 提取替代文本
            return f'<img src="{src}" alt="{alt}"/>' if src else ""  # 输出标准 <img>
        if tag == "ref":  # 超链接节点
            href = _esc(el.attrib.get("target") or "")  # 提取链接地址
            return f'<a href="{href}">{inner}</a>' if href else inner  # 输出超链接
        if tag == "hi":  # 行内强调格式（加粗/斜体/等宽代码）
            rend = (el.attrib.get("rend") or "").lower()  # 读取样式标识
            if "#b" in rend:  # 加粗
                return f"<strong>{inner}</strong>"  # 输出加粗
            if "#i" in rend:  # 斜体
                return f"<em>{inner}</em>"  # 输出斜体
            if "#t" in rend:  # 行内代码
                return f"<code>{inner}</code>"  # 输出等宽代码
            return inner  # 其余原样展开
        if tag == "lb":  # 强制换行符
            return "<br/>"  # 输出换行标签
        return f"<div>{inner}</div>" if tag in ("main", "div", "body") else inner  # 容器节点保底展开

    html_frag = _conv(main_el)  # 转换整棵正文树
    frag_soup = BeautifulSoup(f"<article>{html_frag}</article>", "lxml")  # 重建为标准 BeautifulSoup DOM
    return frag_soup.find("article")  # 返回标准语义正文根节点


def _prune_html_noise_dom(soup: BeautifulSoup) -> int:  # 阶段 2A：带防误杀护栏的中英文噪声 DOM 预剪枝
    """移除脚本、表单、导航、广告与推荐流等非正文 DOM 节点，并防止误删包裹整篇正文的外层容器。"""  # 函数文档字符串
    removed = 0  # 累计清除噪声节点数
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):  # 先清除 HTML 注释节点
        comment.extract()  # 剥离注释
    for tag in list(soup.find_all(NOISE_HTML_TAGS)):  # 清除明确非正文的脚本/样式/表单/侧栏/页脚标签
        if tag.parent is not None:  # 防止父节点已先被销毁导致重复操作
            tag.decompose()  # 彻底移除子树
            removed += 1  # 计数 +1

    # 对 <header> 精细判断：仅移除正文容器外部或内部不含主标题 <h1> 的页眉导航，绝不误删 <article><header><h1>...</h1></header>
    for hdr in list(soup.find_all("header")):  # 遍历全部 header 标签
        if hdr.parent is None:  # 已随祖先被移除则跳过
            continue  # 跳过
        in_article = hdr.find_parent(["article", "main"]) is not None  # 判断是否处于文章正文容器内部
        if (not in_article) or (not hdr.find("h1")):  # 站级顶部导航或无主标题页眉直接剔除
            hdr.decompose()  # 销毁页眉噪声
            removed += 1  # 计数 +1

    # 识别高置信正文锚点节点用于防误杀保护，避免某些站点外层大容器带 sidebar/has-comments 类名被误删
    protected_nodes: set[int] = set()  # 记录受保护正文容器及其全部祖先节点的内存 ID
    for sel in HTML_MAIN_SELECTORS[:12]:  # 仅对最精确的正文容器及祖先启用保护
        for node in soup.select(sel):  # 查找受保护正文容器
            if len(clean_text(node.get_text(" ", strip=True))) >= 60:  # 确认为有效正文容器
                cur: Tag | None = node  # 自底向上标记祖先链
                while cur is not None and isinstance(cur, Tag):  # 保护容器自身与全部外层祖先
                    protected_nodes.add(id(cur))  # 登记受保护 ID
                    cur = cur.parent if isinstance(cur.parent, Tag) else None  # 上移父节点

    total_body_chars = max(len(clean_text((soup.body or soup).get_text(" ", strip=True))), 1)  # 统计页面基线正文字符总量
    for tag in list(soup.find_all(True)):  # 扫描全部标签属性识别高频中英文广告/推荐/二维码/评论容器
        if tag.parent is None or tag.name in ("html", "body", "main", "article"):  # 绝不删除顶层骨架标签
            continue  # 跳过
        if id(tag) in protected_nodes:  # 命中受保护正文容器或其祖先直接跳过，杜绝误删整页
            continue  # 保护正文容器
        attr_str = " ".join(  # 拼装 id 与 class 字符串统一匹配
            [str(tag.get("id") or "")]  # 延续当前多行参数或列表项
            + ([str(c) for c in tag.get("class", [])] if isinstance(tag.get("class"), list) else [str(tag.get("class") or "")])  # 延续当前多行参数或列表项
        ).strip()  # 延续当前多行参数或列表项
        style_str = str(tag.get("style") or "").lower()  # 检查隐藏样式（display:none / visibility:hidden）
        is_hidden = bool(re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", style_str))  # 隐藏 DOM 节点属于非可见噪声
        if not is_hidden and (not attr_str or not HTML_NOISE_ATTR_RE.search(attr_str)):  # 未命中隐藏或噪声模式
            continue  # 保留节点
        node_chars = len(clean_text(tag.get_text(" ", strip=True)))  # 计算该候选噪声块字符占比
        if (not is_hidden) and node_chars > total_body_chars * 0.55 and node_chars > 300:  # 字符占比超过 55% 时防误杀放弃删除
            continue  # 保守放行，交由后续定位与 LLM 门禁处理
        tag.decompose()  # 销毁确认噪声容器
        removed += 1  # 计数 +1
    return removed  # 返回清除噪声节点总数


def _locate_html_main_subtree(soup: BeautifulSoup, raw_html: str) -> tuple[Tag, str]:  # 阶段 2B：三层混合正文子树精准锚定
    """按“高置信语义正文容器 -> Trafilatura 高保真 XML 转 DOM -> DOM 文本密度打分”三层策略锁定纯正文子树。"""  # 函数文档字符串
    # 层 1：高置信语义容器 / 主流中英文站点正文容器直达（如 #artibody / .rich_media_content / .markdown-body / <article> / <main>）
    for sel in HTML_MAIN_SELECTORS:  # 按选择器精准度从高到低匹配
        cands = soup.select(sel)  # 检索候选节点
        best_cand: Tag | None = None  # 当前选择器下的最优匹配
        best_len = 0  # 最优字符长度
        for node in cands:  # 遍历同选择器匹配项（防止页面含多个小 <article> 推荐卡片）
            txt_len = len(clean_text(node.get_text(" ", strip=True)))  # 统计正文文本长度
            has_rich = bool(node.find(["table", "pre", "img"]))  # 检测是否含表格/代码/图片
            if (txt_len >= 60 or (has_rich and txt_len >= 25)) and txt_len > best_len:  # 达标且内容更完整
                best_cand = node  # 更新最优正文节点
                best_len = txt_len  # 更新长度
        if best_cand is not None:  # 命中高置信语义正文容器
            return best_cand, f"semantic_dom({sel})"  # 返回精确正文子树与路由标识

    # 层 2：无语义容器时，若不含复杂 colspan/rowspan 合并表，用 Trafilatura 高保真 TEI XML 抽取后转回标准 DOM
    has_span_table = bool(soup.find(["td", "th"], attrs={"rowspan": True}) or soup.find(["td", "th"], attrs={"colspan": True}))  # 检查跨行列合并表
    if not has_span_table:  # 非复杂合并表页面走 Trafilatura 高保真 XML 抽取
        for mode_name, kwargs_tr in (  # 先高精度、再高召回两阶段尝试
            ("trafilatura_xml_precision", {"favor_precision": True}),  # 延续当前多行参数或列表项
            ("trafilatura_xml_recall", {"favor_recall": True}),  # 延续当前多行参数或列表项
        ):
            xml_out = trafilatura.extract(  # 保留表格/图片/链接/行内格式输出 TEI XML
                raw_html,  # 延续当前多行参数或列表项
                output_format="xml",  # 配置参数 output_format
                include_tables=True,  # 配置参数 include_tables
                include_images=True,  # 配置参数 include_images
                include_links=True,  # 配置参数 include_links
                include_formatting=True,  # 配置参数 include_formatting
                **kwargs_tr,  # 延续当前多行参数或列表项
            )
            if xml_out and len(xml_out.strip()) >= 80:  # 成功抽取出实质正文
                tei_root = _tei_xml_to_html_soup(xml_out)  # 无损转回标准 HTML DOM
                if tei_root is not None and len(clean_text(tei_root.get_text(" ", strip=True))) >= 40:  # 确认正文有效
                    return tei_root, mode_name  # 返回标准 DOM 子树

    # 层 3：DOM 文本密度打分兜底（专治无语义纯 <div> 嵌套的技术页与合并表页）
    body_root = soup.body or soup  # 定位扫描起点
    best_div: Tag | None = None  # 最高分正文容器
    best_score = 0.0  # 最高密度得分
    for node in body_root.find_all(["div", "section"]):  # 枚举候选区块容器
        txt = clean_text(node.get_text(" ", strip=True))  # 区块总文本
        tlen = len(txt)  # 总字符数
        if tlen < 80:  # 忽略短小碎片块
            continue  # 跳过
        link_chars = sum(len(clean_text(a.get_text(" ", strip=True))) for a in node.find_all("a"))  # 统计超链接文字占比
        link_density = link_chars / max(tlen, 1)  # 链接密度过高通常为目录/推荐流
        if link_density > 0.55:  # 剔除导航列表型容器
            continue  # 跳过
        p_cnt = sum(1 for p in node.find_all("p") if len(clean_text(p.get_text(" ", strip=True))) >= 15)  # 有效正文段数
        tbl_cnt = len(node.find_all("table"))  # 表格数加权
        pre_cnt = len(node.find_all("pre"))  # 代码块加权
        score = (tlen * (1.0 - link_density * 0.6)) + p_cnt * 120.0 + tbl_cnt * 200.0 + pre_cnt * 150.0  # 综合内容密度得分
        if score > best_score:  # 刷新最优正文容器
            best_score = score  # 记录得分
            best_div = node  # 记录节点
    if best_div is not None:  # 命中高密度正文容器
        return best_div, "dom_density_scored"  # 返回密度优选子树
    return body_root, "dom_body_fallback"  # 最末保底返回 body


def _render_inline_markdown(node: Any, base_url: str = "") -> str:  # 高保真行内格式渲染器（保留 code/加粗/斜体/有效超链接）
    """将段落/列表项/引用内部的行内 DOM 节点渲染为洁净 Markdown，保留行内代码、加粗、斜体与有效超链接。"""  # 函数文档字符串
    if isinstance(node, Comment):  # 忽略 HTML 注释
        return ""  # 返回空串
    if isinstance(node, NavigableString):  # 纯文本节点：仅折叠内部多空白并保留首尾单空格防粘连
        raw = str(node)  # 取原文
        if not raw.strip():  # 全空白节点仅在含换行/空格时坍缩为单空格
            return " " if raw else ""  # 保留词间单空格
        lead = " " if raw[0].isspace() else ""  # 保留前导空格
        trail = " " if raw[-1].isspace() else ""  # 保留尾部空格
        return lead + re.sub(r"\s+", " ", raw.strip()) + trail  # 折叠内部空白
    if not isinstance(node, Tag):  # 非 Tag 安全返回空
        return ""  # 返回空串

    name = (node.name or "").lower()  # 小写标签名
    if name in ("script", "style", "noscript", "img", "svg", "iframe"):  # 图片与噪声标签由块级通道单独处理，行内跳过
        return ""  # 返回空串
    if name == "br":  # 行内换行符
        return " "  # 段落内转单空格防断裂
    if name == "code":  # 行内代码保护（自适应反引号防内部反引号冲突）
        code_txt = clean_text(node.get_text(), preserve_indent=False)  # 清洗代码文本
        if not code_txt:  # 空代码跳过
            return ""  # 返回空串
        ticks = "`" * (max((len(m.group(0)) for m in re.finditer(r"`+", code_txt)), default=0) + 1)  # 计算安全反引号数
        pad = " " if code_txt.startswith("`") or code_txt.endswith("`") else ""  # 首尾含反引号时加空格分隔
        return f"{ticks}{pad}{code_txt}{pad}{ticks}"  # 返回安全行内代码

    inner = "".join(_render_inline_markdown(c, base_url) for c in node.children)  # 递归渲染全部行内子节点
    if name in ("strong", "b"):  # 加粗强调
        txt = inner.strip()  # 去除外缘多余空格
        return f"**{txt}**" if txt else ""  # 渲染加粗
    if name in ("em", "i"):  # 斜体强调
        txt = inner.strip()  # 去除外缘空格
        return f"*{txt}*" if txt else ""  # 渲染斜体
    if name == "a":  # 超链接（过滤 javascript: 与空锚点，自动补全绝对链接）
        txt = inner.strip()  # 提取锚文本
        if not txt:  # 无锚文本跳过
            return ""  # 返回空串
        href = str(node.get("href") or "").strip()  # 读取目标链接
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):  # 无效/脚本链接仅保留纯文字
            return txt  # 返回纯文本
        if href.startswith("//"):  # 协议相对链接补全 https:
            href = f"https:{href}"  # 补全协议
        elif base_url and not href.startswith(("http://", "https://")):  # 相对路径结合基准 URL 补全
            href = urllib.parse.urljoin(base_url, href)  # 拼接绝对 URL
        if href.startswith(("http://", "https://")) and txt != href:  # 合法公网链接按 Markdown 链接输出
            return f"[{txt}]({href})"  # 返回带链接文本
        return txt  # 否则保留纯文字
    return inner  # 其余行内容器（span/font/u 等）直接透传内部文本


def _clean_heading_text(h_tag: Tag) -> str:  # 清洗 HTML 标题文本并剥离 Hugo/Sphinx/GitHub 博客附带的 # / ¶ 锚点符号
    """提取标题纯文本，主动忽略 <a class="anchor/headerlink"> 等纯符号锚点并清除尾部 #/¶/§/🔗。"""  # 函数文档字符串
    parts: list[str] = []  # 收集有效标题文本片段
    for child in h_tag.children:  # 遍历标题直接子节点
        if isinstance(child, Comment):  # 忽略注释
            continue  # 跳过
        if isinstance(child, NavigableString):  # 保留直接文字
            parts.append(str(child))  # 追加文本
            continue  # 继续
        if isinstance(child, Tag):  # 检查是否属于纯符号锚点链接（如 <a class="anchor">#</a>）
            cls_s = " ".join(child.get("class", []) if isinstance(child.get("class"), list) else [str(child.get("class") or "")]).lower()  # 读取样式类
            ct = clean_text(child.get_text(" ", strip=True))  # 子节点文本
            if child.name == "a" and (re.search(r"(anchor|headerlink|permalink|hash-link)", cls_s) or re.fullmatch(r"[#¶§🔗]+", ct)):  # 命中锚点符号
                continue  # 剥离无意义锚点符号
            parts.append(ct)  # 保留真实标题子文本
    txt = clean_text(" ".join(parts))  # 规范空白与部首
    return re.sub(r"\s*[#¶§🔗]+\s*$", "", txt).strip()  # 兜底清除尾部残留锚点符号


def _is_cms_pseudo_heading(p_tag: Tag, plain_txt: str) -> bool:  # 识别中英文门户常见 CMS 伪小标题段落（如新浪 cms-style="font-L strong-Bold"）
    """判断 <p> 段落是否为门户 CMS 样式小标题（避免被降级成普通正文导致章节结构丢失）。"""  # 函数文档字符串
    txt = plain_txt.strip()  # 清洗纯文本
    if not (3 <= len(txt) <= 52):  # 过短（<3字）或过长（>52字）均非标准章节小标题
        return False  # 非小标题
    if HTML_META_LINE_PREFIX_RE.match(txt):  # 排除“来源：”“责任编辑：”“风险提示：”等元信息/导流短行
        return False  # 绝不将落款或来源误判为标题
    if txt[-1] in "。！？；，、,.;!":  # 以完整句子标点收尾的通常是正文句而非章节标题
        return False  # 排除正文句子

    # 信号 1：显式 CMS 标题样式属性（如新浪财经 cms-style="font-L strong-Bold" 或 class 含 sub-title/section-title）
    cms_style = str(p_tag.get("cms-style") or "").lower()  # 读取 CMS 自定义排版属性
    cls_str = " ".join(p_tag.get("class", []) if isinstance(p_tag.get("class"), list) else [str(p_tag.get("class") or "")]).lower()  # 读取 class
    if ("strong-bold" in cms_style and ("font-l" in cms_style or "font-m" in cms_style or "align-c" in cms_style)) or re.search(  # 延续当前多行参数或列表项
        r"(?:sub[-_]?title|section[-_]?title|sec[-_]?title|para[-_]?title|heading)", cls_str  # 延续拼接模式串或提示文本
    ):  # 明确命中门户 CMS 章节标题样式
        return True  # 确认为伪小标题

    # 信号 2：整段全部由加粗标签（<strong>/<b>）或大字号加粗内联样式独占构成且无超链接
    if p_tag.find("a") is None:  # 排除纯链接推荐条
        bold_tags = p_tag.find_all(["strong", "b"])  # 收集段内全部加粗标签
        if bold_tags:  # 存在加粗标签时检查是否覆盖整段文字
            bold_txt = clean_text(" ".join(b.get_text(" ", strip=True) for b in bold_tags))  # 拼接加粗部分文本
            if bold_txt and len(bold_txt) >= len(txt) * 0.92 and len(txt) <= 42:  # 几乎整段全加粗的短行（排除长句重点加粗）
                return True  # 确认为加粗小标题
        style_str = str(p_tag.get("style") or "").lower()  # 检查段落行内字体加粗且大字号样式
        if re.search(r"font-weight\s*:\s*(?:bold|[6-9]00)", style_str) and re.search(r"font-size\s*:\s*(?:1[7-9]|[2-4]\d)px", style_str):  # 加粗 + >=17px 字号
            return True  # 确认为视觉小标题
    return False  # 默认按普通正文段落处理


def _render_nested_list_lines(list_tag: Tag, base_url: str = "", depth: int = 0) -> list[str]:  # 递归渲染支持多级缩进的有序/无序列表
    """递归展开 <ul>/<ol> 为标准多级缩进 Markdown 列表，完整保留行内代码、加粗与有效链接。"""  # 函数文档字符串
    lines: list[str] = []  # 收集渲染行
    is_ol = (list_tag.name or "").lower() == "ol"  # 判断有序或无序列表
    indent = "  " * depth  # 每级嵌套增加 2 空格缩进
    idx = 0  # 有序列表序号计数器
    for li in list_tag.find_all("li", recursive=False):  # 仅遍历直接子 <li>
        own_parts: list[str] = []  # 收集当前 <li> 自身的文字部分（不含嵌套子列表）
        sub_lists: list[Tag] = []  # 收集当前 <li> 内部的嵌套子列表
        for c in li.children:  # 分离自身内容与子列表
            if isinstance(c, Tag) and (c.name or "").lower() in ("ul", "ol"):  # 嵌套子列表延后递归
                sub_lists.append(c)  # 暂存子列表
            else:  # 其余行内与段落节点按行内格式渲染
                own_parts.append(_render_inline_markdown(c, base_url))  # 渲染自身文本
        item_txt = normalize_markdown_math(clean_text("".join(own_parts)))  # 规范空白与公式
        if item_txt:  # 自身文本非空时输出列表项
            idx += 1  # 序号递增
            prefix = f"{idx}. " if is_ol else "- "  # 组装列表项前缀
            lines.append(f"{indent}{prefix}{item_txt}")  # 写入当前缩进列表行
        for sub in sub_lists:  # 递归渲染下级嵌套列表
            lines.extend(_render_nested_list_lines(sub, base_url=base_url, depth=depth + 1))  # 缩进 +1 级
    return lines  # 返回完整紧致列表行序列


class HTMLDocumentParser(BaseDocumentParser):  # HTML v3.1：元数据强回填 + 三层正文锚定 + 全来源多模态 VLM + 零幻觉 LLM 正文图文净化门禁
    """HTML (.html/.htm) 生产级解析器 v3.1：融合元数据抽取、防误杀正文定位、全来源图片 VLM 与 LLM 正文图文净化门禁。"""  # 类文档字符串

    doc_type = "html"  # 源格式标识
    parser_name = "html_structured_llm_parser_v3.1"  # 引擎版本号

    def parse(  # 执行全链路四阶段网页知识治理并原子落盘同构 Markdown + content_list.json
        self,  # 当前解析器实例
        file_path: Path,  # 原始 .html/.htm 路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        vlm_describer: Callable[[bytes, str], str] | None = None,  # 可选多模态 VLM 读图回调（支持 [DECORATIVE] 装饰图过滤）
        llm_client: ResilientLLMPostprocessor | None = None,  # 可选鲁棒 JSON LLM 客户端（驱动正文图文净化门禁）
        max_vlm_calls_per_doc: int = 24,  # 单网页 VLM 调用预算上限
        enable_llm_prune: bool = True,  # 是否启用 LLM 正文图文净化门禁（默认开启：只保留正文图文）
        fetch_remote_images: bool = False,  # 是否按需安全拉取正文中的外链图片（默认离线安全关闭，开启时带 SSRF 防护）
        max_remote_images_per_doc: int = 24,  # 单网页远程图片下载上限防恶意大图页拖慢
        lease: Any | None = None,  # 可选 P2 ExecutionLease 超时预算守卫
        **kwargs: Any,  # 兼容管线透传的其他扩展参数
    ) -> ParsedDocumentResult:  # 返回交付对象
        """四阶段企业级网页治理：1) 元数据全量抽取 -> 2) 噪声预剪枝与正文锚定 -> 3) DOM-to-IR与全源图片VLM -> 4) LLM正文图文净化与零跳级落盘。"""  # 方法文档字符串
        if BeautifulSoup is None:
            require_dependency("bs4", "beautifulsoup4", feature="HTML 深度多模态解析")
        t0 = time.perf_counter()
        out_md_path, assets_dir, assets_rel_prefix, rel_src = self.resolve_output_paths(
            file_path, raw_root, output_root, create_assets_dir=False
        )
        asset_pool = self.create_asset_pool(assets_dir, assets_rel_prefix)
        raw_html, detected_enc = _decode_bytes_smart(file_path.read_bytes())
        soup = BeautifulSoup(raw_html, "lxml")

        # 阶段 1：在剪枝 <script> 之前先完整抽取 JSON-LD / OpenGraph / Meta / H1 元数据
        html_meta = _extract_html_metadata(soup, file_path)  # 抽取网页结构化元信息
        page_title = html_meta["title"] or file_path.stem  # 唯一纯净主标题
        base_url = html_meta["base_url"] or html_meta["source_url"]  # 基准 URL（供相对链接与外链图补全）

        # 阶段 2：防误杀中英文噪声 DOM 预剪枝 + 三层混合正文子树精准锚定
        noise_removed = _prune_html_noise_dom(soup)  # 预清除明确噪声标签与广告容器
        root_node, extract_mode = _locate_html_main_subtree(soup, raw_html)  # 锚定核心正文子树

        # 阶段 3：统一高保真 DOM -> 候选 IR 块提取 + 全来源多模态图片入池与 VLM 闭环
        # 候选块采用轻量结构化字典列表，便于阶段 4 按索引精准执行 LLM 去噪与小标题提级后再统一编号渲染！
        raw_items: list[dict[str, Any]] = []  # 候选内容块队列
        vlm_cache: dict[str, str] = {}  # 按资产 MD5 缓存 VLM 摘要（重复图片零额外调用）
        vlm_calls_used = 0  # 累计已消耗 VLM 预算
        remote_imgs_fetched = 0  # 累计已下载远程图片数
        img_seq = 0  # 候选图片顺序编号
        stats: dict[str, Any] = {  # 细粒度解析与净化统计指标
            "extract_mode": extract_mode,  # 正文子树定位模式
            "headings": 0,  # 最终标题数（含唯一 H1）
            "paragraphs": 0,  # 最终正文段落数
            "list_items": 0,  # 最终列表项数
            "tables": 0,  # 最终表格数
            "code_blocks": 0,  # 最终代码块数
            "quotes": 0,  # 最终引用块数
            "images": 0,  # 最终保留正文图片数
            "remote_images_fetched": 0,  # 成功拉取外链图数
            "base64_images_unpacked": 0,  # 解包内联 Base64 图数
            "local_images_loaded": 0,  # 加载本地相对图数
            "vlm_calls_used": 0,  # 消耗 VLM 调用次数
            "decorative_images_filtered": 0,  # 被 VLM [DECORATIVE] 拦截的装饰图数
            "tiny_or_banner_images_filtered": 0,  # 被尺寸/宽高比/路径规则预拦截的小图标或横幅广告数
            "noise_nodes_removed": noise_removed,  # 阶段 2 预剪枝清除的 DOM 噪声节点数
            "llm_prune_applied": False,  # 是否实际应用了 LLM 正文图文净化门禁
            "llm_pruned_blocks": 0,  # 被 LLM 门禁剔除的非正文块数
            "llm_pruned_images": 0,  # 被 LLM 门禁剔除并同步删盘的非正文图片数
            "llm_promoted_headings": 0,  # 被 LLM 门禁补标提级的正文小标题数
        }

        def _check_lease(stage: str) -> None:  # 若挂载 ExecutionLease 则检查单文档超时预算
            if lease is not None and hasattr(lease, "check_timeout"):  # 安全检查方法存在
                lease.check_timeout(stage)  # 超时时抛出 FallbackError 优雅降级

        def _process_img_tag(img_tag: Tag, caption: str = "", cur_section: str = "") -> None:  # 统一处理 Base64 / 本地相对 / 外链全来源多模态图片
            nonlocal vlm_calls_used, remote_imgs_fetched, img_seq  # 更新外层计数器
            raw_src = _extract_img_raw_src(img_tag)  # 提取懒加载优先的真实图片源
            if not raw_src:  # 无有效图片源直接跳过
                return  # 跳过空图
            alt = clean_text(str(img_tag.get("alt") or img_tag.get("title") or ""))  # 提取替代文本
            cls_hint = " ".join(img_tag.get("class", []) if isinstance(img_tag.get("class"), list) else [str(img_tag.get("class") or "")])  # 样式提示
            # 快速拦截明确的追踪像素、头像、小图标与二维码路径（除非带明确业务图注）
            if HTML_IMG_NOISE_HINT_RE.search(f"{raw_src} {cls_hint} {alt}") and not caption:  # 命中高置信噪声图特征
                stats["tiny_or_banner_images_filtered"] += 1  # 记录预拦截数
                return  # 直接丢弃不浪费网络与 VLM
            # 若 HTML 标签声明了极小固定像素尺寸则提前拦截
            try:  # 安全解析宽高属性
                attr_w = int(re.sub(r"[^\d]", "", str(img_tag.get("width") or "")) or 0)  # 声明宽度
                attr_h = int(re.sub(r"[^\d]", "", str(img_tag.get("height") or "")) or 0)  # 声明高度
                if (0 < attr_w < 48) or (0 < attr_h < 48):  # 极小图标/追踪像素
                    stats["tiny_or_banner_images_filtered"] += 1  # 记录拦截
                    return  # 直接跳过
            except ValueError:  # 非数字属性忽略
                pass  # 继续走真实图像解码尺寸检查

            img_bytes: bytes | None = None  # 准备拉取的原始图片字节流
            src_kind = ""  # 记录图片来源类别
            resolved_url = raw_src  # 记录规范后的源地址

            if raw_src.startswith("data:image/"):  # 来源 1：内联 Base64 Data URI
                m_b64 = re.match(r"^data:image/[^;]+;base64,(.+)$", raw_src, re.I | re.S)  # 匹配 Base64 载荷
                if m_b64:  # 合法 Base64 图片
                    try:  # 安全解码
                        img_bytes = base64.b64decode(re.sub(r"\s+", "", m_b64.group(1)), validate=False)  # 解码字节流
                        src_kind = "base64"  # 标记来源
                    except Exception:  # 坏编码跳过
                        img_bytes = None  # 忽略损坏图
            else:  # 来源 2/3：协议相对 URL、绝对 HTTP(S) 外链或浏览器 Cmd+S 保存的本地相对图
                if raw_src.startswith("//"):  # 协议相对外链自动补全 https:
                    resolved_url = f"https:{raw_src}"  # 补全协议
                elif base_url and not raw_src.startswith(("http://", "https://")) and not (file_path.parent / urllib.parse.unquote(raw_src.split("?")[0])).exists():  # 本地不存在且有 base_url 时按站点相对路径补全
                    resolved_url = urllib.parse.urljoin(base_url, raw_src)  # 补全绝对外链

                if resolved_url.startswith(("http://", "https://")):  # 外链图片按需通过 SSRF 安全通道拉取
                    if fetch_remote_images and remote_imgs_fetched < max_remote_images_per_doc:  # 在配额内安全下载
                        _check_lease("html_fetch_remote_image")  # 检查超时租约
                        img_bytes = _fetch_remote_image_bytes(resolved_url, referer=base_url)  # SSRF 防护流式拉图
                        if img_bytes:  # 下载成功
                            remote_imgs_fetched += 1  # 累加远程下载计数
                            src_kind = "remote"  # 标记来源
                else:  # 本地相对图片（如浏览器另存的 xxx_files/pic.png），受 safe_resolve_under 防路径穿越保护
                    rel_clean = urllib.parse.unquote(raw_src.split("?")[0].split("#")[0]).strip()  # 去除查询串并解码 URL 编码
                    if rel_clean and not Path(rel_clean).is_absolute():  # 仅允许相对路径
                        try:  # 防路径穿越校验
                            local_p = safe_resolve_under(file_path.parent, rel_clean)  # 安全限定在 HTML 同目录子树内
                            if local_p.exists() and local_p.is_file() and local_p.stat().st_size <= 15 * 1024 * 1024:  # 校验存在且 <=15MB
                                img_bytes = local_p.read_bytes()  # 读取本地图字节
                                src_kind = "local"  # 标记来源
                        except Exception:  # 越界路径或读盘失败静默忽略
                            img_bytes = None  # 安全放弃

            if not img_bytes or len(img_bytes) < 64:  # 未获取到有效图片字节则跳过（不往 Markdown 里残留死链或外链！）
                return  # 跳过不可用图

            # 使用 PIL 真实核验图像格式、分辨率与宽高比，剔除小图标、分隔线和极端长条广告横幅
            try:  # 安全打开验证图像合法性
                with Image.open(io.BytesIO(img_bytes)) as im_obj:  # 解码图像头与像素尺寸
                    im_w, im_h = im_obj.size  # 获取真实像素宽高
            except Exception:  # 非法/损坏图像字节直接丢弃
                return  # 跳过坏图
            aspect = max(im_w / max(im_h, 1), im_h / max(im_w, 1))  # 计算长宽比
            if im_w < 48 or im_h < 48 or (im_w * im_h) < 6000 or aspect > 8.5:  # 拦截小图标、装饰像素条与极细横幅广告
                stats["tiny_or_banner_images_filtered"] += 1  # 计入尺寸/横幅拦截统计
                return  # 过滤无效图

            # 登记入 MD5 内容寻址资产池（自动透明通道转白底 RGB PNG + 字节级去重）
            img_seq += 1  # 递增候选图序号
            part, is_new = asset_pool.register_image(img_bytes, name_hint=f"html_img_{img_seq:03d}")  # 原子落盘并去重
            if src_kind == "base64":  # 按来源更新统计
                stats["base64_images_unpacked"] += 1  # Base64 解包数 +1
            elif src_kind == "remote":  # 远程拉取数 +1
                stats["remote_images_fetched"] += 1  # 远程图计数 +1
            elif src_kind == "local":  # 本地相对图加载数 +1
                stats["local_images_loaded"] += 1  # 本地图计数 +1

            # 预算受控 VLM 多模态视觉理解 + [DECORATIVE] 装饰图即刻撤回删盘
            vlm_desc = vlm_cache.get(part.asset_id, "")  # 优先命中同图 MD5 摘要缓存
            if not vlm_desc and vlm_describer is not None and vlm_calls_used < max_vlm_calls_per_doc:  # 预算内调用 VLM
                _check_lease("html_vlm_image")  # 检查超时租约
                png_file = assets_dir / Path(part.rel_path).name  # 读取已规整的白底 RGB PNG 字节
                png_bytes = png_file.read_bytes() if png_file.exists() else img_bytes  # 兜底用原字节
                ctx_hint = f"网页《{page_title}》" + (f" / 章节：{cur_section}" if cur_section else "") + (f" / 图注：{caption or alt}" if (caption or alt) else "")  # 组装精准上下文
                try:  # 容错调用多模态视觉模型
                    raw_vlm = (vlm_describer(png_bytes, ctx_hint) or "").strip()  # 执行多模态读图
                    vlm_calls_used += 1  # 消耗一次 VLM 预算
                    stats["vlm_calls_used"] = vlm_calls_used  # 同步统计
                    if "[DECORATIVE]" in raw_vlm.upper():  # VLM 判定纯装饰图时立即撤回资产并删盘！
                        asset_pool.unregister_asset(part.rel_path)  # 彻底清盘防止留下孤儿 PNG
                        stats["decorative_images_filtered"] += 1  # 记录装饰图过滤数
                        vlm_cache[part.asset_id] = "__DECORATIVE__"  # 缓存哨兵避免同图复调
                        return  # 丢弃装饰图
                    vlm_desc = raw_vlm  # 保存有效多行视觉摘要
                    vlm_cache[part.asset_id] = vlm_desc  # 写入缓存供重复图复用
                except Exception:  # VLM 临时异常不阻断图片入库
                    vlm_desc = ""  # 降级保留图片与 alt/图注
            elif vlm_desc == "__DECORATIVE__":  # 重复出现的已判定装饰图直接撤回引用并丢弃
                asset_pool.unregister_asset(part.rel_path)  # 扣减引用
                stats["decorative_images_filtered"] += 1  # 统计 +1
                return  # 直接跳过

            label = caption or alt or Path(part.rel_path).name  # 图片展示标签（图注优先于 alt）
            raw_items.append(  # 登记候选多模态图片块（供阶段 4 LLM 净化门禁结合图注与 VLM 摘要精准复核！）
                {
                    "type": "image",  # 块类型
                    "text": label,  # 图注或替代文本
                    "alt": alt,  # 原始 alt
                    "caption": caption,  # 原始图注
                    "crop_image_path": part.rel_path,  # 内容寻址相对路径
                    "asset_uri": part.to_uri(),  # 标准内容寻址逻辑 URI
                    "asset_dedup_hit": not is_new,  # 是否命中 MD5 去重
                    "width": im_w,  # 真实像素宽
                    "height": im_h,  # 真实像素高
                    "source_url": resolved_url if src_kind == "remote" else "",  # 原始外链溯源
                    "vlm_desc": vlm_desc,  # 多模态视觉摘要原文
                }
            )

        BLOCK_TAGS = {  # 触发冲刷行内文本缓冲的块级 HTML 标签集合
            "h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "section", "article", "main",  # 延续拼接模式串或提示文本
            "table", "pre", "ul", "ol", "blockquote", "figure", "hr", "img", "dl", "header",  # 延续拼接模式串或提示文本
        }
        cur_heading_hint = page_title  # 跟踪当前最近标题，供 VLM 读图时提供语义上下文

        def _flush_inline_buf(buf: list[Any]) -> None:  # 将 <div> 等容器内连续裸文本/行内标签冲刷为一个标准正文块
            if not buf:  # 空缓冲跳过
                return  # 无需操作
            txt = normalize_markdown_math(clean_text("".join(_render_inline_markdown(x, base_url) for x in buf)))  # 合成行内 Markdown
            buf.clear()  # 清空缓冲
            if txt:  # 非空文本入队
                raw_items.append({"type": "text", "text": txt})  # 登记正文段落块

        def _walk(node: Tag) -> None:  # 深度优先遍历正文 DOM，无损提取全部富结构与内嵌多模态图片
            nonlocal cur_heading_hint  # 更新当前章节上下文
            inline_buf: list[Any] = []  # 缓冲当前容器内尚未被块级标签包裹的裸文本与行内节点
            for child in node.children:  # 按真实 DOM 顺序遍历子节点
                if isinstance(child, Comment):  # 忽略注释
                    continue  # 跳过
                if isinstance(child, NavigableString):  # 裸文本加入行内缓冲（解决现代前端 <div>正文</div> 丢字问题！）
                    if str(child).strip():  # 仅缓冲含非空字符的文本
                        inline_buf.append(child)  # 入缓冲
                    continue  # 继续下一子节点
                if not isinstance(child, Tag):  # 兜底忽略非标签对象
                    continue  # 跳过

                name = (child.name or "").lower()  # 小写标签名
                if name not in BLOCK_TAGS:  # <a>/<strong>/<span>/<code> 等纯行内标签检查是否嵌有 <img>
                    nested_imgs = child.find_all("img")  # 扫描行内标签内部是否包裹了图片（常见 <a href="..."><img/></a>）
                    if nested_imgs:  # 含图片时先冲刷前文，再逐一提取图片并保留伴随文字
                        _flush_inline_buf(inline_buf)  # 冲刷前置文字
                        cap = clean_text(child.get_text(" ", strip=True))  # 提取可能伴随的短图注
                        for im in nested_imgs:  # 提取全部内嵌图
                            _process_img_tag(im, caption=cap if len(cap) <= 80 else "", cur_section=cur_heading_hint)  # 入池+VLM
                        if len(cap) > 80:  # 长伴随文字作为正文保留
                            raw_items.append({"type": "text", "text": normalize_markdown_math(_render_inline_markdown(child, base_url).strip())})  # 登记正文
                    else:  # 纯行内文本节点直接追加到行内缓冲
                        inline_buf.append(child)  # 入缓冲
                    continue  # 继续下一子节点

                _flush_inline_buf(inline_buf)  # 遇到任意块级标签前，先将前置裸文本冲刷落块

                if name in ("h1", "h2", "h3", "h4", "h5", "h6"):  # 全 6 级 HTML 标题
                    lvl = int(name[1])  # 提取原始层级 1..6
                    txt = _clean_heading_text(child)  # 清洗标题文字并剥离 Hugo/Sphinx 尾部 # / ¶ 锚点符号
                    if txt:  # 非空标题入队
                        cur_heading_hint = txt  # 更新 VLM 章节上下文
                        raw_items.append({"type": "heading", "level": lvl, "text": txt})  # 登记候选标题块
                elif name == "table":  # 复杂 colspan/rowspan 合并表展开
                    mat = _expand_html_table_tag(child)  # 完整展开跨行列合并单元格
                    md_t, t_json = matrix_to_markdown_and_json(mat)  # 双轨生成 GFM 表格与结构化 JSON
                    if md_t:  # 非空有效表格入队
                        raw_items.append({"type": "table", "markdown": md_t, "text": md_t, "table_json": t_json})  # 登记表格块
                elif name == "pre":  # 预格式化代码块（自适应反引号围栏）
                    code_el = child.find("code")  # 优先读取内部 <code> 语言声明
                    cls_list = (code_el.get("class", []) if code_el else []) or child.get("class", [])  # 兼容 class 写在 pre 或 code 上
                    lang = next((c.split("-", 1)[1] for c in cls_list if isinstance(c, str) and c.startswith(("language-", "lang-"))), "text")  # 推断语言
                    code_txt = clean_text((code_el or child).get_text(), preserve_indent=True)  # 严格保留代码缩进
                    if code_txt:  # 非空代码块入队
                        md_code = _adaptive_code_fence(code_txt, lang)  # 自适应升级反引号围栏
                        raw_items.append({"type": "code", "markdown": md_code, "text": code_txt, "code_lang": lang})  # 登记代码块
                elif name == "figure":  # 标准语义图文块（自动绑定 <img> 与 <figcaption> 图注）
                    figcap = child.find("figcaption")  # 查找图注节点
                    cap_txt = clean_text(figcap.get_text(" ", strip=True)) if figcap else ""  # 清洗图注文本
                    imgs_in_fig = child.find_all("img")  # 查找内部图片
                    if imgs_in_fig:  # 含图片时按图注逐一提取
                        for im in imgs_in_fig:  # 处理图块内所有图片
                            _process_img_tag(im, caption=cap_txt, cur_section=cur_heading_hint)  # 入池并关联图注
                    elif child.find("table") or child.find("pre"):  # 部分站点用 <figure> 包裹表格或代码
                        _walk(child)  # 递归展开内部表格/代码
                elif name == "img":  # 独立图片标签
                    _process_img_tag(child, caption="", cur_section=cur_heading_hint)  # 入池+VLM
                elif name in ("ul", "ol"):  # 有序/无序嵌套列表
                    l_lines = _render_nested_list_lines(child, base_url=base_url, depth=0)  # 递归渲染多级缩进列表
                    if l_lines:  # 非空列表入队
                        raw_items.append({"type": "list", "markdown": "\n".join(l_lines), "text": "\n".join(l_lines), "item_count": len(l_lines)})  # 登记列表块
                elif name == "blockquote":  # 引用块（支持内部多段落）
                    q_paras = [normalize_markdown_math(clean_text(_render_inline_markdown(p, base_url))) for p in child.find_all("p")]  # 优先逐段提取
                    q_paras = [x for x in q_paras if x]  # 过滤空段
                    if not q_paras:  # 无 <p> 子节点时整体渲染行内格式
                        whole_q = normalize_markdown_math(clean_text(_render_inline_markdown(child, base_url)))  # 整体清洗
                        if whole_q:  # 非空入列
                            q_paras = [whole_q]  # 封装单段
                    if q_paras:  # 拼装多行 Markdown 引用块
                        md_q = "\n>\n".join(f"> {qp}" for qp in q_paras)  # 保持段落分隔
                        raw_items.append({"type": "quote", "markdown": md_q, "text": "\n".join(q_paras)})  # 登记引用块
                elif name == "p":  # 正文段落（兼容内嵌 <img> 与中文 CMS 伪小标题！）
                    p_imgs = child.find_all("img")  # 检测段落内是否嵌有图片（常见 <p><img/></p>）
                    plain_txt = clean_text(child.get_text(" ", strip=True))  # 段落纯文本
                    rendered_txt = normalize_markdown_math(clean_text(_render_inline_markdown(child, base_url)))  # 保留行内格式的正文
                    if p_imgs:  # 段落内含图：绝不吞图！按顺序同时保留正文文字与图片
                        short_cap = plain_txt if (plain_txt and len(plain_txt) <= 80) else ""  # 短文本优先作为图注
                        if rendered_txt and len(plain_txt) > 80:  # 伴随较长正文时先输出正文段
                            raw_items.append({"type": "text", "text": rendered_txt})  # 登记段落正文
                        for im in p_imgs:  # 逐一提取段落内全部图片
                            _process_img_tag(im, caption=short_cap, cur_section=cur_heading_hint)  # 入池+VLM
                    elif rendered_txt:  # 纯文本段落：检测是否为 CMS 伪小标题
                        if _is_cms_pseudo_heading(child, plain_txt):  # 命中门户 CMS 章节小标题
                            cur_heading_hint = plain_txt  # 更新 VLM 章节上下文
                            raw_items.append({"type": "heading", "level": 2, "text": plain_txt})  # 自动提升为 H2 标题块
                        else:  # 常规正文段落
                            raw_items.append({"type": "text", "text": rendered_txt})  # 登记正文块
                elif name == "dl":  # 定义列表（术语 + 解释）
                    dl_lines: list[str] = []  # 收集定义项
                    cur_dt = ""  # 当前术语名
                    for sub in child.find_all(["dt", "dd"], recursive=False):  # 按顺序配对 dt/dd
                        stxt = normalize_markdown_math(clean_text(_render_inline_markdown(sub, base_url)))  # 清洗文本
                        if not stxt:  # 跳过空项
                            continue  # 继续
                        if sub.name == "dt":  # 记录术语
                            cur_dt = stxt  # 保存术语
                        else:  # 配对解释输出列表项
                            dl_lines.append(f"- **{cur_dt}**：{stxt}" if cur_dt else f"- {stxt}")  # 输出键值项
                            cur_dt = ""  # 重置术语
                    if dl_lines:  # 非空定义列表入队
                        raw_items.append({"type": "list", "markdown": "\n".join(dl_lines), "text": "\n".join(dl_lines), "item_count": len(dl_lines)})  # 登记为列表块
                elif name in ("div", "section", "article", "main", "header"):  # 通用语义容器：识别“图片+图注小盒子”或递归展开
                    cls_box = " ".join(child.get("class", []) if isinstance(child.get("class"), list) else [str(child.get("class") or "")]).lower()  # 读取容器 class
                    box_imgs = child.find_all("img")  # 扫描容器内图片
                    has_sub_blocks = bool(child.find(["p", "table", "pre", "ul", "ol", "h1", "h2", "h3", "h4", "blockquote"]))  # 是否含其它复杂子块
                    box_txt = clean_text(child.get_text(" ", strip=True))  # 容器纯文本
                    if box_imgs and (not has_sub_blocks) and len(box_txt) <= 80 and (len(box_imgs) <= 2 or re.search(r"(img|image|pic|photo|figure)", cls_box)):  # 纯图文包装盒（如新浪 .img_wrapper）
                        for im in box_imgs:  # 绑定图注提取图片
                            _process_img_tag(im, caption=box_txt, cur_section=cur_heading_hint)  # 入池+VLM
                    else:  # 普通嵌套容器继续深度优先展开
                        _walk(child)  # 递归子 DOM
            _flush_inline_buf(inline_buf)  # 结束当前容器前冲刷末尾残留的裸文本

        _walk(root_node)  # 启动高保真 DOM 遍历抽取候选块

        # 先剔除与顶层唯一 H1 主标题完全重复的首个候选标题（避免文章开头出现两遍相同标题）
        norm_title = re.sub(r"\s+", "", page_title).lower()  # 规范化主标题用于比对
        if raw_items and raw_items[0]["type"] == "heading":  # 检查首个候选块是否为重复主标题
            first_h_norm = re.sub(r"\s+", "", str(raw_items[0]["text"])).lower()  # 规范化首个标题
            if first_h_norm == norm_title or (len(first_h_norm) >= 6 and (first_h_norm in norm_title or norm_title in first_h_norm)):  # 高度重合即去重
                raw_items.pop(0)  # 移除重复主标题

        # 阶段 4：零幻觉语言模型正文图文净化门禁（只保留网页正文图文，剔除残留广告/推荐流/二维码/落款并自动删盘清理孤儿图！）
        llm_editor = ""  # 记录从落款中顺带提取的责任编辑
        llm_prune_reasons: dict[int, str] = {}  # 记录审计剔除原因
        if enable_llm_prune and llm_client is not None and raw_items:  # 已配置语言模型时执行精准块级净化
            _check_lease("html_llm_prune")  # 检查超时租约
            cand_payload: list[dict[str, Any]] = []  # 构造送审 LLM 的精简候选块清单
            for idx, it in enumerate(raw_items):  # 逐块组装索引、类型、正文预览与图片 VLM 摘要
                entry: dict[str, Any] = {  # 最小必要送审字段
                    "index": idx,  # 稳定整型索引
                    "type": it["type"],  # 块类型（heading/text/image/table/code/list/quote）
                    "text": it.get("text", ""),  # 文本预览
                }
                if it["type"] == "heading":  # 标题块附带当前级别
                    entry["heading_level"] = int(it.get("level", 2))  # 标题层级
                if it["type"] == "image":  # 图片块附带尺寸 + alt/图注 + VLM 摘要，让 LLM 精准判别是否为正文业务配图！
                    img_meta_parts = [f"尺寸={it.get('width', 0)}x{it.get('height', 0)}"]  # 图片像素尺寸
                    if it.get("caption"):  # 附带图注
                        img_meta_parts.append(f"图注={it['caption']}")  # 拼入图注
                    elif it.get("alt"):  # 附带 alt
                        img_meta_parts.append(f"alt={it['alt']}")  # 拼入 alt
                    if it.get("vlm_desc"):  # 附带 VLM 多模态理解内容（如识别出“新浪财经APP二维码/推广横幅”则秒剔！）
                        img_meta_parts.append(f"视觉内容={it['vlm_desc'][:200]}")  # 拼入视觉摘要
                    entry["image_meta"] = " | ".join(img_meta_parts)  # 组装完整图片判别依据
                cand_payload.append(entry)  # 加入送审清单

            prune_res = llm_prune_html_main_content(  # 执行零幻觉按块索引净化决策（带严格 JSON 校验与防误删护栏）
                candidate_blocks=cand_payload,  # 配置参数 candidate_blocks
                llm_client=llm_client,  # 配置参数 llm_client
                doc_title=page_title,  # 配置参数 doc_title
                source_url=html_meta["source_url"],  # 配置参数 source_url
            )
            if prune_res.get("applied"):  # 净化决策通过校验与防误删护栏后正式生效
                stats["llm_prune_applied"] = True  # 标记门禁生效
                drop_set: set[int] = prune_res.get("drop_indices", set())  # 待剔除噪声块索引集
                promote_map: dict[int, int] = prune_res.get("promote_headings", {})  # 待补标提级的小标题映射
                llm_editor = str(prune_res.get("editor") or "").strip()  # 读取提取的责任编辑
                llm_prune_reasons = prune_res.get("reasons", {})  # 留存审计理由

                kept_items: list[dict[str, Any]] = []  # 重建净化后的纯正文图文块列表
                for idx, it in enumerate(raw_items):  # 逐块应用剔除与提级指令
                    if idx in drop_set:  # 命中非正文噪声块
                        stats["llm_pruned_blocks"] += 1  # 累加剔除块计数
                        if it["type"] == "image" and it.get("crop_image_path"):  # 若剔除的是广告/二维码图片块，同步从资产池与磁盘物理清除防孤儿图！
                            asset_pool.unregister_asset(it["crop_image_path"])  # 撤回资产引用并删盘
                            stats["llm_pruned_images"] += 1  # 累加剔除图片计数
                        continue  # 彻底丢弃该噪声块
                    if idx in promote_map and it["type"] == "text":  # 将漏标的正文小标题精准提级
                        clean_h = re.sub(r"^\*\*(.+)\*\*$", r"\1", str(it.get("text", "")).strip()).strip()  # 剥离外层多余加粗标记防 ## **标题**
                        if clean_h and len(clean_h) <= 60:  # 长度复核
                            it = {"type": "heading", "level": int(promote_map[idx]), "text": clean_h}  # 转为规范标题块
                            stats["llm_promoted_headings"] += 1  # 累加提级计数
                    kept_items.append(it)  # 保留纯净正文块
                raw_items = kept_items  # 替换为净化后的纯正文图文队列

        # 最终阶段：重建唯一 H1 + 严格零跳级连续标题树、重算 section_path、生成标准锚点与双轨落盘！
        # 智能父子层级偏移：若网页正文内部（如 Hugo/Jekyll 博客）把 <h1> 当一级章、<h2> 当二级节，整体右移 +1 保留真实父子树！
        body_h_levels = [int(it.get("level", 2)) for it in raw_items if it["type"] == "heading"]  # 收集正文留存标题的原始层级
        heading_shift = 1 if (body_h_levels and min(body_h_levels) == 1) else 0  # 若正文内含 H1 则统一 +1 避让文档唯一主标题

        md_lines: list[str] = []  # 最终 Markdown 正文行列表
        blocks: list[ParsedBlock] = []  # 最终结构化 IR 块列表
        section_stack: list[tuple[int, str]] = [(1, page_title)]  # 唯一 H1 根标题入栈
        last_h_level = 1  # 跟踪前一个标题层级，强制保障零跳级（下一级 <= last_h_level + 1）

        # 写入唯一文档一级主标题 H1（带标准 section 锚点与 IR 块）
        stats["headings"] = 1  # 计入文档主标题 H1
        h1_blk = ParsedBlock(  # 构造文档唯一 H1 IR 块
            block_id="html_heading_001",  # 配置参数 block_id
            block_type="heading",  # 配置参数 block_type
            page_num=1,  # 配置参数 page_num
            bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
            markdown=f"# {page_title}",  # 配置参数 markdown
            section_path=page_title,  # 配置参数 section_path
            heading_level=1,  # 配置参数 heading_level
        )
        blocks.append(h1_blk)  # 登记主标题块
        md_lines.append(self.format_anchor("section", {"level": 1, "title": page_title, "section_path": page_title}))  # 写入 H1 锚点
        md_lines.extend([f"# {page_title}", ""])  # 输出唯一 H1

        c_txt = c_tbl = c_code = c_list = c_quote = c_img = 0  # 按块类型严格顺序编号
        for it in raw_items:  # 逐块渲染纯净正文与多模态图文
            itype = it["type"]  # 当前块类型
            cur_sec = " > ".join(x[1] for x in section_stack)  # 计算当前章节面包屑

            if itype == "heading":  # 标题块（保留原始父子级差 + 强制 2..6 级且零跳级夹紧！）
                shifted_lvl = int(it.get("level", 2)) + heading_shift  # 应用正文标题级全局偏移（如原 h1->H2, h2->H3）
                lvl = max(2, min(shifted_lvl, last_h_level + 1, 6))  # 保证：正文子标题 >=2 且绝不跳级（如不会从 H1 跳 H3）
                txt = str(it["text"]).strip()  # 清洗后的标题文本
                if not txt:  # 防御空标题
                    continue  # 跳过
                while section_stack and section_stack[-1][0] >= lvl:  # 退栈至父级标题
                    section_stack.pop()  # 退栈
                section_stack.append((lvl, txt))  # 压入新章节标题
                last_h_level = lvl  # 推进最近标题层级
                cur_sec = " > ".join(x[1] for x in section_stack)  # 更新面包屑
                stats["headings"] += 1  # 标题计数 +1
                h_md = f"{'#' * lvl} {txt}"  # 渲染标准 ATX 标题
                blocks.append(  # 登记标题 IR 块
                    ParsedBlock(  # 延续当前多行参数或列表项
                        block_id=f"html_heading_{stats['headings']:03d}",  # 配置参数 block_id
                        block_type="heading",  # 配置参数 block_type
                        page_num=1,  # 配置参数 page_num
                        bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
                        markdown=h_md,  # 配置参数 markdown
                        section_path=cur_sec,  # 配置参数 section_path
                        heading_level=lvl,  # 配置参数 heading_level
                    )
                )
                md_lines.append(self.format_anchor("section", {"level": lvl, "title": txt, "section_path": cur_sec}))  # 写入章节锚点
                md_lines.extend([h_md, ""])  # 输出标题与空行
            elif itype == "table":  # 合并表块
                c_tbl += 1  # 表号 +1
                stats["tables"] += 1  # 表数 +1
                t_json = it["table_json"]  # 取出结构化表数据
                blk = ParsedBlock(  # 构造表格 IR 块
                    block_id=f"html_table_{c_tbl:03d}",  # 配置参数 block_id
                    block_type="table",  # 配置参数 block_type
                    page_num=1,  # 配置参数 page_num
                    bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
                    markdown=it["markdown"],  # 配置参数 markdown
                    section_path=cur_sec,  # 配置参数 section_path
                    metadata={"row_count": t_json["row_count"], "col_count": t_json["col_count"], "table_json": t_json},  # 配置参数 metadata
                )
                blocks.append(blk)  # 登记 IR
                md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), it["markdown"], ""])  # 输出精简锚点与表格
            elif itype == "code":  # 自适应围栏代码块
                c_code += 1  # 代码块号 +1
                stats["code_blocks"] += 1  # 代码数 +1
                blk = ParsedBlock(  # 构造代码 IR 块
                    block_id=f"html_code_{c_code:03d}",  # 配置参数 block_id
                    block_type="code",  # 配置参数 block_type
                    page_num=1,  # 配置参数 page_num
                    bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
                    markdown=it["markdown"],  # 配置参数 markdown
                    section_path=cur_sec,  # 配置参数 section_path
                    metadata={"code_lang": it.get("code_lang", "text")},  # 配置参数 metadata
                )
                blocks.append(blk)  # 登记 IR
                md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), it["markdown"], ""])  # 输出精简锚点与代码块
            elif itype == "list":  # 嵌套列表块
                c_list += 1  # 列表号 +1
                stats["list_items"] += int(it.get("item_count", 1))  # 累加列表项数
                blk = ParsedBlock(  # 构造列表 IR 块
                    block_id=f"html_list_{c_list:03d}",  # 配置参数 block_id
                    block_type="list",  # 配置参数 block_type
                    page_num=1,  # 配置参数 page_num
                    bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
                    markdown=it["markdown"],  # 配置参数 markdown
                    section_path=cur_sec,  # 配置参数 section_path
                )
                blocks.append(blk)  # 登记 IR
                md_lines.extend([it["markdown"], ""])  # 输出紧致列表
            elif itype == "quote":  # 引用块
                c_quote += 1  # 引用号 +1
                stats["quotes"] += 1  # 引用数 +1
                blk = ParsedBlock(  # 构造引用 IR 块
                    block_id=f"html_quote_{c_quote:03d}",  # 配置参数 block_id
                    block_type="quote",  # 配置参数 block_type
                    page_num=1,  # 配置参数 page_num
                    bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
                    markdown=it["markdown"],  # 配置参数 markdown
                    section_path=cur_sec,  # 配置参数 section_path
                )
                blocks.append(blk)  # 登记 IR
                md_lines.extend([it["markdown"], ""])  # 输出引用块
            elif itype == "image":  # 正文多模态图片块（含图注与防大纲污染多行 VLM 引用块）
                c_img += 1  # 图片号 +1
                stats["images"] += 1  # 最终留存图片数 +1
                rel_img = it["crop_image_path"]  # 内容寻址相对路径
                label = it.get("caption") or it.get("alt") or Path(rel_img).name  # 优先展示图注
                vlm_desc = it.get("vlm_desc", "")  # 多模态视觉摘要
                img_md_parts = [f"![{label}]({rel_img})"]  # 图片引用行
                if it.get("caption"):  # 有明确图注时补充独立图注行便于阅读与检索
                    img_md_parts.append(f"*图注：{it['caption']}*")  # 输出图注
                if vlm_desc:  # 使用安全多行 VLM 引用块格式化器（零 # 标题污染、零超长单行压扁）
                    img_md_parts.append(format_vlm_blockquote("视觉理解摘要", vlm_desc))  # 拼接多行视觉理解摘要
                img_md = "\n\n".join(img_md_parts)  # 拼装完整图片块 Markdown
                blk = ParsedBlock(  # 构造多模态图片 IR 块
                    block_id=f"html_img_{c_img:03d}",  # 配置参数 block_id
                    block_type="image",  # 配置参数 block_type
                    page_num=1,  # 配置参数 page_num
                    bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
                    markdown=img_md,  # 配置参数 markdown
                    section_path=cur_sec,  # 配置参数 section_path
                    crop_image_path=rel_img,  # 配置参数 crop_image_path
                    asset_uri=it.get("asset_uri", ""),  # 配置参数 asset_uri
                    metadata={  # 配置参数 metadata
                        "width": it.get("width", 0),  # 真实宽度
                        "height": it.get("height", 0),  # 真实高度
                        "asset_dedup_hit": bool(it.get("asset_dedup_hit", False)),  # MD5 去重命中标志
                        "has_vlm_summary": bool(vlm_desc),  # 是否含 VLM 视觉摘要
                        "vlm_description": vlm_desc,  # 保存在 content_list.json 供下游消费（to_anchor_dict 已自动剥离防锚点膨胀！）
                    },
                )
                blocks.append(blk)  # 登记 IR
                md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), img_md, ""])  # 输出精简锚点与图文块
            else:  # 正文段落块
                txt = str(it.get("text", "")).strip()  # 正文文本
                if not txt:  # 跳过空段
                    continue  # 继续
                c_txt += 1  # 段落号 +1
                stats["paragraphs"] += 1  # 段落数 +1
                blk = ParsedBlock(  # 构造文本 IR 块
                    block_id=f"html_text_{c_txt:03d}",  # 配置参数 block_id
                    block_type="text",  # 配置参数 block_type
                    page_num=1,  # 配置参数 page_num
                    bbox=[0.0, 0.0, 0.0, 0.0],  # 配置参数 bbox
                    markdown=txt,  # 配置参数 markdown
                    section_path=cur_sec,  # 配置参数 section_path
                )
                blocks.append(blk)  # 登记 IR
                md_lines.extend([txt, ""])  # 输出段落文本

        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()  # 合成规整最终同构正文
        elapsed = time.perf_counter() - t0  # 计算单网页总耗时
        pages = [ParsedPage(page_num=1, blocks=blocks)]  # 封装逻辑页

        # 组装富网页扩展元数据（仅在有值时写入保持 Frontmatter 整洁，并用网页发布日期精准回填 doc_date！）
        extra_meta: dict[str, Any] = {
            "html_title": page_title,  # 纯净主标题
            "source_encoding": detected_enc,  # 原始编码
            "extract_mode": extract_mode,  # 正文定位模式
            "llm_pruned": bool(stats["llm_prune_applied"]),  # 是否经语言模型正文净化
        }
        if html_meta["doc_date"]:  # 网页自带发布日期时直接回填标准 doc_date 字段（支持时效检索过滤）
            extra_meta["doc_date"] = html_meta["doc_date"]  # 覆盖默认 None
        if html_meta["published_at"]:  # 保留完整东八区/ISO 发布时间戳
            extra_meta["html_published_at"] = html_meta["published_at"]  # 写入发布时间
        if html_meta["author"]:  # 写入作者/来源媒体
            extra_meta["html_author"] = html_meta["author"]  # 写入作者
        if llm_editor:  # 写入从落款中干净剥离的责任编辑
            extra_meta["html_editor"] = llm_editor  # 写入责任编辑
        if html_meta["site_name"]:  # 写入站点名
            extra_meta["html_site_name"] = html_meta["site_name"]  # 写入站点名
        if html_meta["source_url"]:  # 写入原始规范 URL 供引文溯源
            extra_meta["html_source_url"] = html_meta["source_url"]  # 写入来源链接
        if html_meta["keywords"]:  # 写入主题关键词
            extra_meta["html_keywords"] = html_meta["keywords"]  # 写入关键词
        if llm_prune_reasons:  # 留存简洁的 LLM 剔除原因审计摘要（前 10 条）
            extra_meta["llm_prune_audit"] = [f"#{k}:{v}" for k, v in sorted(llm_prune_reasons.items())[:10]]  # 审计留痕

        fm = self.build_frontmatter(  # 构造统一 YAML Frontmatter
            file_path,  # 延续当前多行参数或列表项
            rel_src,  # 延续当前多行参数或列表项
            body,  # 延续当前多行参数或列表项
            stats,  # 延续当前多行参数或列表项
            elapsed,  # 延续当前多行参数或列表项
            assets_rel_prefix=assets_rel_prefix if asset_pool.parts else None,  # 配置参数 assets_rel_prefix
            extra=extra_meta,  # 配置参数 extra
        )
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘 .md 与 .content_list.json
        return ParsedDocumentResult(  # 返回最终交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 脱敏相对源路径
            doc_type=self.doc_type,  # 真实格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # 输出同构 MD 路径
            content_list_path=cl_rel,  # 伴生 content_list.json 路径
            assets_dir=f"{self.doc_type}/{assets_rel_prefix}" if asset_pool.parts else "",  # 仅留存正文有效图片时登记资产目录
            total_units=1,  # 单网页单元
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 状态成功
            frontmatter=fm,  # 文档头
            asset_dedup_saved=asset_pool.dedup_hits,  # MD5 去重节省数
            pages=pages,  # 结构化逻辑页
            stats=stats,  # 细粒度指标统计
        )


# ==============================================================================
# 3. XML (.xml) 命名空间清洗 + 树形层级 + 重复同构节点自动表格化解析器 v3.0
# ==============================================================================


def _strip_xml_ns(tag: str) -> str:  # 剥离 ElementTree 标签或属性名中的 XML 命名空间前缀
    """剥离 XML 标签中的命名空间 URI（如 '{http://novatech.com/ns}fault' -> 'fault'）。"""  # 函数文档字符串
    return tag.split("}", 1)[1] if "}" in tag else tag  # 截取 '}' 之后的本地标签名


class XMLDocumentParser(BaseDocumentParser):  # XML 结构感知治理器 v3.0
    """XML (.xml) 结构感知治理器 v3.0（去命名空间 + 同构重复节点自动表格化 + 原子双轨落盘）。"""  # 类文档字符串

    doc_type = "xml"  # 源格式标识
    parser_name = "xml_tree_table_parser_v3.0"  # 引擎版本号

    def parse(  # 解析 XML 树并双轨输出
        self,  # 当前解析器实例
        file_path: Path,  # 原始 .xml 路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        **kwargs: Any,  # 扩展参数
    ) -> ParsedDocumentResult:  # 返回交付对象
        """解析任意嵌套 XML，将重复同构节点自动渲染为 GFM 表格与 table_json，并原子双轨落盘。"""  # 方法文档字符串
        t0 = time.perf_counter()  # 计时起点
        out_md_path, _, _, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)  # 规划输出路径
        tree = ET.parse(str(file_path))  # 解析 XML DOM 树
        root = tree.getroot()  # 根节点
        root_name = _strip_xml_ns(root.tag)  # 根标签名

        md_lines: list[str] = []  # 输出 Markdown 行
        blocks: list[ParsedBlock] = []  # 结构化 IR 块
        stats = {"xml_elements": 0, "tables_synthesized": 0, "code_blocks": 0, "attributes_preserved": 0}  # 统计
        c_tbl = c_code = 0  # 自增编号

        def _render_element(el: ET.Element, depth: int, path_prefix: str) -> None:  # 递归渲染 XML 节点
            nonlocal c_tbl, c_code  # 外层计数器
            stats["xml_elements"] += 1  # 节点数 +1
            tag_name = _strip_xml_ns(el.tag)  # 纯标签名
            sec_path = f"{path_prefix} > {tag_name}" if path_prefix else tag_name  # 面包屑路径
            lvl = min(4, max(1, depth))  # 标题级别
            attr_str = ""  # 属性摘要
            if el.attrib:  # 保留 XML 属性提升检索命中率
                stats["attributes_preserved"] += len(el.attrib)  # 属性数累计
                attr_str = "（" + "，".join(f"{_strip_xml_ns(k)}={v}" for k, v in el.attrib.items()) + "）"  # 格式化属性串
            children = list(el)  # 直接子节点
            own_text = clean_text(el.text or "")  # 节点文本

            if not children:  # 叶子节点
                if "\n" in (el.text or "").strip() and len((el.text or "").strip()) > 20:  # 多行 CDATA 脚本/代码块
                    c_code += 1  # 代码块编号 +1
                    stats["code_blocks"] += 1  # 统计 +1
                    md_code = _adaptive_code_fence(clean_text(el.text or "", preserve_indent=True), "bash")  # 自适应围栏
                    blk = ParsedBlock(block_id=f"xml_code_{c_code:03d}", block_type="code", page_num=1, bbox=[0, 0, 0, 0], markdown=md_code, section_path=sec_path, metadata={"xml_tag": tag_name})  # 代码块
                    blocks.append(blk)  # 登记 IR
                    md_lines.extend([f"**{tag_name}**{attr_str}：", self.format_anchor("block", blk.to_anchor_dict()), md_code, ""])  # 输出
                elif own_text or attr_str:  # 常规标量键值叶节点
                    md_lines.append(f"- **{tag_name}**{attr_str}：{own_text}")  # 键值对行
                return  # 叶节点结束

            md_lines.append(self.format_anchor("section", {"level": lvl, "xml_tag": tag_name, "section_path": sec_path}))  # 容器章节锚点
            md_lines.extend([f"{'#' * lvl} {tag_name}{attr_str}", ""])  # 容器标题
            if own_text:  # 直属说明文本
                md_lines.extend([own_text, ""])  # 输出说明

            emitted_table_tags: set[str] = set()  # 记录已表格化的子标签
            for child in children:  # 遍历直接子节点
                ctag = _strip_xml_ns(child.tag)  # 子标签名
                if ctag in emitted_table_tags:  # 已归并表格跳过
                    continue  # 跳过
                same_group = [c for c in children if _strip_xml_ns(c.tag) == ctag]  # 筛选全部同名兄弟
                is_flat_records = len(same_group) >= 2 and all(all(len(list(gc)) == 0 for gc in rec) for rec in same_group)  # 扁平同构记录集合
                if is_flat_records:  # 自动表格化
                    emitted_table_tags.add(ctag)  # 标记已输出
                    cols: list[str] = []  # 归并字段并集表头
                    for rec in same_group:  # 第一轮收集表头
                        for ak in rec.attrib.keys():  # 属性列
                            col_k = f"@{_strip_xml_ns(ak)}"  # 属性列前缀 @
                            if col_k not in cols:  # 去重追加
                                cols.append(col_k)  # 加入表头
                        for gc in rec:  # 子元素列
                            gc_k = _strip_xml_ns(gc.tag)  # 子字段名
                            if gc_k not in cols:  # 去重追加
                                cols.append(gc_k)  # 加入表头
                    matrix: list[list[str]] = [cols]  # 初始化二维矩阵
                    for rec in same_group:  # 第二轮填充数据行
                        stats["xml_elements"] += 1 + len(list(rec))  # 累加节点数
                        stats["attributes_preserved"] += len(rec.attrib)  # 累加属性数
                        row_map = {f"@{_strip_xml_ns(k)}": clean_text(v) for k, v in rec.attrib.items()}  # 属性值
                        for gc in rec:  # 子字段值
                            row_map[_strip_xml_ns(gc.tag)] = clean_text(gc.text or "")  # 清洗入行
                        matrix.append([row_map.get(c, "") for c in cols])  # 对齐列序
                    md_t, t_json = matrix_to_markdown_and_json(matrix)  # 双轨生成 GFM + table_json
                    c_tbl += 1  # 表格编号 +1
                    stats["tables_synthesized"] += 1  # 合成表统计 +1
                    blk = ParsedBlock(block_id=f"xml_table_{c_tbl:03d}", block_type="table", page_num=1, bbox=[0, 0, 0, 0], markdown=md_t, section_path=f"{sec_path} > {ctag}[]", metadata={"xml_record_tag": ctag, "table_json": t_json})  # 表格块
                    blocks.append(blk)  # 登记 IR
                    md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_t, ""])  # 输出锚点与表
                else:  # 嵌套复杂子树递归展开
                    _render_element(child, depth + 1, sec_path)  # 递归

        _render_element(root, depth=1, path_prefix="")  # 启动递归
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()  # 合成正文
        elapsed = time.perf_counter() - t0  # 耗时
        pages = [ParsedPage(page_num=1, blocks=blocks)]  # 封装页
        fm = self.build_frontmatter(file_path, rel_src, body, stats, elapsed, extra={"xml_root_tag": root_name})  # 文档头
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 路径
            content_list_path=cl_rel,  # content_list 路径
            assets_dir="",  # 无图
            total_units=1,  # 单单元
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 状态成功
            frontmatter=fm,  # 文档头
            pages=pages,  # 逻辑页
            stats=stats,  # 统计
        )


# ==============================================================================
# 4. CSV / TSV 自动编码与分隔符嗅探解析器（P1 新增）
# ==============================================================================


class CSVTSVDocumentParser(BaseDocumentParser):  # 兼容 GBK/UTF-8-SIG 与任意分隔符的 CSV/TSV 解析器
    """CSV / TSV 结构化治理器（chardet 编码嗅探 + csv.Sniffer 分隔符探测 + GFM/语义摘要双模式防超大表爆炸）。"""  # 类文档字符串

    doc_type = "csv"  # 默认归类到 csv 目录（实例化时可指定 doc_type="tsv"）
    parser_name = "csv_tsv_smart_parser_v3.0"  # 引擎版本号

    def __init__(self, doc_type: str = "csv") -> None:
        self.doc_type = doc_type

    def parse(  # 智能探测编码和分隔符，输出 GFM 表格与（超大表）字段摘要卡片
        self,  # 当前解析器实例
        file_path: Path,  # .csv 或 .tsv 文件路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        max_full_rows: int = 80,  # 超过该行数时输出表头 Schema + 首尾抽样预览防 Token 爆炸
        **kwargs: Any,  # 扩展参数
    ) -> ParsedDocumentResult:  # 返回交付对象
        """自动嗅探编码（含 GBK/GB18030）与分隔符（逗号/制表符/分号），双轨输出同构 Markdown 与 content_list.json。"""  # 方法文档字符串
        t0 = time.perf_counter()  # 计时起点
        out_md_path, _, _, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)  # 规划输出路径
        text, detected_enc = _decode_bytes_smart(file_path.read_bytes())  # 自动编码嗅探解码

        # 使用 csv.Sniffer 自动探测分隔符（优先兼容 .tsv 制表符与中文分号/逗号分隔表）
        sample = "\n".join(text.splitlines()[:20])  # 取前 20 行作为分隔符嗅探样本
        delimiter = "\t" if file_path.suffix.lower() == ".tsv" else ","  # 基于后缀预设默认分隔符
        try:  # 调用标准库 Sniffer 精确探测分隔符
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")  # 探测主流四种分隔符
            delimiter = dialect.delimiter  # 采纳嗅探出的真实分隔符
        except csv.Error:  # 单列或样本极短时安全沿用默认分隔符
            pass  # 保持默认分隔符

        rows = [r for r in csv.reader(io.StringIO(text), delimiter=delimiter) if any(c.strip() for c in r)]  # 解析全部非空数据行
        if not rows:  # 空表门禁拦截
            elapsed = time.perf_counter() - t0  # 耗时
            fm = self.build_frontmatter(file_path, rel_src, "", {"rows": 0, "cols": 0}, elapsed, governance_status="skipped_empty")  # 审计头
            return ParsedDocumentResult(doc_id=fm["doc_id"], source_path=rel_src, doc_type=self.doc_type, output_md_path="", assets_dir="", total_units=0, elapsed_seconds=round(elapsed, 3), governance_status="skipped_empty", frontmatter=fm, quality_issues=["empty_csv_blocked"])  # 返回拦截结果

        total_data_rows = max(len(rows) - 1, 0)  # 扣除表头后的数据行数
        preview_rows = rows if total_data_rows <= max_full_rows else (rows[: max_full_rows + 1])  # 超大表截断预览避免撑爆上下文
        md_tbl, t_json = matrix_to_markdown_and_json(preview_rows)  # 双轨生成 GFM 表格与 table_json

        md_lines: list[str] = [  # 组装含编码、分隔符与 Schema 摘要的标准化正文
            f"# {file_path.stem}",  # 一级标题
            "",  # 空行
            f"> **[CSV/TSV 治理元信息]** 原始编码：`{detected_enc}` | 分隔符：`{repr(delimiter)}` | 总数据行数：`{total_data_rows}` | 列数：`{t_json['col_count']}`",  # 结构化元信息提示块
            "",  # 空行
            "## 字段 Schema 清单",  # 字段列表小节
            "",  # 空行
            "- " + "、".join(f"`{h}`" for h in t_json["headers"]),  # 列出全部字段名便于列名检索
            "",  # 空行
            "## 结构化数据表",  # 数据表小节
            "",  # 空行
        ]
        blk = ParsedBlock(  # 构造表格内容块
            block_id="csv_table_001",  # 唯一块 ID
            block_type="table",  # 语义类型
            page_num=1,  # 逻辑页
            bbox=[0, 0, 0, 0],  # 零框
            markdown=md_tbl,  # GFM 表格
            section_path=f"{file_path.stem} > 结构化数据表",  # 面包屑
            metadata={"encoding": detected_enc, "delimiter": delimiter, "total_data_rows": total_data_rows, "truncated": total_data_rows > max_full_rows, "table_json": t_json},  # 扩展元数据
        )
        md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_tbl, ""])  # 输出锚点与表
        body = "\n".join(md_lines).strip()  # 合并正文
        elapsed = time.perf_counter() - t0  # 耗时
        stats = {"total_data_rows": total_data_rows, "cols": t_json["col_count"], "encoding": detected_enc, "delimiter": delimiter, "truncated": total_data_rows > max_full_rows}  # 统计指标
        pages = [ParsedPage(page_num=1, blocks=[blk])]  # 逻辑页
        fm = self.build_frontmatter(file_path, rel_src, body, stats, elapsed, extra={"source_encoding": detected_enc})  # 文档头
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 路径
            content_list_path=cl_rel,  # content_list 路径
            assets_dir="",  # 无图
            total_units=1,  # 单单元
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 状态成功
            frontmatter=fm,  # 文档头
            pages=pages,  # 逻辑页
            stats=stats,  # 统计
        )


# ==============================================================================
# 5. EPUB (.epub) 电子书 OPF Spine 顺序安全解析器（P1 新增）
# ==============================================================================


class EPUBDocumentParser(BaseDocumentParser):  # 基于 OPF Spine 阅读顺序的 EPUB 电子书解析器（带 Zip-Slip 防护）
    """EPUB (.epub) 电子书解析器：严格按 META-INF/container.xml -> OPF spine 章节顺序抽取正文与表格。"""  # 类文档字符串

    doc_type = "epub"  # 源格式标识
    parser_name = "epub_spine_parser_v3.0"  # 引擎版本号

    def parse(  # 严格按 OPF Spine 顺序解析 EPUB 全部章节
        self,  # 当前解析器实例
        file_path: Path,  # 原始 .epub 路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        **kwargs: Any,  # 扩展参数
    ) -> ParsedDocumentResult:  # 返回交付对象
        """按 OPF spine 顺序解析 EPUB 各章 XHTML 正文与表格，并原子双轨收敛为同构 Markdown 与 content_list.json。"""  # 方法文档字符串
        if BeautifulSoup is None:
            require_dependency("bs4", "beautifulsoup4", feature="EPUB 电子书章节解析")
        t0 = time.perf_counter()
        out_md_path, _, _, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)

        book_title = file_path.stem
        spine_items: list[tuple[str, bytes]] = []  # 收集按正确阅读顺序排列的 (章节名, XHTML 字节)
        with zipfile.ZipFile(file_path, "r") as zf:  # 安全打开 EPUB ZIP 容器
            names = set(zf.namelist())  # 归档条目全集
            opf_path = ""  # 定位 OPF 清单路径
            if "META-INF/container.xml" in names:  # 按 EPUB 标准读取 container.xml
                c_root = ET.fromstring(zf.read("META-INF/container.xml"))  # 解析容器描述
                for rf in c_root.iter():  # 查找 rootfile 节点
                    if _strip_xml_ns(rf.tag) == "rootfile" and rf.attrib.get("full-path"):  # 命中 OPF 路径声明
                        opf_path = rf.attrib["full-path"]  # 提取 OPF 相对路径
                        break  # 找到即停
            if not opf_path:  # 兜底扫描首个 .opf 文件
                opf_path = next((n for n in sorted(names) if n.endswith(".opf")), "")  # 兜底定位

            if opf_path and opf_path in names:  # 按 OPF manifest + spine 解析严格章节阅读顺序
                opf_dir = str(Path(opf_path).parent)  # OPF 所在相对目录前缀
                opf_root = ET.fromstring(zf.read(opf_path))  # 解析 OPF XML
                manifest: dict[str, str] = {}  # id -> href 映射表
                spine_ids: list[str] = []  # spine 有序 idref 列表
                for el in opf_root.iter():  # 遍历 OPF 节点
                    ltag = _strip_xml_ns(el.tag)  # 剥离命名空间
                    if ltag == "title" and (el.text or "").strip() and book_title == file_path.stem:  # 提取电子书元数据书名
                        book_title = clean_text(el.text or "")  # 采纳真实书名
                    elif ltag == "item" and el.attrib.get("id") and el.attrib.get("href"):  # 收集 manifest 资源条目
                        manifest[el.attrib["id"]] = el.attrib["href"]  # 映射 id 到相对 href
                    elif ltag == "itemref" and el.attrib.get("idref"):  # 收集 spine 阅读顺序引用
                        spine_ids.append(el.attrib["idref"])  # 按书脊顺序追加
                for sid in spine_ids:  # 按 spine 顺序读取每个章节文件（内置路径穿越安全校验）
                    href = manifest.get(sid, "")  # 查得章节路径
                    if not href:  # 缺失跳过
                        continue  # 继续
                    rel_member = str(Path(opf_dir) / href).lstrip("./") if opf_dir not in ("", ".") else href  # 拼装容器内路径
                    # 使用纯逻辑目录执行 Zip-Slip 校验，拒绝含 '../' 越界的恶意 EPUB 条目
                    _ = safe_resolve_under(Path("/epub_sandbox"), rel_member)  # 延续当前语句参数与表达式配置
                    if rel_member in names:  # 章节条目存在时读取字节
                        spine_items.append((Path(rel_member).stem, zf.read(rel_member)))  # 追加章节

        pages: list[ParsedPage] = []  # 按章组织逻辑页
        md_lines: list[str] = [f"# {book_title}", ""]  # 一级书名标题
        stats = {"chapters": 0, "paragraphs": 0, "tables": 0}  # 统计指标
        c_tbl = 0  # 表格编号

        for ch_idx, (ch_stem, ch_bytes) in enumerate(spine_items, start=1):  # 逐章将 XHTML 转为同构 Markdown
            html_str, _ = _decode_bytes_smart(ch_bytes)  # 解码章节 XHTML
            soup = BeautifulSoup(html_str, "lxml")  # 解析 DOM
            for noise in soup.find_all(NOISE_HTML_TAGS):  # 剥除脚本与样式
                noise.decompose()  # 销毁噪声
            body_el = soup.body or soup  # 正文容器
            h_el = body_el.find(["h1", "h2", "h3"])  # 优先取章内首标题
            ch_title = clean_text(h_el.get_text(" ", strip=True)) if h_el else ch_stem  # 章节名
            sec_path = f"{book_title} > 第 {ch_idx} 章: {ch_title}"  # 章节面包屑
            pg_blocks: list[ParsedBlock] = []  # 章内内容块
            md_lines.append(self.format_anchor("chapter", {"chapter_num": ch_idx, "title": ch_title, "section_path": sec_path}))  # 章节锚点
            md_lines.extend([f"## {ch_title}", ""])  # 二级章节标题
            stats["chapters"] += 1  # 章节计数 +1

            for el in body_el.find_all(["p", "table", "pre", "li"]):  # 顺序提取正文段落、表格与代码
                if el.name == "table":  # 章节表格展开
                    mat = _expand_html_table_tag(el)  # 展开合并单元格
                    md_t, t_json = matrix_to_markdown_and_json(mat)  # 转 GFM + table_json
                    if md_t:  # 非空表落盘
                        c_tbl += 1  # 表编号 +1
                        stats["tables"] += 1  # 表格数 +1
                        blk = ParsedBlock(block_id=f"epub_c{ch_idx:02d}_table_{c_tbl:02d}", block_type="table", page_num=ch_idx, bbox=[0, 0, 0, 0], markdown=md_t, section_path=sec_path, metadata={"table_json": t_json})  # 表格块
                        pg_blocks.append(blk)  # 入章列表
                        md_lines.extend([self.format_anchor("block", blk.to_anchor_dict()), md_t, ""])  # 输出表
                elif el.name == "pre":  # 代码块
                    code_t = clean_text(el.get_text(), preserve_indent=True)  # 保留缩进
                    if code_t:  # 非空代码
                        md_c = _adaptive_code_fence(code_t, "text")  # 自适应围栏
                        pg_blocks.append(ParsedBlock(block_id=f"epub_c{ch_idx:02d}_code_{len(pg_blocks)+1:02d}", block_type="code", page_num=ch_idx, bbox=[0, 0, 0, 0], markdown=md_c, section_path=sec_path))  # 代码块
                        md_lines.extend([md_c, ""])  # 输出代码
                else:  # 段落或列表项（跳过位于 table 内部的重复 <p>）
                    if el.find_parent("table") is not None:  # 避免重复输出表内文字
                        continue  # 跳过表内段落
                    txt = normalize_markdown_math(clean_text(el.get_text(" ", strip=True)))  # 清洗并统一公式
                    if txt:  # 有效正文
                        stats["paragraphs"] += 1  # 段落数 +1
                        prefix = "- " if el.name == "li" else ""  # 列表项加短横线
                        pg_blocks.append(ParsedBlock(block_id=f"epub_c{ch_idx:02d}_text_{len(pg_blocks)+1:02d}", block_type="text", page_num=ch_idx, bbox=[0, 0, 0, 0], markdown=f"{prefix}{txt}", section_path=sec_path))  # 文本块
                        md_lines.extend([f"{prefix}{txt}", ""])  # 输出正文
            pages.append(ParsedPage(page_num=ch_idx, unit_title=ch_title, blocks=pg_blocks))  # 封装章页

        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()  # 合成全书正文
        elapsed = time.perf_counter() - t0  # 耗时
        fm = self.build_frontmatter(file_path, rel_src, body, stats, elapsed, extra={"epub_title": book_title})  # 文档头
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 路径
            content_list_path=cl_rel,  # content_list 路径
            assets_dir="",  # 无图
            total_units=stats["chapters"],  # 章节总数
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok" if stats["chapters"] > 0 else "skipped_empty",  # 状态
            frontmatter=fm,  # 文档头
            pages=pages,  # 逻辑页列表
            stats=stats,  # 统计
        )


# ==============================================================================
# 6. 独立图片 (.png / .jpg / .webp) 视觉治理器（P1 新增，源自 ApeRAG image_parser.py）
# ==============================================================================


class ImageDocumentParser(BaseDocumentParser):  # 源自 ApeRAG image_parser.py：独立图片安全转 RGB PNG + VLM 转同构 Markdown
    """独立图片解析器（RGBA/CMYK 安全转白底 RGB + MD5 资产池去重 + VLM 视觉理解直出同构 Markdown）。"""  # 类文档字符串

    doc_type = "image"  # 源格式标识
    parser_name = "image_vlm_parser_v3.0"  # 引擎版本号

    def parse(  # 归档单张独立业务架构图/白板照并经 VLM 转为可检索同构 Markdown
        self,  # 当前解析器实例
        file_path: Path,  # 原始图片路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        vlm_describer: Callable[[bytes, str], str] | None = None,  # 可选 VLM 读图回调
        **kwargs: Any,  # 扩展参数
    ) -> ParsedDocumentResult:  # 返回交付对象
        """将独立图片规范化为白底 RGB PNG 存入 MD5 资产池，并调用 VLM 生成高密度语义描述收敛为同构 Markdown。"""  # 方法文档字符串
        t0 = time.perf_counter()  # 计时起点
        out_md_path, assets_dir, assets_rel_prefix, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)  # 规划路径
        asset_pool = self.create_asset_pool(assets_dir, assets_rel_prefix)  # MD5 内容寻址资产池

        if Image is None:
            require_dependency("PIL.Image", "pillow", feature="独立图片视觉解析")
        raw_bytes = file_path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            orig_mode, w, h = im.mode, im.width, im.height

        pagination_info: dict[str, Any] | None = None
        if h > 2400 and (h / max(w, 1)) > 2.5:
            plan = slice_tall_image(file_path, assets_dir / "slices", max_slice_height=1600, overlap_px=120)
            pagination_info = {"slice_count": len(plan.slices), "max_slice_height": plan.max_slice_height}

        part, _ = asset_pool.register_image(raw_bytes, name_hint=file_path.stem, convert_to_png=True)  # 安全合成白底 RGB PNG 并原子落盘
        png_disk = (assets_dir / Path(part.rel_path).name).read_bytes()  # 读取规整后的 PNG 字节送 VLM
        vlm_desc = vlm_describer(png_disk, f"独立业务图片：{file_path.name}") if vlm_describer else "（未挂载 VLM 模型，已安全归档为白底 RGB PNG 视觉资产）"  # 调用 VLM 提取结构化语义
        part.vlm_description = vlm_desc  # 回写资产池

        md_img = f"![{file_path.stem}]({part.rel_path})\n\n{format_vlm_blockquote('独立图像 VLM 视觉理解', vlm_desc)}"  # 组装 Markdown 正文
        blk = ParsedBlock(  # 构造图像语义块
            block_id="image_main_001",  # 唯一 ID
            block_type="image",  # 语义类型
            page_num=1,  # 逻辑页
            bbox=[0.0, 0.0, float(w), float(h)],  # 图片物理尺寸框
            markdown=md_img,  # 正文
            section_path=file_path.stem,  # 根路径
            crop_image_path=part.rel_path,  # 相对路径
            asset_uri=part.to_uri(),  # MD5 URI
            metadata={"orig_mode": orig_mode, "width": w, "height": h, "vlm_description": vlm_desc, **({"pagination": pagination_info} if pagination_info else {})},
        )
        body = f"# {file_path.stem}\n\n{self.format_anchor('block', blk.to_anchor_dict())}\n{md_img}"  # 组装完整同构正文
        elapsed = time.perf_counter() - t0  # 耗时
        stats = {"width": w, "height": h, "orig_mode": orig_mode, "vlm_enriched": bool(vlm_describer)}  # 统计指标
        pages = [ParsedPage(page_num=1, page_width=float(w), page_height=float(h), blocks=[blk])]  # 封装页
        fm = self.build_frontmatter(file_path, rel_src, body, stats, elapsed, assets_rel_prefix=assets_rel_prefix)  # 文档头
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 路径
            content_list_path=cl_rel,  # content_list 路径
            assets_dir=f"{self.doc_type}/{assets_rel_prefix}",  # 资产目录
            total_units=1,  # 单单元
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 状态成功
            frontmatter=fm,  # 文档头
            pages=pages,  # 逻辑页
            stats=stats,  # 统计
        )


# ==============================================================================
# 7. MarkItDown 长尾通用兜底解析器（P1 新增，源自 ApeRAG markitdown_parser.py）
# ==============================================================================


class MarkItDownFallbackParser(BaseDocumentParser):  # 源自 ApeRAG：面向长尾格式（RTF/兜底文本）的 MarkItDown 通用转换引擎
    """通用长尾格式兜底解析器（封装 Microsoft MarkItDown，支持 RTF 及各类兜底文档，失败抛出 FallbackError）。"""  # 类文档字符串

    doc_type = "misc"  # 归类为长尾通用格式目录
    parser_name = "markitdown_fallback_v3.0"  # 引擎版本号

    def parse(  # 调用 MarkItDown 将长尾文档转换为 Markdown 并收敛落盘
        self,  # 当前解析器实例
        file_path: Path,  # 待解析源路径
        raw_root: Path,  # 原始根目录
        output_root: Path,  # 治理输出根目录
        **kwargs: Any,  # 扩展参数
    ) -> ParsedDocumentResult:  # 返回标准交付对象
        """优先尝试 MarkItDown 转换；针对 RTF 附带纯 Python 控制字剥离兜底，保障零外部工具也能稳定提取正文。"""  # 方法文档字符串
        t0 = time.perf_counter()  # 计时起点
        out_md_path, _, _, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)  # 规划输出路径
        md_text = ""  # 初始化抽取正文
        engine_used = "markitdown"  # 记录实际生效的子引擎
        try:  # 优先调用 Microsoft markitdown 通用解析库
            from markitdown import MarkItDown  # 延迟导入避免在未安装环境下阻断其余模块加载

            md_conv = MarkItDown()  # 实例化 MarkItDown 转换器
            res = md_conv.convert(str(file_path))  # 执行通用转换
            md_text = clean_text(getattr(res, "text_content", "") or "")  # 清洗转换结果
        except Exception:  # MarkItDown 无法解析当前长尾格式（如简单 RTF）时尝试轻量纯文本清洗兜底
            md_text = ""  # 交由下方 RTF 轻量解析器处理

        # 若为 RTF 文件且 MarkItDown 未抽到有效文本或原样输出了 {\rtf 控制词，则用轻量纯 Python RTF 清洗器还原正文
        if (not md_text or md_text.startswith("{\\rtf")) and file_path.read_bytes()[:6].startswith(b"{\\rtf"):  # 延续复合条件或推导式逻辑
            raw_rtf, _ = _decode_bytes_smart(file_path.read_bytes())  # 读取 RTF 源码
            # 解码 RTF Unicode 转义 \uNNNN? 与标准控制词，还原干净中英文正文
            decoded_u = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m.group(1)) & 0xFFFF), raw_rtf)  # 还原 Unicode 码点转义
            no_groups = re.sub(r"\{\\\*?[^{}]*\}", " ", decoded_u)  # 剥离字体表/样式表等元信息花括号组
            no_ctrl = re.sub(r"\\par\b", "\n", no_groups)  # 将 \par 还原为换行
            no_ctrl = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", no_ctrl)  # 剥离其余 RTF 格式控制词
            md_text = clean_text(no_ctrl.replace("{", "").replace("}", ""))  # 清理残余花括号并做标准空白清洗
            engine_used = "pure_python_rtf_fallback"  # 标记采用纯 Python RTF 兜底

        if len(md_text) < 10:  # 无法提取任何有效正文时抛出标准降级异常
            raise make_fallback_error(f"MarkItDown 无法从长尾文件 {file_path.name} 提取有效正文。", engine=self.parser_name, reason="empty_markitdown_output")  # 触发回退

        body = f"# {file_path.stem}\n\n{normalize_markdown_math(md_text)}"  # 补齐一级标题与公式规范化
        elapsed = time.perf_counter() - t0  # 耗时
        blk = ParsedBlock(block_id="misc_main_001", block_type="text", page_num=1, bbox=[0, 0, 0, 0], markdown=body, section_path=file_path.stem, metadata={"sub_engine": engine_used})  # 封装主块
        pages = [ParsedPage(page_num=1, blocks=[blk])]  # 逻辑页
        stats = {"char_count": len(md_text), "sub_engine": engine_used}  # 统计
        fm = self.build_frontmatter(file_path, rel_src, body, stats, elapsed, extra={"sub_engine": engine_used})  # 文档头
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)  # 原子双轨落盘
        return ParsedDocumentResult(  # 返回交付对象
            doc_id=fm["doc_id"],  # 文档 ID
            source_path=rel_src,  # 相对源路径
            doc_type=self.doc_type,  # 格式
            output_md_path=str(out_md_path.relative_to(output_root)),  # MD 路径
            content_list_path=cl_rel,  # content_list 路径
            assets_dir="",  # 无图
            total_units=1,  # 单单元
            elapsed_seconds=round(elapsed, 3),  # 耗时
            governance_status="ok",  # 状态成功
            frontmatter=fm,  # 文档头
            pages=pages,  # 逻辑页
            stats=stats,  # 统计
        )


__all__ = [
    "CSVTSVDocumentParser",
    "EPUBDocumentParser",
    "HTMLDocumentParser",
    "ImageDocumentParser",
    "MarkItDownFallbackParser",
    "MarkdownNormalizer",
    "XMLDocumentParser",
]
