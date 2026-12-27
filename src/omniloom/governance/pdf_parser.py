r"""PDF 知识治理核心解析器（视觉版面大模型主力 + 双栏/表格感知离线保底两级架构）。

核心设计：
1. 主力引擎 `PaddleOCRVLParser`（适配 `ModelClientProtocol.parse_with_paddle_ocr` + `chat_with_image`）：
   - 同时兼容标准 `omniloom.contracts.OCRResult` 与结构化版面字典，天然通吃复杂科研公式、双栏/双语排版、无竖线三线表、扫描件与混排图表；
   - **防吞字安全护栏**：毫秒级比对本地 PyMuPDF 原生文本基线覆盖率，云端丢字 >= 30% 时立即抛 `FallbackError`；
   - **真实 PDF 物理坐标 `bbox` 回绑**：将视觉模型像素框精确换算为 PDF 点坐标（pt）写入 `ParsedBlock` 与锚点；
   - **跨页页眉/页脚/页码/边注去噪**：结合视觉标签与跨页边距重复签名精准去噪；
   - **公式与表格规范化**：行内 `$...$` 规整、`formula_number` 合并为 `\tag{N}`、HTML 表格展开 `rowspan`/`colspan` 转 GFM 表；
   - **跨页续表自动拼接 + 退化架构图自愈 + MD5 资产池 + VLM 语义理解**；
2. 离线保底引擎 `PDFPlainFallbackParser`：
   - 零 API 密钥、纯本地运行；内置 **双栏自动检测与双栏阅读序排序**（通栏顶部 -> 左栏 -> 右栏 -> 通栏底部）；
   - 优先使用 `pdfplumber`（缺失时自动回退 PyMuPDF 内置 `find_tables()`）提取有线表格并支持跨页合并；
   - 极端坏文件自动回退 `pypdf` 纯文本抽取，并支持 `max_pages` 页数上限控制与 `ExecutionLease` 超时守卫。
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from omniloom.contracts import ModelClientProtocol, OCRResult
from omniloom.errors import ConfigurationError, LeaseExpiredError

from .base_parser import BaseDocumentParser
from .models import ParsedBlock, ParsedDocumentResult, ParsedPage, make_fallback_error
from .postprocessor import llm_merge_cross_page_table_cells, llm_reconstruct_title_hierarchy
from .text_utils import (
    check_replacement_safety,
    clean_text,
    format_vlm_blockquote,
    has_math_content,
    import_pymupdf,
    matrix_to_markdown_and_json,
    merge_cross_page_tables,
    normalize_kangxi_radicals,
    normalize_markdown_math,
    require_dependency,
    strip_invisible_controls,
)

logging.getLogger("pdfminer").setLevel(logging.ERROR)

try:
    import pdfplumber as _pdfplumber
except ImportError:  # pragma: no cover - 精简环境无 pdfplumber 时自动回退 PyMuPDF 表格提取
    _pdfplumber = None

_NOISE_BLOCK_LABELS = {"number", "page_number", "aside_text", "header_image", "footer_image"}
_HEADING_BLOCK_LABELS = {"doc_title", "paragraph_title", "title", "section_title", "content_title"}
_VISUAL_BLOCK_LABELS = {"image", "chart", "figure", "seal"}
_CAPTION_BLOCK_LABELS = {"figure_title", "table_title", "chart_title", "caption"}
_PURE_PAGE_NUM_RE = re.compile(r"^(?:第\s*\d+\s*页(?:\s*/\s*共\s*\d+\s*页)?|\d+\s*/\s*\d+|-\s*\d+\s*-|\d{1,4})$")
_IMG_KEY_BOX_RE = re.compile(r"_box_(\d+)_(\d+)_(\d+)_(\d+)")


def is_paddle_client_configured(client: Any) -> bool:
    """判断传入的 `ModelClientProtocol`（或兼容客户端）是否具备调用 PaddleOCR 的凭据。"""
    if client is None or not hasattr(client, "parse_with_paddle_ocr"):
        return False
    cfg = getattr(client, "config", None)
    if cfg is not None and hasattr(cfg, "paddle_ocr_token"):
        return bool(cfg.paddle_ocr_token)
    if hasattr(client, "paddle_token"):
        return bool(client.paddle_token)
    # 遵循 ModelClientProtocol 的自定义或 Mock 客户端默认允许调用
    return True


def normalize_ocr_result(res: OCRResult | dict[str, Any], *, default_model: str = "") -> dict[str, Any]:
    """统一解包 `omniloom.contracts.OCRResult` 或原始字典，屏蔽不同客户端返回结构差异。"""
    if isinstance(res, OCRResult):
        meta = dict(res.meta or {})
        full_md = str(res.full_markdown or "").strip()
        actual_model = str(res.model or default_model)
        pages_md: list[str] = list(meta.get("pages_markdown") or [])
        pages_images: list[dict[str, str]] = list(meta.get("pages_images") or [])
        pages_blocks: list[list[dict[str, Any]]] = list(meta.get("pages_blocks") or [])
        pages_sizes: list[tuple[int, int]] = [
            (int(s[0]), int(s[1])) for s in (meta.get("pages_sizes") or []) if isinstance(s, (list, tuple)) and len(s) >= 2
        ]

        # 若 meta 未平铺逐页列表，则从标准化 OCRResult.pages 列表中提取
        if res.pages and not (pages_md or pages_blocks):
            for pg in res.pages:
                if not isinstance(pg, dict):
                    continue
                md_field = pg.get("markdown")
                if isinstance(md_field, dict):
                    md_txt = str(md_field.get("text", "") or "")
                    imgs = dict(md_field.get("images") or pg.get("images") or {})
                else:
                    md_txt = str(md_field or pg.get("text") or "")
                    imgs = dict(pg.get("images") or {})
                pruned = pg.get("prunedResult") if isinstance(pg.get("prunedResult"), dict) else {}
                blks = list(pg.get("blocks") or pg.get("parsing_res_list") or pruned.get("parsing_res_list") or [])
                w = int(pg.get("width") or pruned.get("width") or 0)
                h = int(pg.get("height") or pruned.get("height") or 0)
                pages_md.append(md_txt)
                pages_images.append(imgs)
                pages_blocks.append(blks)
                pages_sizes.append((w, h))

        if not pages_md and full_md:
            pages_md = [full_md]
        return {
            "model": actual_model,
            "full_markdown": full_md,
            "pages_markdown": pages_md,
            "pages_images": pages_images,
            "pages_blocks": pages_blocks,
            "pages_sizes": pages_sizes,
            "fallback_triggered": bool(res.fallback_triggered),
        }

    # 字典风格返回兜底适配
    full_md = str(res.get("full_markdown", "") or "").strip()
    pages_md = list(res.get("pages_markdown") or ([full_md] if full_md else []))
    pages_images = list(res.get("pages_images") or [])
    pages_blocks = list(res.get("pages_blocks") or [])
    pages_sizes = [
        (int(s[0]), int(s[1])) for s in (res.get("pages_sizes") or []) if isinstance(s, (list, tuple)) and len(s) >= 2
    ]
    return {
        "model": str(res.get("model") or default_model),
        "full_markdown": full_md,
        "pages_markdown": pages_md,
        "pages_images": pages_images,
        "pages_blocks": pages_blocks,
        "pages_sizes": pages_sizes,
        "fallback_triggered": bool(res.get("fallback_triggered", False)),
    }


def _clean_prose_segment(seg: str) -> str:
    """将云端 OCR 偶发输出的 `\\textit{...}` / `\\textbf{...}` 还原为 Markdown 样式并折叠多余空格。"""
    seg = re.sub(r"\\textit\{([^{}]+)\}", r"*\1*", seg)
    seg = re.sub(r"\\textbf\{([^{}]+)\}", r"**\1**", seg)
    return re.sub(r"[ \t]{2,}", " ", seg)


def _normalize_cloud_markdown_math(text: str) -> str:
    """状态机规范化云端 Markdown 数学公式：剥离行内 `$...$` 首尾空格，规范 `$$` 块级公式独占成段。"""
    if not text:
        return ""
    s = strip_invisible_controls(normalize_kangxi_radicals(text)).replace("\r\n", "\n").replace("\r", "\n")
    s = normalize_markdown_math(s)
    s = re.sub(r"[ \t]*\$\$[ \t]*([^\n$]+?)[ \t]*\$\$[ \t]*", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", s)

    out_lines: list[str] = []
    in_display_block = False
    for line in s.split("\n"):
        stripped = line.strip()
        if stripped == "$$":
            in_display_block = not in_display_block
            out_lines.append("$$")
            continue
        if in_display_block:
            out_lines.append(stripped)
            continue
        if "$" not in line:
            out_lines.append(_clean_prose_segment(line))
            continue

        parts: list[str] = []
        i, n = 0, len(line)
        while i < n:
            if line[i] == "$" and (i == 0 or line[i - 1] != "\\"):
                if i + 1 < n and line[i + 1] == "$":
                    parts.append("$$")
                    i += 2
                    continue
                j = i + 1
                while j < n:
                    if line[j] == "$" and line[j - 1] != "\\":
                        if j + 1 < n and line[j + 1] == "$":
                            j += 2
                            continue
                        break
                    j += 1
                if j < n:
                    inner = line[i + 1 : j].strip()
                    parts.append(f"${inner}$" if inner else "")
                    i = j + 1
                    continue
            k = i
            while k < n:
                if line[k] == "$" and (k == 0 or line[k - 1] != "\\") and not (k + 1 < n and line[k + 1] == "$"):
                    break
                k += 1
            if k == i:
                parts.append(line[i])
                i += 1
            else:
                parts.append(_clean_prose_segment(line[i:k]))
                i = k
        out_lines.append("".join(parts).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()


def _attach_formula_tag(formula_md: str, number_text: str) -> str:
    """将云端拆分出的公式编号块（如 `(1)`）以内嵌 `\\tag{1}` 形式并入块级公式。"""
    m = re.fullmatch(r"\(?([A-Za-z0-9.\-]+)\)?", number_text.strip())
    if not m or r"\tag{" in formula_md:
        return formula_md
    tag_val = m.group(1)
    lines = formula_md.strip().splitlines()
    if len(lines) >= 3 and lines[0].strip() == "$$" and lines[-1].strip() == "$$":
        body = "\n".join(lines[1:-1]).rstrip()
        return f"$$\n{body} \\tag{{{tag_val}}}\n$$"
    return formula_md


def _expand_html_table_to_matrix(table_html: str) -> list[list[str]]:
    """使用 BeautifulSoup 展开 HTML `<table>` 的 `rowspan`/`colspan` 合并单元格并规整单元格公式。"""
    bs4_mod = require_dependency("bs4", "beautifulsoup4", feature="HTML 表格展开")
    soup = bs4_mod.BeautifulSoup(table_html, "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return []
    grid: list[list[str | None]] = []
    for r_idx, tr in enumerate(tbl.find_all("tr")):
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for cell in tr.find_all(["th", "td"]):
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            try:
                rs = max(1, int(cell.get("rowspan", 1) or 1))
            except (TypeError, ValueError):
                rs = 1
            try:
                cs = max(1, int(cell.get("colspan", 1) or 1))
            except (TypeError, ValueError):
                cs = 1
            raw_cell = cell.get_text(" ", strip=True)
            val = clean_text(_normalize_cloud_markdown_math(raw_cell))
            for dr in range(rs):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                while len(grid[r_idx + dr]) < c_idx + cs:
                    grid[r_idx + dr].append(None)
                for dc in range(cs):
                    grid[r_idx + dr][c_idx + dc] = val if (dr == 0 and dc == 0) else (val if r_idx == 0 else "")
            c_idx += cs
    max_cols = max((len(r) for r in grid), default=0)
    if max_cols == 0:
        return []
    return [
        [str(r[c] or "") if c < len(r) else "" for c in range(max_cols)]
        for r in grid
        if any(str(x or "").strip() for x in r)
    ]


def _pixel_bbox_to_pdf_bbox(
    px_bbox: list[Any] | None,
    img_w: int,
    img_h: int,
    pdf_w: float,
    pdf_h: float,
) -> list[float]:
    """将视觉模型像素坐标 `[x0, y0, x1, y1]` 按比例映射回 PDF 物理点坐标（pt）。"""
    if not px_bbox or len(px_bbox) < 4 or img_w <= 0 or img_h <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    sx = pdf_w / float(img_w)
    sy = pdf_h / float(img_h)
    x0 = max(0.0, min(pdf_w, float(px_bbox[0]) * sx))
    y0 = max(0.0, min(pdf_h, float(px_bbox[1]) * sy))
    x1 = max(x0, min(pdf_w, float(px_bbox[2]) * sx))
    y1 = max(y0, min(pdf_h, float(px_bbox[3]) * sy))
    return [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


def _normalize_chrome_signature(text: str) -> str:
    """将页眉/页脚候选文本归一化为跨页去重签名（数字替换为 `#`）。"""
    compact = re.sub(r"\s+", "", clean_text(text))
    return re.sub(r"\d+", "#", compact).lower()


def _collect_repeated_chrome_sigs(
    pages_blocks: list[list[dict[str, Any]]],
    pages_sizes: list[tuple[int, int]],
) -> set[str]:
    """统计所有页面顶/底 10% 边距内短文本的跨页频次，出现 `>= 2` 页即认定为页眉/页脚噪声。"""
    sig_pages: dict[str, set[int]] = {}
    for p_idx, blks in enumerate(pages_blocks, 1):
        _, img_h = pages_sizes[p_idx - 1] if p_idx - 1 < len(pages_sizes) else (0, 0)
        if img_h <= 0:
            continue
        for blk in blks:
            lb = str(blk.get("block_label", "")).lower()
            bb = blk.get("block_bbox")
            txt = str(blk.get("block_content", "") or "").strip()
            if not bb or len(bb) < 4 or not txt or len(txt) > 90:
                continue
            y0_r, y1_r = float(bb[1]) / img_h, float(bb[3]) / img_h
            if y1_r <= 0.10 or y0_r >= 0.90 or lb == "header":
                sig = _normalize_chrome_signature(txt)
                if sig:
                    sig_pages.setdefault(sig, set()).add(p_idx)
    return {sig for sig, pset in sig_pages.items() if len(pset) >= 2}


def _strip_trailing_chrome_lines(text: str, chrome_sigs: set[str]) -> str:
    """从文本块末尾剥离孤立纯页码行或跨页重复页眉/页脚行。"""
    lines = text.splitlines()
    while lines:
        tail = lines[-1].strip()
        if not tail:
            lines.pop()
            continue
        sig = _normalize_chrome_signature(tail)
        if _PURE_PAGE_NUM_RE.fullmatch(tail) or (len(tail) <= 60 and sig in chrome_sigs):
            lines.pop()
            continue
        break
    return "\n".join(lines).strip()


def _infer_heading_level(title: str, block_label: str) -> int:
    """结合视觉标签与中英文章节编号推断 H2..H6 标题层级（保留唯一 H1 给文档主标题）。"""
    t = title.strip()
    if block_label == "doc_title":
        return 2
    if re.match(r"^\d+\.\d+\.\d+(?:\.\d+)?(?:\s+|(?=[\u4e00-\u9fffA-Za-z]))", t):
        return 4
    if re.match(r"^\d+\.\d+(?:\s+|(?=[\u4e00-\u9fffA-Za-z]))", t):
        return 3
    if re.match(r"^(?:[一二三四五六七八九十]+[、.]|第[一二三四五六七八九十0-9]+[章节部篇]|\d+(?:\.\s+|\s+[A-Z\u4e00-\u9fff]))", t):
        return 2
    return 2


def _match_cloud_image_url(
    px_bbox: list[Any] | None,
    page_images: dict[str, str],
) -> str | None:
    """按像素边界框精确或最高 IoU（>= 0.70）匹配云端 `markdown.images` 签名下载 URL。"""
    if not px_bbox or len(px_bbox) < 4 or not page_images:
        return None
    bx0, by0, bx1, by1 = (float(v) for v in px_bbox[:4])
    exact_suffix = f"_box_{int(round(bx0))}_{int(round(by0))}_{int(round(bx1))}_{int(round(by1))}."
    for k, url in page_images.items():
        if exact_suffix in k:
            return url
    best_url: str | None = None
    best_iou = 0.0
    area_b = max(1.0, (bx1 - bx0) * (by1 - by0))
    for k, url in page_images.items():
        m = _IMG_KEY_BOX_RE.search(k)
        if not m:
            continue
        kx0, ky0, kx1, ky1 = (float(m.group(idx)) for idx in range(1, 5))
        iw = max(0.0, min(bx1, kx1) - max(bx0, kx0))
        ih = max(0.0, min(by1, ky1) - max(by0, ky0))
        inter = iw * ih
        if inter <= 0.0:
            continue
        union = area_b + max(1.0, (kx1 - kx0) * (ky1 - ky0)) - inter
        iou = inter / max(1.0, union)
        if iou > best_iou:
            best_iou = iou
            best_url = url
    return best_url if best_iou >= 0.70 else None


class PaddleOCRVLParser(BaseDocumentParser):
    """PDF 视觉版面大模型主力解析器：真实 bbox 回绑 + 跨页合表 + 页眉去噪 + 退化图自愈 + 吞字护栏。"""

    doc_type = "pdf"
    parser_name = "paddleocr_vl_cloud_v3.2"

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
        cfg = getattr(client, "config", None)
        default_model = (
            getattr(cfg, "paddle_ocr_vl_model", None)
            or getattr(client, "paddle_vl_model", None)
            or "PaddleOCR-VL-1.8"
        )
        self.model = model or str(default_model)
        self.max_pages = max_pages
        self.pending_fallback_s = pending_fallback_s
        self.max_wait_s = max_wait_s

    def parse(
        self,
        file_path: Path,
        raw_root: Path,
        output_root: Path,
        vlm_describer: Callable[[bytes, str], str] | None = None,
        llm_client: Any | None = None,
        max_vlm_calls_per_doc: int = 24,
        enable_title_leveling: bool = False,
        max_pages: int | None = None,
        lease: Any | None = None,
        **_: Any,
    ) -> ParsedDocumentResult:
        """调用视觉版面大模型解析 PDF，执行吞字护栏、跨页合表、页眉去噪、退化图自愈与双轨原子落盘。"""
        if not is_paddle_client_configured(self.model_client):
            raise make_fallback_error(
                "未配置 PaddleOCR 视觉模型凭据，自动降级至离线 PDF 保底解析器。",
                engine=self.parser_name,
                reason="unconfigured",
            )

        pymupdf = import_pymupdf(feature="PDF 视觉解析基线与按框重裁")
        t0 = time.perf_counter()
        out_md_path, assets_dir, assets_rel_prefix, rel_src = self.resolve_output_paths(
            file_path, raw_root, output_root, create_assets_dir=False
        )
        asset_pool = self.create_asset_pool(assets_dir, assets_rel_prefix)

        pdf_doc = pymupdf.open(str(file_path))
        total_pages = len(pdf_doc)
        effective_max_pages = min(self.max_pages, max_pages) if max_pages else self.max_pages
        if total_pages > effective_max_pages:
            pdf_doc.close()
            raise make_fallback_error(
                f"文档共 {total_pages} 页超过云端作业上限（{effective_max_pages} 页），自动降级至本地兜底解析器。",
                engine=self.parser_name,
                reason="max_pages_exceeded",
            )
        native_text = "\n".join(pdf_doc[i].get_text("text") or "" for i in range(total_pages))
        page_rects = [(float(pdf_doc[i].rect.width), float(pdf_doc[i].rect.height)) for i in range(total_pages)]

        try:
            if lease is not None:
                lease.check_timeout("paddle_ocr_submit")
            assert self.model_client is not None
            raw_res = self.model_client.parse_with_paddle_ocr(
                file_path_or_url=str(file_path),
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
                f"PaddleOCR 凭据未就绪，自动降级：{exc}",
                engine=self.parser_name,
                reason="unconfigured",
                cause=exc,
            ) from exc
        except Exception as exc:
            pdf_doc.close()
            raise make_fallback_error(
                f"云端视觉版面模型解析异常，自动降级：{exc}",
                engine=self.parser_name,
                reason="cloud_error",
                cause=exc,
            ) from exc

        res = normalize_ocr_result(raw_res, default_model=self.model)
        cloud_full_md = res["full_markdown"]
        pages_md: list[str] = res["pages_markdown"]
        pages_images: list[dict[str, str]] = res["pages_images"]
        pages_blocks: list[list[dict[str, Any]]] = res["pages_blocks"]
        pages_sizes: list[tuple[int, int]] = res["pages_sizes"]
        actual_model = res["model"]

        is_safe, guard_report = check_replacement_safety(native_text, cloud_full_md)
        if not is_safe:
            pdf_doc.close()
            raise make_fallback_error(
                f"视觉模型吞字护栏触发（原生={guard_report['native_chars']}字, "
                f"模型={guard_report['external_chars']}字, 损失={guard_report['loss_ratio']:.1%}）",
                engine=self.parser_name,
                reason="safety_guard_failed",
            )

        vlm_budget_used = 0
        stats: dict[str, Any] = {
            "total_pages": total_pages,
            "pages_parsed": max(len(pages_blocks), len(pages_md)),
            "cloud_model": actual_model,
            "cloud_fallback_triggered": res["fallback_triggered"],
            "cloud_chars": len(cloud_full_md),
            "safety_guard_passed": True,
            "headings": 0,
            "chrome_blocks_removed": 0,
            "formula_tags_attached": 0,
            "raw_tables_detected": 0,
            "tables_converted": 0,
            "cross_page_table_merges": 0,
            "cell_level_merges": 0,
            "degenerate_diagrams_rescued": 0,
            "images_localized": 0,
            "images_vlm": 0,
            "title_hierarchy_reconstructed": False,
            "asset_dedup_saved": 0,
        }

        def _register_and_describe_visual(raw_bytes: bytes, page_num: int, hint_sec: str, kind_tag: str) -> str:
            nonlocal vlm_budget_used
            part, is_new = asset_pool.register_image(raw_bytes, name_hint=f"p{page_num:02d}_{kind_tag}")
            stats["images_localized"] += 1
            desc = part.vlm_description
            if is_new and vlm_describer is not None and vlm_budget_used < max_vlm_calls_per_doc:
                try:
                    png_disk = (assets_dir / Path(part.rel_path).name).read_bytes()
                    desc = vlm_describer(png_disk, f"{file_path.name} 第{page_num}页 {hint_sec or kind_tag}")
                    part.vlm_description = desc
                    vlm_budget_used += 1
                    stats["images_vlm"] += 1
                except Exception:
                    desc = ""
            vlm_quote = format_vlm_blockquote("PDF 图表 VLM 视觉理解", desc) if desc else ""
            return f"![{Path(part.rel_path).name}]({part.rel_path})" + (f"\n\n{vlm_quote}" if vlm_quote else "")

        page_items_map: dict[int, list[dict[str, Any]]] = {}
        raw_table_records: list[dict[str, Any]] = []

        try:
            with httpx.Client(timeout=30.0, follow_redirects=True) as http_cli:
                has_structured_blocks = any(bool(b_list) for b_list in pages_blocks)
                chrome_sigs = _collect_repeated_chrome_sigs(pages_blocks, pages_sizes) if has_structured_blocks else set()

                for p_idx in range(1, max(len(pages_blocks), len(pages_md)) + 1):
                    if lease is not None:
                        lease.check_timeout(f"paddle_page_{p_idx}")
                    pw, ph = page_rects[p_idx - 1] if p_idx <= total_pages else (595.0, 842.0)
                    img_w, img_h = pages_sizes[p_idx - 1] if p_idx - 1 < len(pages_sizes) else (0, 0)
                    p_imgs = pages_images[p_idx - 1] if p_idx - 1 < len(pages_images) else {}
                    p_blks = pages_blocks[p_idx - 1] if p_idx - 1 < len(pages_blocks) else []
                    items: list[dict[str, Any]] = []
                    last_heading_hint = ""

                    if p_blks:
                        for blk in p_blks:
                            lb = str(blk.get("block_label", "text")).lower()
                            px_bb = blk.get("block_bbox")
                            pdf_bb = _pixel_bbox_to_pdf_bbox(px_bb, img_w, img_h, pw, ph)
                            raw_content = str(blk.get("block_content", "") or "").strip()

                            if lb in _NOISE_BLOCK_LABELS:
                                stats["chrome_blocks_removed"] += 1
                                continue
                            y0_r = (pdf_bb[1] / ph) if ph > 0 else 0.0
                            y1_r = (pdf_bb[3] / ph) if ph > 0 else 1.0
                            sig = _normalize_chrome_signature(raw_content) if raw_content else ""
                            if lb == "header" and y1_r <= 0.12 and len(raw_content) <= 100:
                                stats["chrome_blocks_removed"] += 1
                                continue
                            if lb == "footer" and y0_r >= 0.90 and (
                                sig in chrome_sigs or _PURE_PAGE_NUM_RE.fullmatch(raw_content) or len(raw_content) <= 60
                            ):
                                stats["chrome_blocks_removed"] += 1
                                continue
                            if (
                                lb not in _VISUAL_BLOCK_LABELS
                                and lb != "table"
                                and len(raw_content) <= 90
                                and sig in chrome_sigs
                                and (y1_r <= 0.10 or y0_r >= 0.90)
                            ):
                                stats["chrome_blocks_removed"] += 1
                                continue

                            if lb == "formula_number":
                                if items and items[-1]["kind"] == "formula":
                                    prev_bb = items[-1]["bbox"]
                                    if prev_bb[3] >= pdf_bb[1] - 12.0 and pdf_bb[3] >= prev_bb[1] - 12.0:
                                        tagged = _attach_formula_tag(items[-1]["markdown"], raw_content)
                                        if tagged != items[-1]["markdown"]:
                                            items[-1]["markdown"] = tagged
                                            items[-1]["bbox"] = [
                                                min(prev_bb[0], pdf_bb[0]),
                                                min(prev_bb[1], pdf_bb[1]),
                                                max(prev_bb[2], pdf_bb[2]),
                                                max(prev_bb[3], pdf_bb[3]),
                                            ]
                                            stats["formula_tags_attached"] += 1
                                continue

                            if lb in _VISUAL_BLOCK_LABELS:
                                if px_bb and len(px_bb) >= 4 and ((px_bb[2] - px_bb[0]) < 50 or (px_bb[3] - px_bb[1]) < 35):
                                    continue
                                raw_b: bytes | None = None
                                img_url = _match_cloud_image_url(px_bb, p_imgs)
                                if img_url:
                                    try:
                                        resp_i = http_cli.get(img_url)
                                        if resp_i.status_code == 200 and len(resp_i.content) > 200:
                                            raw_b = resp_i.content
                                    except Exception:
                                        raw_b = None
                                if raw_b is None and p_idx <= total_pages and (pdf_bb[2] - pdf_bb[0]) >= 30.0 and (pdf_bb[3] - pdf_bb[1]) >= 25.0:
                                    clip_r = pymupdf.Rect(*pdf_bb) & pdf_doc[p_idx - 1].rect
                                    if clip_r.width >= 30.0 and clip_r.height >= 25.0:
                                        raw_b = pdf_doc[p_idx - 1].get_pixmap(dpi=150, clip=clip_r).tobytes("png")
                                if raw_b:
                                    chart_md = _register_and_describe_visual(raw_b, p_idx, last_heading_hint, kind_tag="cloud_fig")
                                    items.append({"kind": "chart", "page_num": p_idx, "bbox": pdf_bb, "markdown": chart_md})
                                continue

                            if lb == "table":
                                mat = _expand_html_table_to_matrix(raw_content) if "<table" in raw_content.lower() else []
                                unique_chars = sum(len(s) for s in {c.strip() for r in mat for c in r if c.strip()})
                                w_ratio = ((pdf_bb[2] - pdf_bb[0]) / pw) if pw > 0 else 0.0
                                h_ratio = ((pdf_bb[3] - pdf_bb[1]) / ph) if ph > 0 else 0.0
                                if len(mat) <= 1 and unique_chars < 60 and w_ratio >= 0.40 and h_ratio >= 0.30 and p_idx <= total_pages:
                                    clip_r = pymupdf.Rect(*pdf_bb) & pdf_doc[p_idx - 1].rect
                                    if clip_r.width >= 100.0 and clip_r.height >= 80.0:
                                        png_b = pdf_doc[p_idx - 1].get_pixmap(dpi=150, clip=clip_r).tobytes("png")
                                        rescued_md = _register_and_describe_visual(png_b, p_idx, last_heading_hint, kind_tag="rescued_diag")
                                        stats["degenerate_diagrams_rescued"] += 1
                                        items.append({"kind": "chart", "page_num": p_idx, "bbox": pdf_bb, "markdown": rescued_md})
                                        continue
                                if mat:
                                    tbl_slot_id = len(raw_table_records)
                                    stats["raw_tables_detected"] += 1
                                    raw_table_records.append(
                                        {
                                            "slot_id": tbl_slot_id,
                                            "page_num": p_idx,
                                            "item_idx": len(items),
                                            "bbox": pdf_bb,
                                            "page_width": pw,
                                            "page_height": ph,
                                            "matrix": mat,
                                        }
                                    )
                                    items.append({"kind": "table_slot", "slot_id": tbl_slot_id, "page_num": p_idx, "bbox": pdf_bb})
                                continue

                            if not raw_content:
                                continue

                            if lb in _HEADING_BLOCK_LABELS:
                                clean_h = clean_text(_normalize_cloud_markdown_math(raw_content))
                                if not clean_h:
                                    continue
                                lvl = _infer_heading_level(clean_h, lb)
                                last_heading_hint = clean_h
                                items.append({"kind": "heading", "page_num": p_idx, "bbox": pdf_bb, "level": lvl, "title": clean_h})
                                continue

                            if lb in {"display_formula", "formula", "equation"}:
                                f_md = _normalize_cloud_markdown_math(raw_content)
                                if f_md and not f_md.startswith("$$"):
                                    f_md = f"$$\n{f_md.strip('$').strip()}\n$$"
                                if f_md:
                                    items.append({"kind": "formula", "page_num": p_idx, "bbox": pdf_bb, "markdown": f_md})
                                continue

                            if lb in _CAPTION_BLOCK_LABELS:
                                cap_md = _normalize_cloud_markdown_math(raw_content)
                                if cap_md:
                                    items.append({"kind": "caption", "page_num": p_idx, "bbox": pdf_bb, "markdown": cap_md})
                                continue

                            norm_txt = _strip_trailing_chrome_lines(_normalize_cloud_markdown_math(raw_content), chrome_sigs)
                            if not norm_txt:
                                continue
                            blk_kind = "formula" if ("$" in norm_txt and has_math_content(norm_txt)) else "text"
                            items.append({"kind": blk_kind, "page_num": p_idx, "bbox": pdf_bb, "markdown": norm_txt})
                    else:
                        pg_raw = _normalize_cloud_markdown_math(pages_md[p_idx - 1] if p_idx - 1 < len(pages_md) else "")
                        for seg in [s.strip() for s in re.split(r"\n{2,}", pg_raw) if s.strip()]:
                            m_h = re.match(r"^(#{1,6})\s+(.+)$", seg)
                            if m_h and "\n" not in seg:
                                items.append(
                                    {
                                        "kind": "heading",
                                        "page_num": p_idx,
                                        "bbox": [0.0, 0.0, 0.0, 0.0],
                                        "level": max(2, min(6, len(m_h.group(1)))),
                                        "title": m_h.group(2).strip(),
                                    }
                                )
                            else:
                                items.append({"kind": "text", "page_num": p_idx, "bbox": [0.0, 0.0, 0.0, 0.0], "markdown": seg})

                    page_items_map[p_idx] = items
        finally:
            pdf_doc.close()

        # 跨页续表智能拼接
        slot_to_merged_table: dict[int, dict[str, Any]] = {}
        absorbed_slots: set[int] = set()
        if raw_table_records:
            page_table_payloads: list[dict[str, Any]] = []
            for rec in raw_table_records:
                p_items = page_items_map.get(rec["page_num"], [])
                idx_in_page = rec["item_idx"]
                bb = rec["bbox"]
                ph_cur = max(1.0, rec["page_height"])
                is_first_block = idx_in_page == 0
                is_last_block = idx_in_page == len(p_items) - 1
                is_at_top = is_first_block and (bb[1] <= ph_cur * 0.28)
                is_at_bottom = is_last_block and (bb[3] >= ph_cur * 0.62)
                if is_at_top and page_table_payloads and page_table_payloads[-1]["page_num"] == rec["page_num"] - 1:
                    prev_bb = page_table_payloads[-1]["bbox"]
                    overlap_x = max(0.0, min(bb[2], prev_bb[2]) - max(bb[0], prev_bb[0]))
                    min_w = max(1.0, min(bb[2] - bb[0], prev_bb[2] - prev_bb[0]))
                    if (overlap_x / min_w) < 0.50:
                        is_at_top = False
                page_table_payloads.append(
                    {
                        "slot_id": rec["slot_id"],
                        "page_num": rec["page_num"],
                        "bbox": bb,
                        "is_at_top": is_at_top,
                        "is_at_bottom": is_at_bottom,
                        "matrix": rec["matrix"],
                    }
                )

            def _cell_merge_cb(prev_r: list[str], cur_r: list[str]) -> tuple[list[str], bool]:
                return llm_merge_cross_page_table_cells(prev_r, cur_r, llm_client=llm_client)

            merged_tables = merge_cross_page_tables(page_table_payloads, cell_merge_fn=_cell_merge_cb)
            cursor_raw = 0
            for mt in merged_tables:
                n_pages_in_tbl = len(mt["merged_pages"])
                first_slot = page_table_payloads[cursor_raw]["slot_id"]
                slot_to_merged_table[first_slot] = mt
                if n_pages_in_tbl > 1:
                    stats["cross_page_table_merges"] += n_pages_in_tbl - 1
                    for k in range(1, n_pages_in_tbl):
                        absorbed_slots.add(page_table_payloads[cursor_raw + k]["slot_id"])
                stats["cell_level_merges"] += int(mt.get("cell_level_merges", 0))
                cursor_raw += n_pages_in_tbl

        # 可选 LLM 全局标题层级重构
        if enable_title_leveling and llm_client is not None:
            all_h_items = [it for p_idx in sorted(page_items_map) for it in page_items_map[p_idx] if it["kind"] == "heading"]
            if len(all_h_items) >= 3:
                h_payload = [{"index": idx, "title": it["title"], "level": it["level"]} for idx, it in enumerate(all_h_items)]
                rebuilt, did_rebuild = llm_reconstruct_title_hierarchy(h_payload, llm_client=llm_client, doc_title=file_path.stem)
                if did_rebuild and rebuilt:
                    for idx, it in enumerate(all_h_items):
                        if idx in rebuilt:
                            it["level"] = max(2, min(6, int(rebuilt[idx])))
                    stats["title_hierarchy_reconstructed"] = True

        # 渲染最终同构 Markdown 与 ParsedPage IR
        md_lines: list[str] = [f"# {file_path.stem}", ""]
        pages: list[ParsedPage] = []
        section_stack: list[tuple[int, str]] = [(1, file_path.stem)]

        for p_idx in sorted(page_items_map):
            pw, ph = page_rects[p_idx - 1] if p_idx <= total_pages else (595.0, 842.0)
            p_items = page_items_map[p_idx]
            pg_blocks: list[ParsedBlock] = []
            c_sec, c_tbl, c_blk = 0, 0, 0
            page_anchor_emitted = False

            def _ensure_page_anchor(
                _p_idx: int = p_idx,
                _pw: float = pw,
                _ph: float = ph,
            ) -> None:
                nonlocal page_anchor_emitted
                if not page_anchor_emitted:
                    md_lines.append(
                        self.format_anchor("page", {"page_num": _p_idx, "width": round(_pw, 1), "height": round(_ph, 1), "layout": "cloud_vl"})
                    )
                    page_anchor_emitted = True

            for it in p_items:
                kind = it["kind"]
                bb = it["bbox"]

                if kind == "table_slot":
                    sid = it["slot_id"]
                    if sid in absorbed_slots:
                        continue
                    mt = slot_to_merged_table.get(sid)
                    if not mt:
                        continue
                    md_tbl, tbl_json = matrix_to_markdown_and_json(mt["matrix"])
                    if not md_tbl:
                        continue
                    _ensure_page_anchor()
                    c_tbl += 1
                    stats["tables_converted"] += 1
                    cur_sec = " > ".join(x[1] for x in section_stack)
                    blk = ParsedBlock(
                        block_id=f"p{p_idx:02d}_table_{c_tbl:02d}",
                        block_type="table",
                        page_num=p_idx,
                        bbox=bb,
                        markdown=md_tbl,
                        section_path=cur_sec,
                        pdf_source_map=mt.get("pdf_source_map", [{"page_idx": p_idx - 1, "bbox": bb}]),
                        metadata={
                            "cloud_model": actual_model,
                            "table_json": tbl_json,
                            "merged_pages": mt.get("merged_pages", [p_idx]),
                            "cell_level_merges": mt.get("cell_level_merges", 0),
                        },
                    )
                    pg_blocks.append(blk)
                    md_lines.append(self.format_anchor("block", blk.to_anchor_dict()))
                    md_lines.extend([md_tbl, ""])
                    continue

                if kind == "heading":
                    _ensure_page_anchor()
                    lvl = it["level"]
                    raw_t = it["title"]
                    while section_stack and section_stack[-1][0] >= lvl:
                        section_stack.pop()
                    section_stack.append((lvl, raw_t))
                    cur_sec = " > ".join(x[1] for x in section_stack)
                    c_sec += 1
                    stats["headings"] += 1
                    h_md = f"{'#' * lvl} {raw_t}"
                    blk = ParsedBlock(
                        block_id=f"p{p_idx:02d}_heading_{c_sec:03d}",
                        block_type="heading",
                        page_num=p_idx,
                        bbox=bb,
                        markdown=h_md,
                        section_path=cur_sec,
                        heading_level=lvl,
                        pdf_source_map=[{"page_idx": p_idx - 1, "bbox": bb}],
                        metadata={"raw_title": raw_t, "cloud_model": actual_model},
                    )
                    pg_blocks.append(blk)
                    md_lines.append(
                        self.format_anchor("section", {"level": lvl, "title": raw_t, "page_num": p_idx, "bbox": bb, "section_path": cur_sec})
                    )
                    md_lines.extend([h_md, ""])
                    continue

                _ensure_page_anchor()
                c_blk += 1
                cur_sec = " > ".join(x[1] for x in section_stack)
                b_type = "text" if kind == "caption" else kind
                b_id = f"p{p_idx:02d}_{b_type}_{c_blk:03d}"
                blk = ParsedBlock(
                    block_id=b_id,
                    block_type=b_type,
                    page_num=p_idx,
                    bbox=bb,
                    markdown=it["markdown"],
                    section_path=cur_sec,
                    pdf_source_map=[{"page_idx": p_idx - 1, "bbox": bb}],
                    metadata={"cloud_model": actual_model, **({"sub_kind": "caption"} if kind == "caption" else {})},
                )
                pg_blocks.append(blk)
                if b_type != "text":
                    md_lines.append(self.format_anchor("block", blk.to_anchor_dict()))
                md_lines.extend([it["markdown"], ""])

            if pg_blocks:
                pages.append(ParsedPage(page_num=p_idx, page_width=pw, page_height=ph, page_layout="cloud_vl", blocks=pg_blocks))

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
            extra={
                "cloud_model": actual_model,
                "vlm_calls_used": vlm_budget_used,
                "asset_dedup_saved": asset_pool.dedup_hits,
                "safety_guard": guard_report,
            },
        )
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)
        return ParsedDocumentResult(
            doc_id=fm["doc_id"],
            source_path=rel_src,
            doc_type=self.doc_type,
            output_md_path=str(out_md_path.relative_to(output_root)),
            content_list_path=cl_rel,
            assets_dir=str(assets_dir.relative_to(output_root)) if asset_pool.parts else "",
            total_units=total_pages,
            elapsed_seconds=round(elapsed, 3),
            governance_status="ok",
            frontmatter=fm,
            asset_dedup_saved=asset_pool.dedup_hits,
            pages=pages,
            stats=stats,
        )


def _extract_page_blocks_reading_order(page: Any) -> tuple[list[tuple[list[float], str]], str]:
    """轻量确定性双栏版面检测与自然阅读序排序（避免双栏学术论文离线抽字时左右跨栏串行）。

    Returns:
        `(ordered_blocks, page_layout)`，其中 `ordered_blocks` 每项为 `([x0, y0, x1, y1], cleaned_text)`。
    """
    pw = float(page.rect.width or 595.0)
    raw_blocks = page.get_text("blocks") or []
    text_items: list[dict[str, Any]] = []
    for b in raw_blocks:
        if len(b) < 7 or b[6] != 0:  # 仅保留文本块（block_type == 0）
            continue
        txt = clean_text(str(b[4] or ""))
        if not txt:
            continue
        x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        text_items.append({"bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)], "x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": txt})

    if not text_items:
        return [], "single_column"

    mid_x = pw * 0.5
    left_col: list[dict[str, Any]] = []
    right_col: list[dict[str, Any]] = []
    full_span: list[dict[str, Any]] = []

    for it in text_items:
        width = it["x1"] - it["x0"]
        # 严格落在左半页或右半页的窄栏块（容许 4% 中缝缓冲）
        if width <= pw * 0.52 and it["x1"] <= mid_x + pw * 0.04:
            left_col.append(it)
        elif width <= pw * 0.52 and it["x0"] >= mid_x - pw * 0.04:
            right_col.append(it)
        else:
            full_span.append(it)

    narrow_ratio = (len(left_col) + len(right_col)) / max(len(text_items), 1)
    is_double_column = len(left_col) >= 2 and len(right_col) >= 2 and narrow_ratio >= 0.55

    if not is_double_column:
        ordered = sorted(text_items, key=lambda it: (round(it["y0"], 1), round(it["x0"], 1)))
        return [(it["bbox"], it["text"]) for it in ordered], "single_column"

    col_top = min(it["y0"] for it in (left_col + right_col))
    col_bottom = max(it["y1"] for it in (left_col + right_col))
    top_banner = sorted([it for it in full_span if it["y1"] <= col_top + 12.0], key=lambda it: (it["y0"], it["x0"]))
    bottom_banner = sorted([it for it in full_span if it["y0"] >= col_bottom - 12.0], key=lambda it: (it["y0"], it["x0"]))
    mid_span = [it for it in full_span if it not in top_banner and it not in bottom_banner]

    left_sorted = sorted(left_col, key=lambda it: (it["y0"], it["x0"]))
    right_sorted = sorted(right_col, key=lambda it: (it["y0"], it["x0"]))
    mid_sorted = sorted(mid_span, key=lambda it: (it["y0"], it["x0"]))
    combined = top_banner + left_sorted + right_sorted + mid_sorted + bottom_banner
    return [(it["bbox"], it["text"]) for it in combined], "double_column"


class PDFPlainFallbackParser(BaseDocumentParser):
    """极简本地离线 PDF 保底解析器：双栏自动排序 + 基础有线表格提取 + 跨页合表 + pypdf 最终保底。"""

    doc_type = "pdf"
    parser_name = "pdf_plain_fallback_v3.2"

    def parse(
        self,
        file_path: Path,
        raw_root: Path,
        output_root: Path,
        max_pages: int | None = None,
        lease: Any | None = None,
        **_: Any,
    ) -> ParsedDocumentResult:
        """离线保底抽取：PyMuPDF 双栏感知排序文本 + pdfplumber/PyMuPDF 表格提取，极端异常回退 pypdf。"""
        t0 = time.perf_counter()
        out_md_path, _, _, rel_src = self.resolve_output_paths(file_path, raw_root, output_root, create_assets_dir=False)
        md_lines: list[str] = [f"# {file_path.stem}", ""]
        pages: list[ParsedPage] = []
        raw_tables: list[dict[str, Any]] = []
        total_pages = 0
        parsed_pages = 0
        double_col_pages = 0
        truncated = False
        used_backend = "pymupdf_plain"
        quality_issues: list[str] = []

        try:
            pymupdf = import_pymupdf(feature="离线 PDF 解析")
            with pymupdf.open(str(file_path)) as doc:
                total_pages = len(doc)
                limit = min(total_pages, max_pages) if max_pages else total_pages
                truncated = limit < total_pages

                # 优先使用 pdfplumber 抽取有线表格（未安装时退回 PyMuPDF 内置 find_tables）
                if _pdfplumber is not None:
                    try:
                        with _pdfplumber.open(str(file_path)) as pl_doc:
                            for p_idx, pl_page in enumerate(pl_doc.pages[:limit], 1):
                                if lease is not None:
                                    lease.check_timeout(f"plain_table_p{p_idx}")
                                ph = float(pl_page.height or 842.0)
                                for tbl in pl_page.find_tables() or []:
                                    mat = tbl.extract() or []
                                    if len(mat) >= 2 and max((len(r) for r in mat), default=0) >= 2:
                                        x0, top, x1, bottom = (round(float(v), 1) for v in tbl.bbox)
                                        raw_tables.append(
                                            {
                                                "page_num": p_idx,
                                                "bbox": [x0, top, x1, bottom],
                                                "is_at_top": top <= ph * 0.25,
                                                "is_at_bottom": bottom >= ph * 0.72,
                                                "matrix": mat,
                                            }
                                        )
                    except LeaseExpiredError:
                        raise
                    except Exception:
                        raw_tables = []
                else:
                    try:
                        for p_idx in range(1, limit + 1):
                            pg = doc[p_idx - 1]
                            ph = float(pg.rect.height or 842.0)
                            if hasattr(pg, "find_tables"):
                                finder = pg.find_tables()
                                for tbl in getattr(finder, "tables", []) or []:
                                    mat = tbl.extract() or []
                                    if len(mat) >= 2 and max((len(r) for r in mat), default=0) >= 2:
                                        x0, top, x1, bottom = (round(float(v), 1) for v in tbl.bbox)
                                        raw_tables.append(
                                            {
                                                "page_num": p_idx,
                                                "bbox": [x0, top, x1, bottom],
                                                "is_at_top": top <= ph * 0.25,
                                                "is_at_bottom": bottom >= ph * 0.72,
                                                "matrix": mat,
                                            }
                                        )
                    except Exception:
                        raw_tables = []

                merged_by_page: dict[int, list[dict[str, Any]]] = {}
                for mt in merge_cross_page_tables(raw_tables):
                    merged_by_page.setdefault(mt["start_page"], []).append(mt)

                for p_idx in range(1, limit + 1):
                    if lease is not None:
                        lease.check_timeout(f"plain_fallback_p{p_idx}")
                    page = doc[p_idx - 1]
                    pw, ph = float(page.rect.width), float(page.rect.height)
                    ordered_blocks, layout = _extract_page_blocks_reading_order(page)
                    if layout == "double_column":
                        double_col_pages += 1
                    parsed_pages += 1

                    pg_blocks: list[ParsedBlock] = []
                    if ordered_blocks or p_idx in merged_by_page:
                        md_lines.append(
                            self.format_anchor(
                                "page",
                                {"page_num": p_idx, "width": round(pw, 1), "height": round(ph, 1), "layout": layout},
                            )
                        )
                    for b_i, (bb, txt) in enumerate(ordered_blocks, 1):
                        blk = ParsedBlock(
                            block_id=f"p{p_idx:02d}_text_{b_i:03d}",
                            block_type="text",
                            page_num=p_idx,
                            bbox=bb,
                            markdown=txt,
                            section_path=file_path.stem,
                            pdf_source_map=[{"page_idx": p_idx - 1, "bbox": bb}],
                        )
                        pg_blocks.append(blk)
                        md_lines.extend([txt, ""])
                    for t_i, mt in enumerate(merged_by_page.get(p_idx, []), 1):
                        md_t, t_json = matrix_to_markdown_and_json(mt["matrix"])
                        if md_t:
                            t_blk = ParsedBlock(
                                block_id=f"p{p_idx:02d}_table_{t_i:02d}",
                                block_type="table",
                                page_num=p_idx,
                                bbox=mt["pdf_source_map"][0]["bbox"],
                                markdown=md_t,
                                section_path=file_path.stem,
                                pdf_source_map=mt["pdf_source_map"],
                                metadata={"table_json": t_json, "merged_pages": mt.get("merged_pages", [p_idx])},
                            )
                            pg_blocks.append(t_blk)
                            md_lines.append(self.format_anchor("block", t_blk.to_anchor_dict()))
                            md_lines.extend([md_t, ""])
                    if pg_blocks:
                        pages.append(
                            ParsedPage(page_num=p_idx, page_width=pw, page_height=ph, page_layout=layout, blocks=pg_blocks)
                        )
        except LeaseExpiredError:
            raise
        except Exception:
            used_backend = "pypdf_plain"
            pypdf_mod = require_dependency("pypdf", "pypdf", feature="离线 PDF 最终保底抽取")
            reader = pypdf_mod.PdfReader(str(file_path))
            total_pages = len(reader.pages)
            limit = min(total_pages, max_pages) if max_pages else total_pages
            truncated = limit < total_pages
            for p_idx, pg in enumerate(reader.pages[:limit], 1):
                if lease is not None:
                    lease.check_timeout(f"pypdf_fallback_p{p_idx}")
                txt = clean_text(pg.extract_text() or "")
                parsed_pages += 1
                if not txt:
                    continue
                blk = ParsedBlock(
                    block_id=f"p{p_idx:02d}_text_001",
                    block_type="text",
                    page_num=p_idx,
                    bbox=[0.0, 0.0, 595.0, 842.0],
                    markdown=txt,
                    section_path=file_path.stem,
                )
                pages.append(ParsedPage(page_num=p_idx, page_width=595.0, page_height=842.0, page_layout="plain_fallback", blocks=[blk]))
                md_lines.append(self.format_anchor("page", {"page_num": p_idx, "layout": "plain_fallback"}))
                md_lines.extend([txt, ""])

        if truncated:
            quality_issues.append(f"truncated_by_max_pages:{parsed_pages}/{total_pages}")

        body = re.sub(r"\n{3,}", "\n\n", "\n".join(md_lines)).strip()
        elapsed = time.perf_counter() - t0
        stats = {
            "total_pages": total_pages,
            "parsed_pages": parsed_pages,
            "double_column_pages": double_col_pages,
            "truncated_by_max_pages": truncated,
            "fallback_mode": True,
            "fallback_backend": used_backend,
            "tables_converted": sum(1 for pg in pages for b in pg.blocks if b.block_type == "table"),
        }
        fm = self.build_frontmatter(file_path, rel_src, body, stats, elapsed, extra={"fallback_mode": True})
        cl_rel = self.write_markdown_and_content_list(out_md_path, output_root, fm, body, pages)
        return ParsedDocumentResult(
            doc_id=fm["doc_id"],
            source_path=rel_src,
            doc_type=self.doc_type,
            output_md_path=str(out_md_path.relative_to(output_root)),
            content_list_path=cl_rel,
            assets_dir="",
            total_units=parsed_pages,
            elapsed_seconds=round(elapsed, 3),
            governance_status="ok",
            frontmatter=fm,
            pages=pages,
            stats=stats,
            quality_issues=quality_issues,
        )


__all__ = [
    "PDFPlainFallbackParser",
    "PaddleOCRVLParser",
    "is_paddle_client_configured",
    "normalize_ocr_result",
]
