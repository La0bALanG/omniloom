"""文件魔数嗅探、Office 临时锁文件拦截、安全路径护栏与原子落盘工具。

核心能力：
1. 拒绝盲信文件扩展名：基于二进制魔数（Magic Bytes）与 ZIP 容器内部结构清单（`[Content_Types].xml` / `mimetype` / `OFD.xml`）
   精确识破伪造后缀（如 PNG 改名 `.pdf`、HTML 伪装 `.pdf`、DOCX 改名 `.zip`）；
2. 主动拦截 Office 编辑期临时锁文件（`~$*.docx`、`.~lock.*`、`~WRL*.tmp`）与 macOS AppleDouble（`._*` / `.DS_Store`）；
3. `validate_safe_filename()` 与 `safe_resolve_under()` 阻断路径分隔符、空字节、控制字符及 Zip-Slip / `../` 越界写盘，
   越界时立即抛出 `omniloom.errors.SecurityViolationError`；
4. `atomic_output_path()` 通过同目录临时文件 + `os.replace()` 原子落盘，彻底杜绝中断留下损坏半成品文件。
"""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from omniloom.errors import SecurityViolationError

# Office 编辑期锁文件前缀模式（Word / Excel / PPT / LibreOffice / macOS 侧车文件）
OFFICE_TEMP_PREFIXES = ("~$", ".~lock.", "~WRL", "._")
OFFICE_LOCK_EXTS = {".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".tmp"}

# 常见文档与图像二进制魔数签名常量
PDF_MAGIC = b"%PDF-"
RTF_MAGIC = b"{\\rtf"
ZIP_MAGIC_PREFIXES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
GIF_MAGICS = (b"GIF87a", b"GIF89a")
BMP_MAGIC = b"BM"

# 16+ 异构格式支持清单（供路由器与 CLI `omniloom-govern formats` 展示）
SUPPORTED_FORMAT_REGISTRY: list[dict[str, Any]] = [
    {
        "format": "pdf",
        "extensions": [".pdf"],
        "category": "版式文档",
        "parsers": ["PaddleOCRVLParser (云端/视觉主力)", "PDFPlainFallbackParser (离线双栏/表格保底)"],
        "optional_deps": ["pymupdf", "pypdf"],
        "needs_soffice": False,
    },
    {
        "format": "docx",
        "extensions": [".docx"],
        "category": "现代 Office",
        "parsers": ["DOCXVisualEscalationParser (复杂度探针视觉升级)", "DOCXDocumentParser (原生 XML 无损主力)", "MarkItDownFallbackParser"],
        "optional_deps": ["docx"],
        "needs_soffice": False,
    },
    {
        "format": "pptx",
        "extensions": [".pptx"],
        "category": "现代 Office",
        "parsers": ["PPTXVisualVLParser (路线 B 视觉大模型 + 备注)", "PPTXDocumentParser (离线结构化兜底)", "MarkItDownFallbackParser"],
        "optional_deps": ["pptx", "PIL"],
        "needs_soffice": False,
    },
    {
        "format": "xlsx",
        "extensions": [".xlsx"],
        "category": "现代 Office",
        "parsers": ["XLSXDocumentParser (多 Sheet 双视图: GFM 总表 + 语义卡片)", "MarkItDownFallbackParser"],
        "optional_deps": ["openpyxl"],
        "needs_soffice": False,
    },
    {
        "format": "doc",
        "extensions": [".doc"],
        "category": "旧版 Office",
        "parsers": ["LegacyOfficeParser (soffice 转 DOCX)", "MarkItDownFallbackParser"],
        "optional_deps": ["docx"],
        "needs_soffice": True,
    },
    {
        "format": "ppt",
        "extensions": [".ppt"],
        "category": "旧版 Office",
        "parsers": ["LegacyOfficeParser (soffice 转 PPTX)", "MarkItDownFallbackParser"],
        "optional_deps": ["pptx"],
        "needs_soffice": True,
    },
    {
        "format": "xls",
        "extensions": [".xls"],
        "category": "旧版 Office",
        "parsers": ["LegacyOfficeParser (soffice 转 XLSX)", "MarkItDownFallbackParser"],
        "optional_deps": ["openpyxl"],
        "needs_soffice": True,
    },
    {
        "format": "html",
        "extensions": [".html", ".htm"],
        "category": "Web 文档",
        "parsers": ["HTMLDocumentParser (元数据强回填 + 三层正文锚定 + VLM + LLM 净化)", "MarkItDownFallbackParser"],
        "optional_deps": ["bs4", "trafilatura"],
        "needs_soffice": False,
    },
    {
        "format": "xml",
        "extensions": [".xml"],
        "category": "结构化标记",
        "parsers": ["XMLDocumentParser (树形解析 + 同构节点自动表格化)", "MarkItDownFallbackParser"],
        "optional_deps": [],
        "needs_soffice": False,
    },
    {
        "format": "md",
        "extensions": [".md", ".markdown"],
        "category": "纯文本/技术文档",
        "parsers": ["MarkdownNormalizer (markdown-it-py 真 AST 规范化 + 自适应围栏 + Base64 资产解包)"],
        "optional_deps": ["markdown_it"],
        "needs_soffice": False,
    },
    {
        "format": "txt",
        "extensions": [".txt"],
        "category": "纯文本/技术文档",
        "parsers": ["MarkdownNormalizer (编码清洗 + 结构化收敛)"],
        "optional_deps": ["markdown_it"],
        "needs_soffice": False,
    },
    {
        "format": "csv",
        "extensions": [".csv"],
        "category": "数据表格",
        "parsers": ["CSVTSVDocumentParser (chardet 智能编码 + Sniffer 分隔符嗅探)", "MarkItDownFallbackParser"],
        "optional_deps": ["chardet"],
        "needs_soffice": False,
    },
    {
        "format": "tsv",
        "extensions": [".tsv"],
        "category": "数据表格",
        "parsers": ["CSVTSVDocumentParser (制表符表格结构化)", "MarkItDownFallbackParser"],
        "optional_deps": ["chardet"],
        "needs_soffice": False,
    },
    {
        "format": "epub",
        "extensions": [".epub"],
        "category": "电子书",
        "parsers": ["EPUBDocumentParser (OPF Spine 阅读序 + Zip-Slip 防护)", "MarkItDownFallbackParser"],
        "optional_deps": ["bs4"],
        "needs_soffice": False,
    },
    {
        "format": "image",
        "extensions": [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"],
        "category": "视觉图像",
        "parsers": ["ImageDocumentParser (白底 RGB 归一化 + 超长竖图分页 + VLM 图解)"],
        "optional_deps": ["PIL"],
        "needs_soffice": False,
    },
    {
        "format": "rtf",
        "extensions": [".rtf"],
        "category": "长尾归档",
        "parsers": ["MarkItDownFallbackParser (长尾通用兜底转换)"],
        "optional_deps": ["markitdown"],
        "needs_soffice": False,
    },
]


def is_office_temp_lock_file(path: Path) -> bool:
    """检测并拦截 Office 临时锁文件（如 `~$report.docx`、`.~lock.*`）与 macOS AppleDouble（`._*`）文件。"""
    name = path.name
    if name.startswith("._") or name == ".DS_Store":
        return True
    if name.startswith("~$") or name.startswith(".~lock."):
        return True
    if name.startswith("~WRL") and path.suffix.lower() in OFFICE_LOCK_EXTS:
        return True
    return False


def validate_safe_filename(name: str) -> tuple[bool, str]:
    """校验文件名安全性：拦截路径分隔符（`/ \\ :`）、越界回溯（`..`）、空字节及 Unicode `Cc` 控制字符。"""
    if not name or name in {".", ".."}:
        return False, "empty_or_dot_filename"
    if ".." in name and ("/" in name or "\\" in name):
        return False, "path_traversal_attempt"
    if any(ch in name for ch in ("/", "\\", ":", "\x00")):
        return False, "forbidden_path_separator"
    if any(unicodedata.category(ch) == "Cc" for ch in name):
        return False, "control_char_in_filename"
    return True, ""


def safe_resolve_under(base_dir: Path, rel_target: str) -> Path:
    """防 Zip-Slip / 路径穿越护栏：确保拼接并规范化后的目标路径严格位于 `base_dir` 目录树内部。

    Raises:
        SecurityViolationError: 当目标路径企图逃逸出 `base_dir` 时立即阻断并抛出安全异常。
    """
    if "\x00" in rel_target:
        raise SecurityViolationError(
            f"检测到空字节非法路径：{rel_target!r}",
            code="null_byte_path",
            details={"rel_target": rel_target},
        )
    base_resolved = base_dir.resolve()
    cleaned = rel_target.lstrip("/\\").replace("\\", "/")
    candidate = (base_resolved / cleaned).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise SecurityViolationError(
            f"检测到路径穿越越界写入企图：{rel_target!r} 不在 {base_resolved} 内部",
            code="path_traversal",
            details={"base_dir": str(base_resolved), "rel_target": rel_target},
        )
    return candidate


@contextmanager
def atomic_output_path(target_path: Path) -> Iterator[Path]:
    """原子落盘上下文管理器：先写入同目录临时文件，无异常退出时调用 `os.replace()` 原子替换目标文件。"""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        os.replace(str(tmp_path), str(target_path))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _inspect_zip_container(path: Path) -> str | None:
    """打开 ZIP 容器检查内部特征清单，精准区分 `docx` / `pptx` / `xlsx` / `epub` / `ofd`。"""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "mimetype" in names:
                try:
                    mt = zf.read("mimetype").decode("ascii", errors="ignore").strip().lower()
                    if "epub+zip" in mt:
                        return "epub"
                except Exception:
                    pass
            if "META-INF/container.xml" in names and any(n.endswith(".opf") for n in names):
                return "epub"
            if "OFD.xml" in names:
                return "ofd"
            if "[Content_Types].xml" in names:
                if any(n.startswith("word/") for n in names):
                    return "docx"
                if any(n.startswith("ppt/") for n in names):
                    return "pptx"
                if any(n.startswith("xl/") for n in names):
                    return "xlsx"
    except zipfile.BadZipFile:
        return None
    return None


def _sniff_text_format(head_bytes: bytes, ext: str) -> str:
    """在未命中二进制魔数时，结合头部内容特征与扩展名精准判定 `html` / `xml` / `csv` / `tsv` / `md`。"""
    sample = head_bytes.decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n")
    low = sample.lower()
    if (
        low.startswith("<!doctype html")
        or low.startswith("<html")
        or re.search(r"<(head|body|div|table|article)\b", low[:600])
    ):
        return "html"
    if low.startswith("<?xml"):
        return "xml"
    if ext == ".xml" and sample.startswith("<"):
        return "xml"
    if ext == ".tsv":
        return "tsv"
    if ext == ".csv":
        return "csv"
    if ext in {".md", ".markdown"}:
        return "md"
    if ext in {".html", ".htm"}:
        return "html"
    if ext == ".txt":
        # 纯文本按 MarkdownNormalizer 统一收敛为同构 Markdown
        return "md"
    first_line = sample.splitlines()[0] if sample.splitlines() else ""
    if first_line.count(",") >= 2 and not first_line.startswith("#"):
        return "csv"
    return ext.lstrip(".") or "unknown"


def guess_file_type(path: Path) -> tuple[str, bool, str]:
    """基于二进制魔数与 ZIP 容器清单探测文件真实类型。

    Args:
        path: 待探测本地文件路径。

    Returns:
        三元组 `(detected_type, is_spoofed_extension, detect_detail)`。
    """
    ext = path.suffix.lower()
    ext_norm = {
        ".htm": "html",
        ".markdown": "md",
        ".jpeg": "image",
        ".jpg": "image",
        ".png": "image",
        ".webp": "image",
        ".bmp": "image",
        ".gif": "image",
    }.get(ext, ext.lstrip("."))

    try:
        with path.open("rb") as f:
            head = f.read(4096)
    except OSError as exc:
        return "unknown", False, f"read_error:{exc}"

    if not head:
        return ext_norm or "unknown", False, "empty_file"

    detected: str | None = None
    detail = "extension_fallback"

    if head.startswith(PDF_MAGIC) or PDF_MAGIC in head[:1024]:
        detected, detail = "pdf", "magic:%PDF-"
    elif head.startswith(RTF_MAGIC):
        detected, detail = "rtf", "magic:{\\rtf"
    elif head.startswith(PNG_MAGIC):
        detected, detail = "image", "magic:PNG"
    elif head.startswith(JPEG_MAGIC):
        detected, detail = "image", "magic:JPEG"
    elif head.startswith(GIF_MAGICS):
        detected, detail = "image", "magic:GIF"
    elif len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        detected, detail = "image", "magic:WEBP"
    elif head.startswith(BMP_MAGIC) and ext in {".bmp", ".dib"}:
        detected, detail = "image", "magic:BMP"
    elif head.startswith(OLE2_MAGIC):
        legacy_map = {".doc": "doc", ".ppt": "ppt", ".xls": "xls"}
        detected = legacy_map.get(ext, "doc")
        detail = f"magic:OLE2({detected})"
    elif head.startswith(ZIP_MAGIC_PREFIXES):
        zip_kind = _inspect_zip_container(path)
        if zip_kind:
            detected, detail = zip_kind, f"zip_container:{zip_kind}"
    else:
        detected = _sniff_text_format(head, ext)
        detail = f"text_sniff:{detected}"

    if not detected:
        detected = ext_norm or "unknown"

    # 判断魔数真实类型是否与扩展名声明冲突（纯文本 .txt 归入 md 正常解析，不视作伪造）
    is_spoofed = bool(ext_norm) and (detected != ext_norm) and not (ext_norm == "txt" and detected == "md")
    return detected, is_spoofed, detail


def detect_file_info(path: str | Path) -> dict[str, Any]:
    """执行完整文件安全门禁与魔数真实类型探测，返回结构化诊断报告（供 SDK 与 CLI `detect` 使用）。"""
    target = Path(path)
    exists = target.exists() and target.is_file()
    safe_ok, safe_reason = validate_safe_filename(target.name)
    is_lock = is_office_temp_lock_file(target)
    if not exists:
        return {
            "path": str(target),
            "file_name": target.name,
            "exists": False,
            "size_bytes": 0,
            "extension": target.suffix.lower(),
            "detected_type": "unknown",
            "is_spoofed": False,
            "detect_detail": "file_not_found",
            "is_office_lock": is_lock,
            "filename_safe": safe_ok,
            "filename_issue": safe_reason,
        }
    detected_type, is_spoofed, detail = guess_file_type(target)
    return {
        "path": str(target),
        "file_name": target.name,
        "exists": True,
        "size_bytes": target.stat().st_size,
        "extension": target.suffix.lower() or "(none)",
        "detected_type": detected_type,
        "is_spoofed": is_spoofed,
        "detect_detail": detail,
        "is_office_lock": is_lock,
        "filename_safe": safe_ok,
        "filename_issue": safe_reason,
    }


__all__ = [
    "OFFICE_LOCK_EXTS",
    "OFFICE_TEMP_PREFIXES",
    "SUPPORTED_FORMAT_REGISTRY",
    "atomic_output_path",
    "detect_file_info",
    "guess_file_type",
    "is_office_temp_lock_file",
    "safe_resolve_under",
    "validate_safe_filename",
]
