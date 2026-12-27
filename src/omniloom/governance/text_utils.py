"""知识治理公共文本清洗、PUA/连字诊断、词边界单元格拼接、安全护栏与内容寻址资产池模块。

核心能力：
1. 字符与公式治理：
   - 康熙部首与 CJK 部首扩展区显式修复 + Latin 连字全量还原（`ﬁ→fi` / `ﬂ→fl` / `ﬀ→ff` / `ﬃ→ffi` / `ﬄ→ffl`）+ 隐形控制符剥离；
   - PUA / ToUnicode 损坏诊断（`detect_unicode_corruption`）；
   - 反斜杠转义感知 LaTeX 公式定界符规范化（`normalize_markdown_math`）；
2. 表格与单元格拼接：
   - 词边界感知换行拼接（`join_cell_lines`，只删显式软连字符 `\\u00ad`，绝不误伤型号编码短横线）；
   - 双轨 GFM 表格与 `table_json` 输出（单元格内 LaTeX 范数 `\\|` 自动转 `\\Vert` 防裂列）+ 跨页连续表拼接；
3. 指纹与去重：
   - 分块流式 `compute_file_sha256` 精确哈希 + 64-bit 3-gram `compute_text_simhash` / `simhash_hamming_distance` 近重复检测；
4. 视觉资产池与安全护栏：
   - `ContentAddressedAssetPool`（按 MD5 去重原子落盘、缓存 VLM 摘要、`unregister_asset` 删盘清理孤儿图）；
   - `check_replacement_safety` 吞字安全护栏与 `compute_x_union_coverage` 扫描线覆盖率；
   - `require_dependency` 统一优雅处理可选依赖缺失并抛出 `omniloom.errors.OptionalDependencyError`。
"""

from __future__ import annotations

import base64
import hashlib
import html
import importlib
import io
import re
import unicodedata
from pathlib import Path
from typing import Any

from omniloom.errors import OptionalDependencyError

from .file_detector import atomic_output_path, safe_resolve_under
from .models import AssetBinPart


def require_dependency(module_name: str, package_name: str | None = None, *, feature: str = "") -> Any:
    """按需导入可选扩展依赖；若缺失则统一抛出带安装提示的 `OptionalDependencyError`。

    Args:
        module_name: Python `import` 模块名（如 `pymupdf`、`docx`、`PIL.Image`）。
        package_name: PyPI 分发包名（缺省与 `module_name` 相同）。
        feature: 当前功能场景中文说明，写入错误提示便于排查。

    Returns:
        已导入的 Python 模块对象。
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        pkg = package_name or module_name.split(".")[0]
        raise OptionalDependencyError(pkg, extra="gov", feature=feature) from exc


def import_pymupdf(*, feature: str = "PDF 解析与视觉渲染") -> Any:
    """优先使用 `pymupdf`（避免旧版 `fitz` 弃用警告），缺失时抛出 `OptionalDependencyError`。"""
    try:
        return importlib.import_module("pymupdf")
    except ImportError:
        try:
            return importlib.import_module("fitz")
        except ImportError as exc:
            raise OptionalDependencyError("pymupdf", extra="gov", feature=feature) from exc


# 常见数学公式特征符号集合
MATH_UNICODE_CHARS = set(
    "∑∏∫∮√∛∜≈≠≤≥≡≪≫∞∂∇∈∉⊂⊃⊆⊇∪∩∀∃⇒⇔→←↔↦⊤⊥·×÷±∓⊙⊗⊕⊖∴∵‖∥∼"
    "αβγδεζηθικλμνξπρστυφχψωϵϕϑϱΓΔΘΛΞΠΣΦΨΩℝℤℕℚℂ𝕀𝔼"
)

# Latin 印刷连字还原表（攻克 LaTeX 学术论文高频 ﬁ/ﬂ/ﬀ 检索断词问题）
LATIN_LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "\u0002": "-",
    "\u2011": "-",
}

# CJK 部首扩展区（U+2E80..U+2EFF）显式映射表（补齐 NFKC 无法自动分解的常见部首泄漏）
CJK_RADICALS_SUPPLEMENT_MAP = {
    "\u2e81": "厂",
    "\u2e84": "乙",
    "\u2e88": "刀",
    "\u2e8b": "巳",
    "\u2e97": "心",
    "\u2e98": "手",
    "\u2e9c": "日",
    "\u2e9f": "母",
    "\u2ea0": "民",
    "\u2ea1": "水",
    "\u2ea7": "牛",
    "\u2ea8": "犬",
    "\u2ead": "示",
    "\u2eb3": "网",
    "\u2eb6": "羊",
    "\u2eb7": "羊",
    "\u2eb9": "老",
    "\u2ebc": "肉",
    "\u2ec1": "虎",
    "\u2ec2": "衣",
    "\u2ec3": "西",
    "\u2ec4": "西",
    "\u2ec5": "见",
    "\u2ec6": "角",
    "\u2ec8": "言",
    "\u2ec9": "贝",
    "\u2eca": "足",
    "\u2ecb": "车",
    "\u2ecf": "邑",
    "\u2ed0": "金",
    "\u2ed1": "长",
    "\u2ed2": "长",
    "\u2ed3": "长",
    "\u2ed4": "门",
    "\u2ed7": "雨",
    "\u2ed8": "青",
    "\u2ed9": "韦",
    "\u2eda": "页",
    "\u2edb": "风",
    "\u2edc": "飞",
    "\u2edd": "食",
    "\u2ee2": "马",
    "\u2ee3": "骨",
    "\u2ee4": "鬼",
    "\u2ee5": "鱼",
    "\u2ee6": "鸟",
    "\u2ee7": "卤",
    "\u2ee8": "麦",
    "\u2ee9": "黄",
    "\u2eea": "黾",
    "\u2eeb": "齐",
    "\u2eec": "齐",
    "\u2eed": "齿",
    "\u2eee": "龙",
    "\u2eef": "龙",
    "\u2ef0": "龟",
    "\u2ef1": "龟",
    "\u2ef2": "龟",
    "\u2ef3": "龟",
}

# 私用区（PUA）与隐藏不可见字符映射表
EXTRA_CHAR_MAP = {
    "\u02ee": "”",
    "\ue088": "-",
    "\ue089": "–",
    "\ue092": ":",
    "\ue09b": "=",
    "\ue081": "(",
    "\ue082": ")",
    "\ue09f": "×",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    "\u00a0": " ",
    "\u00ad": "",
    **LATIN_LIGATURE_MAP,
    **CJK_RADICALS_SUPPLEMENT_MAP,
}

DATA_URI_RE = re.compile(
    r"data:(image/[a-zA-Z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)",
    flags=re.IGNORECASE,
)

INLINE_TEX_DELIM_RE = re.compile(r"(?<!\\)(?:\\\\)*(?P<delimiter>\\[()])")
DISPLAY_TEX_DELIM_RE = re.compile(r"(?<!\\)(?:\\\\)*(?P<delimiter>\\[\[\]])")

_CJK_CHAR_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")


def is_pua_char(ch: str) -> bool:
    """检测字符是否属于 Unicode 三大私用区（常见于 PDF 缺失 ToUnicode CMap 的破损公式/符号字形）。"""
    cp = ord(ch)
    return (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD) or (0x100000 <= cp <= 0x10FFFD)


def detect_unicode_corruption(text: str) -> dict[str, Any]:
    """诊断文本中未映射私用区 PUA、替换符 `U+FFFD` 与异常公式控制符的损坏程度。"""
    if not text:
        return {"pua_count": 0, "repl_count": 0, "ctrl_count": 0, "corrupt_total": 0, "corrupt_ratio": 0.0, "needs_repair": False}
    non_ws = [c for c in text if not c.isspace()]
    total = max(len(non_ws), 1)
    pua_cnt = sum(1 for c in non_ws if is_pua_char(c) and c not in EXTRA_CHAR_MAP)
    repl_cnt = sum(1 for c in non_ws if c == "\ufffd")
    ctrl_cnt = sum(1 for c in non_ws if (0x0E <= ord(c) < 0x20) or ord(c) == 0x7F)
    bad_total = pua_cnt + repl_cnt + ctrl_cnt
    ratio = bad_total / total
    needs_repair = (bad_total >= 2) or (repl_cnt >= 1) or (bad_total >= 1 and ratio >= 0.05)
    return {
        "pua_count": pua_cnt,
        "repl_count": repl_cnt,
        "ctrl_count": ctrl_cnt,
        "corrupt_total": bad_total,
        "corrupt_ratio": round(ratio, 4),
        "needs_repair": needs_repair,
    }


def strip_invisible_controls(text: str) -> str:
    """移除低位不可见控制字符（保留换行与制表符），防止污染下游 Markdown 与 JSON 序列化。"""
    return "".join(ch for ch in text if (ord(ch) >= 0x20 and ord(ch) != 0x7F) or ch in ("\n", "\t"))


def compute_file_sha256(path: Path) -> str:
    """分块流式计算文件 SHA-256 精确内容摘要，用于稳定文档唯一 ID 与精确去重。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_text_simhash(text: str, bits: int = 64) -> str:
    """基于字符 3-gram 计算文本 64-bit SimHash 十六进制指纹，用于发现近重复版本或微调改版文档。"""
    norm = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", text.lower())
    if len(norm) < 3:
        return "0" * (bits // 4)
    v = [0] * bits
    for i in range(len(norm) - 2):
        gram = norm[i : i + 3].encode("utf-8")
        digest = int(hashlib.md5(gram).hexdigest()[: bits // 4], 16)
        for b in range(bits):
            v[b] += 1 if (digest >> b) & 1 else -1
    fp = 0
    for b in range(bits):
        if v[b] > 0:
            fp |= 1 << b
    return f"{fp:0{bits // 4}x}"


def simhash_hamming_distance(hex_a: str, hex_b: str) -> int:
    """计算两个十六进制 SimHash 指纹之间的汉明距离（距离 `<= 3` 通常判定为近重复文档）。"""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def extract_version_tag(file_name: str) -> str | None:
    """从文件名中提取版本或修订标签（如 `v1` / `V2.0版` / `修订版`），防止新旧文档检索串版。"""
    patterns = [
        r"(v\d+(?:\.\d+)?版?)",
        r"(【修订】|修订版?)",
        r"(draft|final|deprecated)",
    ]
    tags: list[str] = []
    for pat in patterns:
        m = re.search(pat, file_name, flags=re.IGNORECASE)
        if m:
            tags.append(m.group(1))
    return " / ".join(dict.fromkeys(tags)) if tags else None


def extract_doc_date(file_name: str) -> str | None:
    """从文件名提取日期或年份（支持 `YYYYMMDD` / `YYYY-MM-DD` / `YYYY`），用于时效过滤元数据。"""
    m8 = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", file_name)
    if m8:
        y, mo, d = int(m8.group(1)), int(m8.group(2)), int(m8.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m4 = re.search(r"(20\d{2})", file_name)
    if m4:
        return m4.group(1)
    return None


def normalize_kangxi_radicals(text: str) -> str:
    """将康熙部首（`U+2E80..U+2FDF`）与兼容汉字局部 NFKC 规整，并全量还原 Latin 连字与清理零宽字符。"""
    out: list[str] = []
    for ch in text:
        if ch in EXTRA_CHAR_MAP:
            out.append(EXTRA_CHAR_MAP[ch])
            continue
        cp = ord(ch)
        if (0x2E80 <= cp <= 0x2FDF) or (0xF900 <= cp <= 0xFAFF):
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def clean_text(text: str, preserve_indent: bool = False) -> str:
    """执行标准文本清洗：解码 HTML 实体、修复康熙部首与 Latin 连字、剥离异常控制符、可选保留代码缩进。"""
    if not text:
        return ""
    text = strip_invisible_controls(normalize_kangxi_radicals(html.unescape(text)))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_indent:
        lines = [ln.rstrip() for ln in text.split("\n")]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip("\n"))
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def join_cell_lines(lines: list[str]) -> str:
    """词边界感知拼接单元格内多行文本：只删显式软连字符 `\\u00ad`，保护型号编码短横线并无缝拼接断行小数。"""
    cleaned_lines = [strip_invisible_controls(normalize_kangxi_radicals(ln)).strip() for ln in lines if ln and ln.strip()]
    if not cleaned_lines:
        return ""
    result = cleaned_lines[0]
    for nxt in cleaned_lines[1:]:
        if result.endswith("\u00ad"):
            result = result[:-1] + nxt
        elif result.endswith("-") and len(result) >= 2 and result[-2].isalnum() and nxt[0].isalnum():
            if result[-2].islower() and nxt[0].islower():
                result = result[:-1] + nxt
            else:
                result = result + nxt
        elif (result[-1] in ".,/:-(" and nxt[0].isdigit()) or (result[-1].isdigit() and nxt[0] in "%.,)"):
            result = result + nxt
        elif _CJK_CHAR_RE.search(result[-1]) or _CJK_CHAR_RE.search(nxt[0]):
            result = result + nxt
        else:
            result = f"{result} {nxt}"
    return re.sub(r"\s{2,}", " ", result).strip()


def has_math_content(text: str) -> bool:
    """嗅探一段文本是否包含数学斜体变量、希腊/积分算子或 LaTeX 公式标记。"""
    if not text:
        return False
    math_italic_cnt = sum(1 for ch in text if 0x1D400 <= ord(ch) <= 0x1D7FF)
    math_sym_cnt = sum(1 for ch in text if ch in MATH_UNICODE_CHARS)
    if math_italic_cnt >= 1 or math_sym_cnt >= 2:
        return True
    return bool(re.search(r"\\frac|\\sum|\\sqrt|\\mathbb|\\mathcal|\\begin\{aligned\}|\\\(|\\\[", text))


def _replace_paired_tex(text: str, delim_re: re.Pattern[str], open_tok: str, close_tok: str, is_display: bool) -> str:
    """基于转义感知正则成对替换 `\\(...\\)` 或 `\\[...\\]`，避免误伤字面双反斜杠。"""
    tokens = list(delim_re.finditer(text))
    if len(tokens) < 2:
        return text
    out: list[str] = []
    cursor = 0
    idx = 0
    while idx < len(tokens):
        m_open = tokens[idx]
        if (
            m_open.group("delimiter") == open_tok
            and (idx + 1) < len(tokens)
            and tokens[idx + 1].group("delimiter") == close_tok
        ):
            m_close = tokens[idx + 1]
            open_pos = m_open.end() - len(open_tok)
            close_pos = m_close.end() - len(close_tok)
            inner = text[m_open.end() : close_pos].strip()
            out.append(text[cursor:open_pos])
            if is_display:
                flat_inner = " ".join(inner.splitlines())
                out.append(f"\n\n$${flat_inner}$$\n\n")
            else:
                out.append(f"${inner}$")
            cursor = m_close.end()
            idx += 2
        else:
            idx += 1
    out.append(text[cursor:])
    return "".join(out)


def normalize_markdown_math(text: str) -> str:
    """将混杂的 LaTeX 数学公式定界符（`\\[...\\]` 与 `\\(...\\)`）安全规范为 `$...$` 与 `$$...$$`。"""
    if not text:
        return ""
    s = strip_invisible_controls(normalize_kangxi_radicals(text)).replace("\r\n", "\n")
    s = _replace_paired_tex(s, DISPLAY_TEX_DELIM_RE, r"\[", r"\]", is_display=True)
    s = _replace_paired_tex(s, INLINE_TEX_DELIM_RE, r"\(", r"\)", is_display=False)
    return re.sub(r"\n{3,}", "\n\n", s)


def _escape_md_cell(val: str) -> str:
    r"""安全转义 GFM Markdown 表格单元格内容：公式内 `\|` / `|` 转为 `\Vert` / `\vert`，正文未转义 `|` 转为 `\|`。"""
    raw_lines = str(val or "").replace("\r\n", "\n").split("\n")
    joined = join_cell_lines(raw_lines) if len(raw_lines) > 1 else clean_text(str(val or ""))
    if "|" not in joined:
        return re.sub(r"\s{2,}", " ", joined).strip()

    out_parts: list[str] = []
    i, n = 0, len(joined)
    while i < n:
        if joined[i] == "$" and (i == 0 or joined[i - 1] != "\\"):
            if i + 1 < n and joined[i + 1] == "$":
                out_parts.append("$$")
                i += 2
                continue
            j = i + 1
            while j < n:
                if joined[j] == "$" and joined[j - 1] != "\\":
                    if j + 1 < n and joined[j + 1] == "$":
                        j += 2
                        continue
                    break
                j += 1
            if j < n:
                expr = joined[i + 1 : j].strip()
                expr = re.sub(r"\\\|(?=[A-Za-z])", r"\\Vert ", expr)
                expr = re.sub(r"\\\|", r"\\Vert", expr)
                expr = re.sub(r"(?<!\\)\|(?=[A-Za-z])", r"\\vert ", expr)
                expr = re.sub(r"(?<!\\)\|", r"\\vert", expr)
                out_parts.append(f"${expr}$")
                i = j + 1
                continue
        k = i
        while k < n:
            if joined[k] == "$" and (k == 0 or joined[k - 1] != "\\") and not (k + 1 < n and joined[k + 1] == "$"):
                break
            k += 1
        if k == i:
            out_parts.append(joined[i])
            i += 1
        else:
            prose_seg = re.sub(r"(?<!\\)\|", r"\\|", joined[i:k])
            out_parts.append(prose_seg)
            i = k
    return re.sub(r"\s{2,}", " ", "".join(out_parts)).strip()


def matrix_to_markdown_and_json(matrix: list[list[str]]) -> tuple[str, dict[str, Any]]:
    """将规整二维字符串矩阵双轨输出为 GFM Markdown 表格与结构化 `table_json` 字典。"""
    rows = [r for r in matrix if any(str(c or "").strip() for c in r)]
    if not rows:
        return "", {"headers": [], "rows": [], "row_count": 0, "col_count": 0}

    max_cols = max(len(r) for r in rows)
    padded = [[_escape_md_cell(r[c] if c < len(r) else "") for c in range(max_cols)] for r in rows]
    headers = padded[0]
    body_rows = padded[1:]

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in body_rows:
        md_lines.append("| " + " | ".join(r) + " |")

    dict_rows = [{headers[c] or f"col_{c + 1}": r[c] for c in range(max_cols)} for r in body_rows]
    table_json = {
        "headers": headers,
        "rows": dict_rows,
        "row_count": len(body_rows),
        "col_count": max_cols,
    }
    return "\n".join(md_lines), table_json


def parse_md_table_to_json(raw_md_table: str) -> tuple[str, dict[str, Any]]:
    """解析原生 Markdown 表格文本，返回规范化 GFM 表格及对应的 `table_json` 结构。"""
    lines = [ln.strip() for ln in raw_md_table.strip().splitlines() if ln.strip()]
    matrix: list[list[str]] = []
    for ln in lines:
        if re.fullmatch(r"\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?", ln):
            continue
        cells = [c.strip() for c in ln.strip("|").split("|")]
        matrix.append(cells)
    return matrix_to_markdown_and_json(matrix)


def merge_cross_page_tables(
    page_tables: list[dict[str, Any]],
    cell_merge_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """跨页连续表格自动拼接算法（确定性重复表头剥离 + 可选 LLM 单元格级断行续接）。"""
    if not page_tables:
        return []
    merged: list[dict[str, Any]] = []
    for cur in page_tables:
        cur_mat = [r for r in cur["matrix"] if any(str(c or "").strip() for c in r)]
        if not cur_mat:
            continue
        cur_cols = max(len(r) for r in cur_mat)
        cur_norm = [[_escape_md_cell(r[c] if c < len(r) else "") for c in range(cur_cols)] for r in cur_mat]

        if merged:
            prev = merged[-1]
            same_cols = len(prev["matrix"][0]) == cur_cols
            consecutive_page = cur["page_num"] == prev["end_page"] + 1
            boundary_touch = prev["is_at_bottom"] and cur["is_at_top"]
            if same_cols and consecutive_page and boundary_touch:
                cont_rows = cur_norm[1:] if cur_norm[0] == prev["matrix"][0] else cur_norm
                if cell_merge_fn and len(prev["matrix"]) >= 2 and cont_rows:
                    merged_row, did_cell_merge = cell_merge_fn(prev["matrix"][-1], cont_rows[0])
                    if did_cell_merge:
                        prev["matrix"][-1] = merged_row
                        prev["matrix"].extend(cont_rows[1:])
                        prev["cell_level_merges"] = prev.get("cell_level_merges", 0) + 1
                    else:
                        prev["matrix"].extend(cont_rows)
                else:
                    prev["matrix"].extend(cont_rows)
                prev["end_page"] = cur["page_num"]
                prev["is_at_bottom"] = cur["is_at_bottom"]
                prev["merged_pages"].append(cur["page_num"])
                prev["pdf_source_map"].append({"page_idx": cur["page_num"] - 1, "bbox": cur.get("bbox", [0, 0, 0, 0])})
                continue

        merged.append(
            {
                "start_page": cur["page_num"],
                "end_page": cur["page_num"],
                "merged_pages": [cur["page_num"]],
                "is_at_top": cur["is_at_top"],
                "is_at_bottom": cur["is_at_bottom"],
                "matrix": cur_norm,
                "cell_level_merges": 0,
                "pdf_source_map": [{"page_idx": cur["page_num"] - 1, "bbox": cur.get("bbox", [0, 0, 0, 0])}],
            }
        )
    return merged


def image_contrast_score(img_bytes: bytes) -> float:
    """计算图像灰度归一化标准差与动态范围（`0.0~1.0`），用于跳过纯白或低对比度无效裁剪图。"""
    try:
        pil_image = require_dependency("PIL.Image", "pillow", feature="图像对比度评估")
        pil_stat = require_dependency("PIL.ImageStat", "pillow", feature="图像对比度评估")
        with pil_image.open(io.BytesIO(img_bytes)) as im:
            gray = im.convert("L")
            stat = pil_stat.Stat(gray)
            lo, hi = stat.extrema[0]
            dynamic_range = (hi - lo) / 255.0
            std_norm = (stat.stddev[0] / 127.5) if stat.stddev else 0.0
            return round(max(std_norm, dynamic_range * 0.25), 4)
    except OptionalDependencyError:
        raise
    except Exception:
        return 0.0


def normalize_image_to_png(img_bytes: bytes, *, max_side: int | None = None) -> bytes:
    """将任意格式图片（含 RGBA 透明通道、P 调色板、CMYK）安全合成白底 RGB 并编码为标准 PNG。

    Args:
        img_bytes: 原始图像二进制字节流。
        max_side: 可选最大边长像素上限；若原图宽高超过此值则等比缩放到此上限以防 OOM。
    """
    pil_image = require_dependency("PIL.Image", "pillow", feature="图像规范化转 PNG")
    with pil_image.open(io.BytesIO(img_bytes)) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = pil_image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        elif im.mode != "RGB":
            rgb = im.convert("RGB")
        else:
            rgb = im.copy()
        if max_side and max(rgb.width, rgb.height) > max_side:
            rgb.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


class ContentAddressedAssetPool:
    """按 MD5 内容寻址的图片资产池：重复 Logo/插图只落盘一次、只调一次 VLM，并支持删盘清理孤儿图。"""

    def __init__(self, assets_dir: Path, assets_rel_prefix: str, *, max_image_side: int | None = None) -> None:
        self.assets_dir = assets_dir
        self.assets_rel_prefix = assets_rel_prefix
        self.max_image_side = max_image_side
        self._parts: dict[str, AssetBinPart] = {}
        self.dedup_hits: int = 0

    def register_image(
        self,
        raw_bytes: bytes,
        name_hint: str = "img",
        mime_type: str = "image/png",
        convert_to_png: bool = True,
    ) -> tuple[AssetBinPart, bool]:
        """登记图片字节到内容寻址池；返回 `(AssetBinPart, is_new)`，`is_new=False` 表示命中 MD5 去重。"""
        payload = (
            normalize_image_to_png(raw_bytes, max_side=self.max_image_side)
            if convert_to_png
            else raw_bytes
        )
        md5_hex = hashlib.md5(payload).hexdigest()
        if md5_hex in self._parts:
            part = self._parts[md5_hex]
            part.ref_count += 1
            self.dedup_hits += 1
            return part, False

        ext = ".png" if convert_to_png else (".jpg" if "jpeg" in mime_type else ".png")
        safe_hint = re.sub(r"[^a-zA-Z0-9_-]+", "_", name_hint).strip("_")[:24] or "img"
        file_name = f"{safe_hint}_{md5_hex[:10]}{ext}"
        target = safe_resolve_under(self.assets_dir, file_name)
        with atomic_output_path(target) as tmp_p:
            tmp_p.write_bytes(payload)
        rel_path = f"{self.assets_rel_prefix}/{file_name}"
        part = AssetBinPart(
            asset_id=md5_hex,
            mime_type="image/png" if convert_to_png else mime_type,
            ext=ext,
            rel_path=rel_path,
            size_bytes=len(payload),
        )
        self._parts[md5_hex] = part
        return part, True

    def unregister_asset(self, rel_path: str) -> bool:
        """按相对路径撤回一次资产引用；当引用计数归零时删除对应落盘图片文件并清理空目录。"""
        target_key: str | None = None
        for k, part in self._parts.items():
            if part.rel_path == rel_path:
                target_key = k
                break
        if target_key is None:
            return False
        part = self._parts[target_key]
        part.ref_count = max(0, part.ref_count - 1)
        if part.ref_count <= 0:
            self._parts.pop(target_key, None)
            disk_file = safe_resolve_under(self.assets_dir, Path(rel_path).name)
            try:
                disk_file.unlink(missing_ok=True)
                if self.assets_dir.exists() and not any(
                    p for p in self.assets_dir.iterdir() if not p.name.startswith("._")
                ):
                    self.assets_dir.rmdir()
            except OSError:
                pass
        return True

    @property
    def parts(self) -> list[AssetBinPart]:
        """返回资产池内去重后的全部唯一视觉资产列表。"""
        return list(self._parts.values())


def extract_data_uris_to_pool(text: str, pool: ContentAddressedAssetPool, name_prefix: str = "inline") -> tuple[str, int]:
    """扫描文本中的 `data:image/...;base64,...` 内联图片，解包落盘至 MD5 资产池并替换为相对路径。"""
    extracted_cnt = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal extracted_cnt
        mime = match.group(1).lower()
        b64_payload = re.sub(r"\s+", "", match.group(2))
        try:
            raw = base64.b64decode(b64_payload, validate=False)
            if len(raw) < 32:
                return match.group(0)
            part, _ = pool.register_image(raw, name_hint=f"{name_prefix}_{extracted_cnt + 1:02d}", mime_type=mime)
            extracted_cnt += 1
            return part.rel_path
        except Exception:
            return match.group(0)

    replaced = DATA_URI_RE.sub(_repl, text)
    return replaced, extracted_cnt


def compute_x_union_coverage(target_span: tuple[float, float], cover_spans: list[tuple[float, float]]) -> float:
    """计算一组覆盖区间对目标区间 `[x0, x1]` 的精确一维扫描线并集覆盖比例（`0.0~1.0`）。"""
    t0, t1 = float(target_span[0]), float(target_span[1])
    width = t1 - t0
    if width <= 1e-6:
        return 0.0
    clipped: list[tuple[float, float]] = []
    for c0, c1 in cover_spans:
        lo = max(t0, float(c0))
        hi = min(t1, float(c1))
        if hi > lo:
            clipped.append((lo, hi))
    if not clipped:
        return 0.0
    clipped.sort(key=lambda seg: seg[0])
    merged_len = 0.0
    cur_lo, cur_hi = clipped[0]
    for lo, hi in clipped[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            merged_len += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    merged_len += cur_hi - cur_lo
    return round(min(merged_len / width, 1.0), 4)


def check_replacement_safety(
    native_text: str,
    external_text: str,
    min_loss_chars: int = 150,
    max_loss_ratio: float = 0.30,
) -> tuple[bool, dict[str, Any]]:
    """吞字安全护栏：校验云端 OCR/VLM 替换原生文本后是否严重丢字或产生严重幻觉。"""
    native_compact = re.sub(r"\s+", "", clean_text(native_text))
    ext_compact = re.sub(r"\s+", "", clean_text(external_text))
    n_len = len(native_compact)
    e_len = len(ext_compact)
    if n_len < 60:
        return True, {"native_chars": n_len, "external_chars": e_len, "loss_chars": 0, "loss_ratio": 0.0, "is_safe": True}

    loss_chars = max(n_len - e_len, 0)
    loss_ratio = loss_chars / max(n_len, 1)
    n_grams = {native_compact[i : i + 2] for i in range(max(n_len - 1, 0))}
    e_grams = {ext_compact[i : i + 2] for i in range(max(e_len - 1, 0))}
    gram_recall = (len(n_grams & e_grams) / max(len(n_grams), 1)) if n_grams else 1.0

    is_safe = not ((loss_chars >= min_loss_chars and loss_ratio >= max_loss_ratio) or (n_len >= 200 and gram_recall < 0.25))
    report = {
        "native_chars": n_len,
        "external_chars": e_len,
        "loss_chars": loss_chars,
        "loss_ratio": round(loss_ratio, 4),
        "gram_recall": round(gram_recall, 4),
        "is_safe": is_safe,
    }
    return is_safe, report


def format_vlm_blockquote(label: str, desc: str) -> str:
    """将 VLM 视觉理解输出安全渲染为防标题树污染的规范 Markdown 引用块。"""
    cleaned = re.sub(r"\n{3,}", "\n\n", str(desc or "").replace("\r\n", "\n").replace("\r", "\n")).strip()
    if not cleaned:
        return ""
    raw_lines = cleaned.splitlines()
    safe_lines: list[str] = []
    in_fence = False
    for ln in raw_lines:
        s = ln.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            safe_lines.append(ln.rstrip())
            continue
        if not in_fence:
            m_h = re.match(r"^#{1,6}\s+(.+)$", s)
            if m_h:
                safe_lines.append(f"**{m_h.group(1).strip()}**")
                continue
        safe_lines.append(ln.rstrip())
    if len(safe_lines) == 1:
        return f"> **[{label}]**：{safe_lines[0].strip()}"
    quoted = "\n".join(f"> {ln}" if ln.strip() else ">" for ln in safe_lines)
    return f"> **[{label}]**：\n{quoted}"


__all__ = [
    "CJK_RADICALS_SUPPLEMENT_MAP",
    "ContentAddressedAssetPool",
    "EXTRA_CHAR_MAP",
    "LATIN_LIGATURE_MAP",
    "MATH_UNICODE_CHARS",
    "check_replacement_safety",
    "clean_text",
    "compute_file_sha256",
    "compute_text_simhash",
    "compute_x_union_coverage",
    "detect_unicode_corruption",
    "extract_data_uris_to_pool",
    "extract_doc_date",
    "extract_version_tag",
    "format_vlm_blockquote",
    "has_math_content",
    "image_contrast_score",
    "import_pymupdf",
    "is_pua_char",
    "join_cell_lines",
    "matrix_to_markdown_and_json",
    "merge_cross_page_tables",
    "normalize_image_to_png",
    "normalize_kangxi_radicals",
    "normalize_markdown_math",
    "parse_md_table_to_json",
    "require_dependency",
    "simhash_hamming_distance",
    "strip_invisible_controls",
]
