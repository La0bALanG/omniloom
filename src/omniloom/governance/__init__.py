"""OmniLoom 文档资产知识治理子 SDK（`omniloom.governance`）。

核心能力概览：
1. **魔数安全门禁与原子落盘**（`file_detector`）：二进制魔数 + ZIP 容器清单识破伪造后缀、Office 锁文件拦截、防路径穿越护栏与原子写盘；
2. **字符清洗、去重指纹与内容寻址资产池**（`text_utils`）：PUA/康熙部首/连字修复、词边界单元格拼接、SHA-256 精确去重、64-bit SimHash 近重复与 MD5 视觉资产池；
3. **统一 IR 与双轨导出**（`models` / `base_parser`）：全部 16+ 异构格式统一收敛为同构 Markdown（YAML Frontmatter + `<!-- rag:block -->` 坐标锚点）与伴生 `content_list.json`（含双向 `md_source_map` / `pdf_source_map`）；
4. **全格式多引擎回退链**（`pdf_parser` / `office_parsers` / `web_text_parsers` / `pipeline`）：
   - PDF：视觉版面大模型主力（`PaddleOCRVLParser`）-> 离线双栏/表格保底（`PDFPlainFallbackParser`）；
   - Office：DOCX XML 复杂度探针智能双轨、PPTX 路线 B 视觉大模型 + 内存安全离线兜底、XLSX 双视图、旧版 `.doc/.ppt/.xls` 自动转换；
   - Web 与长尾：HTML 四阶段多模态净化、XML 树/自动表、Markdown 真 AST 规范化、CSV/TSV、EPUB、独立图像与 MarkItDown 兜底；
5. **统一模型协议与生产扩展**（`postprocessor` / `extensions`）：全面基于 `ModelClientProtocol` 依赖注入（零内部 HTTP 客户端、纯离线零密钥可用），内置 `ExecutionLease` 超时守卫、超长竖图分页与全页视觉索引导出。
"""

from __future__ import annotations

from .base_parser import BaseDocumentParser
from .extensions import ExecutionLease, PaginationPlan, export_vision_index_pages, slice_tall_image
from .file_detector import (
    SUPPORTED_FORMAT_REGISTRY,
    atomic_output_path,
    detect_file_info,
    guess_file_type,
    is_office_temp_lock_file,
    safe_resolve_under,
    validate_safe_filename,
)
from .models import (
    AssetBinPart,
    FallbackError,
    GovernanceConfig,
    GovernanceError,
    LeaseExpiredError,
    ParsedBlock,
    ParsedDocumentResult,
    ParsedPage,
    SecurityViolationError,
    UnsupportedFormatError,
    extract_fallback_reason,
    make_fallback_error,
)
from .office_parsers import (
    DOCXDocumentParser,
    DOCXVisualEscalationParser,
    LegacyOfficeParser,
    PPTXDocumentParser,
    PPTXVisualVLParser,
    XLSXDocumentParser,
    find_soffice_bin,
    probe_docx_visual_complexity,
)
from .pdf_parser import PaddleOCRVLParser, PDFPlainFallbackParser, normalize_ocr_result
from .pipeline import (
    SUPPORTED_EXTENSIONS,
    GovernanceEngine,
    KnowledgeGovernancePipeline,
    ParserChainRouter,
    UnifiedDocumentRouter,
    audit_image_links,
    govern_directory,
    govern_file,
)
from .postprocessor import (
    ResilientLLMClient,
    ResilientLLMPostprocessor,
    llm_merge_cross_page_table_cells,
    llm_prune_html_main_content,
    llm_reconstruct_title_hierarchy,
    make_vlm_describer,
    resolve_model_client,
    surgical_vlm_repair,
)
from .text_utils import (
    ContentAddressedAssetPool,
    check_replacement_safety,
    clean_text,
    compute_file_sha256,
    compute_text_simhash,
    compute_x_union_coverage,
    detect_unicode_corruption,
    extract_data_uris_to_pool,
    format_vlm_blockquote,
    join_cell_lines,
    matrix_to_markdown_and_json,
    merge_cross_page_tables,
    normalize_image_to_png,
    normalize_kangxi_radicals,
    normalize_markdown_math,
    parse_md_table_to_json,
    simhash_hamming_distance,
)
from .web_text_parsers import (
    CSVTSVDocumentParser,
    EPUBDocumentParser,
    HTMLDocumentParser,
    ImageDocumentParser,
    MarkdownNormalizer,
    MarkItDownFallbackParser,
    XMLDocumentParser,
)

GOVERNANCE_SDK_VERSION = "3.2.0"

__all__ = [
    "GOVERNANCE_SDK_VERSION",
    # 配置与数据模型
    "GovernanceConfig",
    "AssetBinPart",
    "ParsedBlock",
    "ParsedPage",
    "ParsedDocumentResult",
    # 治理异常与工厂
    "GovernanceError",
    "FallbackError",
    "UnsupportedFormatError",
    "SecurityViolationError",
    "LeaseExpiredError",
    "make_fallback_error",
    "extract_fallback_reason",
    # 管线与路由器
    "GovernanceEngine",
    "KnowledgeGovernancePipeline",
    "ParserChainRouter",
    "UnifiedDocumentRouter",
    "SUPPORTED_EXTENSIONS",
    "SUPPORTED_FORMAT_REGISTRY",
    "govern_file",
    "govern_directory",
    "audit_image_links",
    # 解析器抽象基类与全格式解析器
    "BaseDocumentParser",
    "PaddleOCRVLParser",
    "PDFPlainFallbackParser",
    "normalize_ocr_result",
    "DOCXDocumentParser",
    "DOCXVisualEscalationParser",
    "probe_docx_visual_complexity",
    "PPTXVisualVLParser",
    "PPTXDocumentParser",
    "XLSXDocumentParser",
    "LegacyOfficeParser",
    "find_soffice_bin",
    "HTMLDocumentParser",
    "XMLDocumentParser",
    "MarkdownNormalizer",
    "CSVTSVDocumentParser",
    "EPUBDocumentParser",
    "ImageDocumentParser",
    "MarkItDownFallbackParser",
    # 后处理器与 ModelClientProtocol 适配
    "ResilientLLMPostprocessor",
    "ResilientLLMClient",
    "make_vlm_describer",
    "resolve_model_client",
    "llm_merge_cross_page_table_cells",
    "llm_reconstruct_title_hierarchy",
    "llm_prune_html_main_content",
    "surgical_vlm_repair",
    # 文件安检与原子落盘
    "guess_file_type",
    "detect_file_info",
    "is_office_temp_lock_file",
    "validate_safe_filename",
    "safe_resolve_under",
    "atomic_output_path",
    # 文本清洗、指纹与内容寻址资产池
    "ContentAddressedAssetPool",
    "clean_text",
    "normalize_kangxi_radicals",
    "normalize_markdown_math",
    "detect_unicode_corruption",
    "join_cell_lines",
    "matrix_to_markdown_and_json",
    "parse_md_table_to_json",
    "merge_cross_page_tables",
    "compute_file_sha256",
    "compute_text_simhash",
    "simhash_hamming_distance",
    "normalize_image_to_png",
    "extract_data_uris_to_pool",
    "compute_x_union_coverage",
    "check_replacement_safety",
    "format_vlm_blockquote",
    # 生产扩展
    "ExecutionLease",
    "PaginationPlan",
    "slice_tall_image",
    "export_vision_index_pages",
]
