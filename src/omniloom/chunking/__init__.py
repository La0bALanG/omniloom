# ==============================================================================
# omniloom/chunking/__init__.py
# OmniLoom 智能文档切片子 SDK 顶层公开 API 入口
# 统一暴露：
#   - 17 个 Pydantic v2 标准数据契约（Schema）
#   - 16 种内置切片策略（5 大家族 + Layer 1 五模态块级异构路由旗舰 hybrid_modal）
#   - Layer 1 块级异构路由器、Layer 2 文档静态画像与配方引擎、Layer 3 离线双层基准选型器
#   - 8 项自动化结构质量门禁 + Python AST 合法率 + 0~100 综合结构评分器
#   - 多索引四通道路由编排器与端到端入库检索管线（委托 omniloom.models 与 omniloom.stores）
# ==============================================================================

from __future__ import annotations

from omniloom.chunking.base import (
    BaseChunker,
    TokenCounter,
    count_non_ws_chars,
    extract_business_labels,
    format_metadata_prefix,
    link_chunks_doubly,
    merge_md_source_maps,
    merge_pdf_source_maps,
    parse_governed_markdown,
    split_sentences,
    strip_rag_comments,
)
from omniloom.chunking.benchmark import ChunkStrategyBenchmarker
from omniloom.chunking.block_router import (
    BlockHandlerRouter,
    CodeBlockHandler,
    FormulaBlockHandler,
    TableBlockHandler,
    TextBlockHandler,
)
from omniloom.chunking.ingestion import SUPPORTED_BACKENDS, IngestionPipeline
from omniloom.chunking.multi_index import MultiIndexChunkRouter
from omniloom.chunking.profiler import (
    BUILTIN_RECIPES,
    DocumentProfiler,
    get_builtin_recipe,
    list_builtin_recipes,
)
from omniloom.chunking.registry import (
    DEFAULT_REGISTRY,
    ChunkerRegistry,
    create_chunker,
    list_chunkers,
    register_chunker,
)
from omniloom.chunking.schema import (
    BenchmarkReport,
    BlockRoutingPolicy,
    Chunk,
    ChunkDocument,
    ChunkingRecipe,
    ChunkMetadata,
    ContentBlock,
    DocSummaryResult,
    DocumentProfile,
    IngestionBundle,
    MultiIndexResult,
    MultiRepResult,
    ParentChildResult,
    RecipeEvalResult,
    SearchHit,
    SyntheticEvalQuery,
    ValidationReport,
)
from omniloom.chunking.strategies import (
    AgenticMetaChunker,
    ASTCodeChunker,
    ContextualRetrievalChunker,
    DocSummaryChunker,
    FixedTokenChunker,
    HybridModalChunker,
    IRRechunker,
    LateChunkingApproximator,
    MarkdownHierarchyChunker,
    MultiRepresentationChunker,
    ParentChildChunker,
    PropositionChunker,
    RecursiveCharChunker,
    SDPMChunker,
    SemanticBreakpointChunker,
    SentenceWindowChunker,
    SimpleSemanticTextSplitter,
    classify_table_complexity,
)
from omniloom.chunking.validator import (
    compute_structural_score,
    evaluate_python_code_ast_ratio,
    validate_chunks,
)

__all__ = [
    # 1. Pydantic v2 数据契约（17 个）
    "ContentBlock",
    "ChunkDocument",
    "ChunkMetadata",
    "Chunk",
    "BlockRoutingPolicy",
    "ChunkingRecipe",
    "DocumentProfile",
    "SyntheticEvalQuery",
    "RecipeEvalResult",
    "BenchmarkReport",
    "ParentChildResult",
    "MultiRepResult",
    "DocSummaryResult",
    "IngestionBundle",
    "SearchHit",
    "MultiIndexResult",
    "ValidationReport",
    # 2. 基类与文本/SourceMap 核心工具
    "BaseChunker",
    "TokenCounter",
    "count_non_ws_chars",
    "extract_business_labels",
    "format_metadata_prefix",
    "link_chunks_doubly",
    "merge_md_source_maps",
    "merge_pdf_source_maps",
    "parse_governed_markdown",
    "split_sentences",
    "strip_rag_comments",
    # 3. 插件化策略注册中心
    "ChunkerRegistry",
    "DEFAULT_REGISTRY",
    "register_chunker",
    "create_chunker",
    "list_chunkers",
    # 4. 质量门禁与结构健康分
    "validate_chunks",
    "evaluate_python_code_ast_ratio",
    "compute_structural_score",
    # 5. Layer 1 / 2 / 3 三层智能路由与自动选型引擎
    "BlockHandlerRouter",
    "CodeBlockHandler",
    "FormulaBlockHandler",
    "TableBlockHandler",
    "TextBlockHandler",
    "DocumentProfiler",
    "BUILTIN_RECIPES",
    "get_builtin_recipe",
    "list_builtin_recipes",
    "ChunkStrategyBenchmarker",
    # 6. 多索引路由与端到端入库检索管线
    "MultiIndexChunkRouter",
    "IngestionPipeline",
    "SUPPORTED_BACKENDS",
    # 7. 16 种内置切片策略与核心内核函数
    "SimpleSemanticTextSplitter",
    "classify_table_complexity",
    "FixedTokenChunker",
    "RecursiveCharChunker",
    "SentenceWindowChunker",
    "MarkdownHierarchyChunker",
    "IRRechunker",
    "HybridModalChunker",
    "ASTCodeChunker",
    "SemanticBreakpointChunker",
    "SDPMChunker",
    "ParentChildChunker",
    "MultiRepresentationChunker",
    "DocSummaryChunker",
    "ContextualRetrievalChunker",
    "PropositionChunker",
    "AgenticMetaChunker",
    "LateChunkingApproximator",
]
