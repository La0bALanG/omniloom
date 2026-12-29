"""OmniLoom 生产级检索、多模态视觉感知与后检索工程统一子包（`omniloom.retrieval`）。

融合预检索变换、多路混合检索、后检索工程与视觉原生多模态四大核心在线链路，全部模型请求统一委托 `omniloom.models.OmniModelClient`：
1. **预检索查询优化**：`QueryTransformer`（多轮指代、RAGFlow 词权同义扩展、Multi-Query、分解、Step-Back、BRIGHT CoT、带私域护栏的 HyDE、Self-Query 服务端 ACL 隔离）。
2. **多路混合检索与治理**：`RAGFlowTermWeighter`、`BM25Retriever`、`SparseLexicalRetriever`、`DenseRetriever`、`SummaryRetriever`、`ColBERTLateInteractionRetriever`、`QdrantNativeHybridRetriever`、`HybridRetrievalOrchestrator`（ApeRAG 风格可插拔通道 + 4 种分布校准融合 + WeKnora MMR + 时效权威度 + Parent-Child）。
3. **后检索精排、门控与上下文工程**：`InstructionReranker`、`ReasoningListwiseReranker`、`CRAGConfidenceGate`、`long_context_reorder`、`ContextCompressor`（含护表/否定守卫/Provence 剪枝）、`ContextAssembler`（先冲突隔离 → MMR 去重 → 首尾锚定 → 预算背包 → 引用锚点 XML 封装）。
4. **视觉原生多模态检索与主动感知**：`VisualNativeRetriever`（Qwen3-VL-Embedding/Reranker 零图注像素检索 + 双轨 RRF）、`MuveraFDEEncoder`、`TokenPatchPooler`（Light-ColPali 语义 Token Merging）、`QdrantMultiVectorStore`、`GMMDynamicTopKSelector`（ViDoRAG 动态选页）、`VisualPerceptionToolkit`（Thinking-with-Images 自动纠偏/去水印/裁剪）与 `AgenticVisualQA`。
"""

from __future__ import annotations

from omniloom.retrieval.fusion import (
    apply_time_authority_governance,
    compute_time_decay,
    expand_parent_context,
    fuse_hit_lists,
    fuse_rrf,
    fuse_score_dicts,
    matches_filters,
    mmr_select,
    normalize_dbsf,
    normalize_minmax,
    normalize_zscore_sigmoid,
)
from omniloom.retrieval.hybrid import (
    ColBERTLateInteractionRetriever,
    DenseRetriever,
    HybridRetrievalOrchestrator,
    QdrantNativeHybridRetriever,
    SummaryRetriever,
)
from omniloom.retrieval.lexical import (
    DEFAULT_CUSTOM_WORDS,
    DEFAULT_SYNONYM_MAP,
    BM25Retriever,
    ExactIDRetriever,
    RAGFlowTermWeighter,
    SparseLexicalRetriever,
    term_to_sparse_idx,
)
from omniloom.retrieval.multimodal import (
    DEFAULT_VL_QUERY_INSTRUCTION,
    AgenticVisualQA,
    GMMDynamicTopKSelector,
    MuveraFDEEncoder,
    QdrantMultiVectorStore,
    TokenPatchPooler,
    VisualNativeRetriever,
    VisualPerceptionToolkit,
    calc_qwen_vl_patch_tokens,
    colpali_maxsim_score,
    compute_file_md5,
    load_vision_index,
    reciprocal_rank_fusion_ids,
    render_pdf_pages,
    render_visual_grounding_heatmap,
)
from omniloom.retrieval.post_retrieval import (
    DEFAULT_CRAG_ENTITY_INSTRUCTION,
    DEFAULT_PROVENCE_PRUNE_INSTRUCTION,
    NEGATION_GUARD_RE,
    ContextAssembler,
    ContextCompressor,
    CRAGConfidenceGate,
    InstructionReranker,
    ReasoningListwiseReranker,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    long_context_reorder,
    merge_adjacent_chunks,
    split_structure_aware_units,
)
from omniloom.retrieval.query_transform import QueryTransformer
from omniloom.retrieval.schema import (
    ACCESS_LEVEL_RANK,
    BaseRetriever,
    ContextAssemblyResult,
    CRAGDecision,
    GMMSelectionResult,
    ListwiseRerankResult,
    QueryTransformResult,
    RetrievalDocument,
    RetrievalHit,
    VisualAnswerResult,
    VisualPageAsset,
    VisualSearchHit,
)

__all__ = [
    # Schema & Protocol
    "ACCESS_LEVEL_RANK",
    "BaseRetriever",
    "RetrievalDocument",
    "RetrievalHit",
    "QueryTransformResult",
    "ListwiseRerankResult",
    "CRAGDecision",
    "ContextAssemblyResult",
    "VisualPageAsset",
    "VisualSearchHit",
    "GMMSelectionResult",
    "VisualAnswerResult",
    # 59: Lexical & Query Transform & Fusion & Hybrid
    "DEFAULT_SYNONYM_MAP",
    "DEFAULT_CUSTOM_WORDS",
    "RAGFlowTermWeighter",
    "ExactIDRetriever",
    "BM25Retriever",
    "SparseLexicalRetriever",
    "term_to_sparse_idx",
    "QueryTransformer",
    "matches_filters",
    "normalize_minmax",
    "normalize_dbsf",
    "normalize_zscore_sigmoid",
    "fuse_rrf",
    "fuse_score_dicts",
    "fuse_hit_lists",
    "mmr_select",
    "compute_time_decay",
    "apply_time_authority_governance",
    "expand_parent_context",
    "DenseRetriever",
    "SummaryRetriever",
    "ColBERTLateInteractionRetriever",
    "QdrantNativeHybridRetriever",
    "HybridRetrievalOrchestrator",
    # 60: Post-Retrieval
    "DEFAULT_CRAG_ENTITY_INSTRUCTION",
    "DEFAULT_PROVENCE_PRUNE_INSTRUCTION",
    "NEGATION_GUARD_RE",
    "InstructionReranker",
    "ReasoningListwiseReranker",
    "CRAGConfidenceGate",
    "long_context_reorder",
    "split_structure_aware_units",
    "merge_adjacent_chunks",
    "ContextCompressor",
    "ContextAssembler",
    "compute_mrr_at_k",
    "compute_ndcg_at_k",
    # 58: Visual-Native Multimodal Retrieval & Agentic Perception
    "DEFAULT_VL_QUERY_INSTRUCTION",
    "calc_qwen_vl_patch_tokens",
    "compute_file_md5",
    "render_pdf_pages",
    "load_vision_index",
    "reciprocal_rank_fusion_ids",
    "TokenPatchPooler",
    "colpali_maxsim_score",
    "MuveraFDEEncoder",
    "QdrantMultiVectorStore",
    "render_visual_grounding_heatmap",
    "GMMDynamicTopKSelector",
    "VisualPerceptionToolkit",
    "VisualNativeRetriever",
    "AgenticVisualQA",
]
