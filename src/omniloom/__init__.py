"""OmniLoom: 企业级全栈 RAG 与 Agent 基础设施统一 SDK。

五大生产级子模块：
- `omniloom.models`     : 高可用 OpenAI 兼容 LLM/VLM + 硅基流动 Embedding/Reranker/VL + 百度 PaddleOCR 客户端
- `omniloom.stores`     : 七大异构向量库统一封装（Qdrant / Milvus / Chroma / LanceDB / FAISS / Redis / NumPy）+ SQLiteDocStore
- `omniloom.vectors`    : 相似度算子、MRL 弹性降维与 SQ8 / BQ 1-bit 量化重打分
- `omniloom.governance` : 16+ 异构格式全链路知识治理（统一收敛为同构 Markdown + content_list IR + vision_index）
- `omniloom.chunking`   : 5 大家族 16 种切片策略、三层多模态路由自动选型与 8 项自动化质量门禁
- `omniloom.retrieval`  : 7+1 查询变换、15 路多通道混合检索、指令精排/Listwise/CRAG、Provence 剪枝与 ContextAssembler、Qwen3-VL/MUVERA/ViDoRAG 视觉原生多模态检索
- `omniloom.pipeline`   : `OmniLoomPipeline` 5 行代码端到端全链路编排
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from omniloom.config import ENV_TEMPLATE, EndpointConfig, OmniLoomConfig, SecretStr, load_project_env
from omniloom.contracts import (
    ChatResponse,
    ModelClientProtocol,
    OCRResult,
    RerankItem,
    VectorRecord,
    VectorSearchHit,
    VectorStoreProtocol,
)
from omniloom.errors import (
    ConfigurationError,
    OmniLoomError,
    OptionalDependencyError,
)
from omniloom.version import __version__

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "OmniModelClient": ("omniloom.models", "OmniModelClient"),
    "AsyncOmniModelClient": ("omniloom.models", "AsyncOmniModelClient"),
    "Conversation": ("omniloom.models", "Conversation"),
    "create_vector_store": ("omniloom.stores", "create_vector_store"),
    "list_vector_stores": ("omniloom.stores", "list_vector_stores"),
    "BaseVectorStore": ("omniloom.stores", "BaseVectorStore"),
    "MetadataFilter": ("omniloom.stores", "MetadataFilter"),
    "SQLiteDocStore": ("omniloom.stores", "SQLiteDocStore"),
    "KnowledgeGovernancePipeline": ("omniloom.governance", "KnowledgeGovernancePipeline"),
    "GovernanceEngine": ("omniloom.governance", "GovernanceEngine"),
    "GovernanceConfig": ("omniloom.governance", "GovernanceConfig"),
    "govern_file": ("omniloom.governance", "govern_file"),
    "create_chunker": ("omniloom.chunking", "create_chunker"),
    "list_chunkers": ("omniloom.chunking", "list_chunkers"),
    "DocumentProfiler": ("omniloom.chunking", "DocumentProfiler"),
    "ChunkStrategyBenchmarker": ("omniloom.chunking", "ChunkStrategyBenchmarker"),
    "IngestionPipeline": ("omniloom.chunking", "IngestionPipeline"),
    "validate_chunks": ("omniloom.chunking", "validate_chunks"),
    "OmniLoomPipeline": ("omniloom.pipeline", "OmniLoomPipeline"),
    "PipelineIngestResult": ("omniloom.pipeline", "PipelineIngestResult"),
    "RAGAnswer": ("omniloom.pipeline", "RAGAnswer"),
    # Hybrid Retrieval, Post-Retrieval & Visual-Native Multimodal
    "RetrievalDocument": ("omniloom.retrieval", "RetrievalDocument"),
    "RetrievalHit": ("omniloom.retrieval", "RetrievalHit"),
    "BaseRetriever": ("omniloom.retrieval", "BaseRetriever"),
    "QueryTransformer": ("omniloom.retrieval", "QueryTransformer"),
    "RAGFlowTermWeighter": ("omniloom.retrieval", "RAGFlowTermWeighter"),
    "BM25Retriever": ("omniloom.retrieval", "BM25Retriever"),
    "SparseLexicalRetriever": ("omniloom.retrieval", "SparseLexicalRetriever"),
    "DenseRetriever": ("omniloom.retrieval", "DenseRetriever"),
    "SummaryRetriever": ("omniloom.retrieval", "SummaryRetriever"),
    "QdrantNativeHybridRetriever": ("omniloom.retrieval", "QdrantNativeHybridRetriever"),
    "HybridRetrievalOrchestrator": ("omniloom.retrieval", "HybridRetrievalOrchestrator"),
    "InstructionReranker": ("omniloom.retrieval", "InstructionReranker"),
    "ReasoningListwiseReranker": ("omniloom.retrieval", "ReasoningListwiseReranker"),
    "CRAGConfidenceGate": ("omniloom.retrieval", "CRAGConfidenceGate"),
    "ContextCompressor": ("omniloom.retrieval", "ContextCompressor"),
    "ContextAssembler": ("omniloom.retrieval", "ContextAssembler"),
    "long_context_reorder": ("omniloom.retrieval", "long_context_reorder"),
    "VisualPageAsset": ("omniloom.retrieval", "VisualPageAsset"),
    "VisualNativeRetriever": ("omniloom.retrieval", "VisualNativeRetriever"),
    "AgenticVisualQA": ("omniloom.retrieval", "AgenticVisualQA"),
    "MuveraFDEEncoder": ("omniloom.retrieval", "MuveraFDEEncoder"),
    "TokenPatchPooler": ("omniloom.retrieval", "TokenPatchPooler"),
    "GMMDynamicTopKSelector": ("omniloom.retrieval", "GMMDynamicTopKSelector"),
    "VisualPerceptionToolkit": ("omniloom.retrieval", "VisualPerceptionToolkit"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_path, attr = _LAZY_EXPORTS[name]
        mod = import_module(mod_path)
        return getattr(mod, attr)
    raise AttributeError(f"module 'omniloom' has no attribute {name!r}")


__all__ = [
    "__version__",
    "ENV_TEMPLATE",
    "OmniLoomConfig",
    "EndpointConfig",
    "SecretStr",
    "load_project_env",
    "OmniLoomError",
    "ConfigurationError",
    "OptionalDependencyError",
    "ChatResponse",
    "RerankItem",
    "OCRResult",
    "VectorRecord",
    "VectorSearchHit",
    "ModelClientProtocol",
    "VectorStoreProtocol",
    *_LAZY_EXPORTS.keys(),
]
