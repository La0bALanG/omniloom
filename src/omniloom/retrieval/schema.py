"""OmniLoom 检索与后检索子包（`omniloom.retrieval`）统一数据契约与多通道协议。

覆盖视觉原生多模态检索、查询变换与多路混合检索以及后检索精排 / CRAG 门控 / 上下文压缩组装
的全部标准化数据实体及可插拔 `BaseRetriever` 抽象基类（借鉴 ApeRAG 多通道解耦架构）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

ACCESS_LEVEL_RANK: dict[str, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
}


@dataclass(slots=True)
class RetrievalDocument:
    """统一检索文档切片实体（兼容文本切片、治理元数据、父子回溯与时效/权限/权威度字段）。"""

    chunk_id: str
    doc_id: str
    text: str
    clean_text: str = ""
    parent_id: str = ""
    parent_text: str = ""
    section_path: str = ""
    department: str = "general"
    effective_date: str = "2025-07-01"
    effective_year: int = 2025
    status: str = "active"  # active | deprecated | draft
    access_level: str = "internal"  # public | internal | confidential
    authority_score: float = 0.85
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.clean_text:
            self.clean_text = self.text
        if not self.parent_id:
            self.parent_id = self.doc_id
        if not self.parent_text:
            self.parent_text = self.clean_text


@dataclass(slots=True)
class RetrievalHit:
    """统一检索/融合/精排单条命中结果。"""

    document: RetrievalDocument
    score: float
    source: str = "hybrid"
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return self.document.chunk_id

    @property
    def doc_id(self) -> str:
        return self.document.doc_id


@dataclass(slots=True)
class QueryTransformResult:
    """查询优化变换结果（支持单句改写、多查询扩展、分解、CoT、HyDE 与 Self-Query 过滤解析）。"""

    original_query: str
    strategy: str
    queries: list[str]
    filters: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    guarded: bool = False
    notes: str = ""


@dataclass(slots=True)
class ListwiseRerankResult:
    """三阶段 Reasoning Listwise 列表重排输出（含可审计推理理由与重排命中序列）。"""

    hits: list[RetrievalHit]
    order_indices: list[int]
    reason: str = ""
    latency_ms: float = 0.0
    fallback_used: bool = False


@dataclass(slots=True)
class CRAGDecision:
    """CRAG 三态置信度门控决策结果（CORRECT / AMBIGUOUS / INCORRECT）。"""

    state: Literal["correct", "ambiguous", "incorrect"]
    action: str
    top_score: float
    initial_score: float
    hits: list[RetrievalHit] = field(default_factory=list)
    rewritten_query: str | None = None
    refused: bool = False
    latency_ms: float = 0.0


@dataclass(slots=True)
class ContextAssemblyResult:
    """ContextAssembler 终极组装输出（含引用锚点 XML 上下文、冲突审计与精确 Token 账本）。"""

    context: str
    input_count: int
    kept_count: int
    used_tokens: int
    kept_ids: list[str] = field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)
    evidence_map: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class VisualPageAsset:
    """视觉原生多模态页图资产（无缝对齐 `omniloom.governance` 导出的 `vision_index.json`）。"""

    page_id: str
    doc_id: str
    page_num: int
    image_path: str
    width: int = 0
    height: int = 0
    dpi: int = 150
    asset_md5: str = ""
    patch_tokens_28x28: int = 0
    visual_block_count: int = 0
    governed_text: str = ""
    route_tier: str = "vision_native"  # vision_native | text_first
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VisualSearchHit:
    """视觉原生检索或双轨混合 RRF 的单页命中结果。"""

    page: VisualPageAsset
    score: float
    source: str = "vl_embedding"
    rank: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GMMSelectionResult:
    """ViDoRAG 双分量高斯混合模型（GMM）自适应动态 Top-K 选页诊断结果。"""

    selected_ids: list[str]
    dynamic_k: int
    posteriors: list[float]
    scores: list[float]
    mu_high: float = 0.0
    mu_low: float = 0.0
    std_high: float = 0.0
    std_low: float = 0.0
    separation: float = 0.0
    decision_mode: str = "gmm_bimodal_cutoff"


@dataclass(slots=True)
class VisualAnswerResult:
    """视觉原生 RAG（单页/跨页/主动缩放/视觉工具箱）端到端推理结果。"""

    question: str
    answer: str
    selected_pages: list[VisualPageAsset] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    gmm_result: GMMSelectionResult | None = None
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseRetriever(ABC):
    """ApeRAG 风格统一多通道检索抽象基类。

    文本稠密、BM25/RAGFlow、神经稀疏、摘要索引、Qdrant 原生混合、视觉原生多模态以及未来 GraphRAG 通道
    均可实现该接口并直接注册进 `HybridRetrievalOrchestrator`。
    """

    channel_name: str = "base"

    @abstractmethod
    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        """执行单通道检索并返回按相关性降序排列的 `list[RetrievalHit]`。"""
        ...
