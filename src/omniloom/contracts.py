"""OmniLoom 跨子模块冻结接口契约（Protocols & 共享 DTO）。

所有四大核心子 SDK（models / stores / governance / chunking）基于本模块约定的稳定协议协作，
避免循环依赖并允许任意子模块独立测试或替换自定义实现。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(slots=True)
class ChatResponse:
    """统一同步/异步对话与多模态视觉调用响应对象。"""

    content: str
    model: str
    latency_ms: float
    reasoning_content: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    cost_usd: float = 0.0
    finish_reason: str | None = None
    request_id: str | None = None
    cached: bool = False
    raw: dict[str, Any] | None = None


@dataclass(slots=True)
class RerankItem:
    """硅基流动 Reranker 单条精排结果（同时兼容字典下标访问）。"""

    index: int
    score: float
    document: str = ""

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


@dataclass
class OCRResult:
    """百度 PaddleOCR 官方异步作业解析结果（同时兼容属性与字典风格读取）。"""

    model: str
    full_markdown: str
    pages: list[dict[str, Any]] = field(default_factory=list)
    job_id: str = ""
    elapsed_ms: float = 0.0
    fallback_triggered: bool = False
    raw_jsonl_url: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        return self.meta[key]

    def get(self, key: str, default: Any = None) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        return self.meta.get(key, default)


@dataclass(slots=True)
class VectorRecord:
    """跨六大异构向量库通用的单条向量记录契约。"""

    id: str
    vector: list[float] | np.ndarray
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VectorSearchHit:
    """跨六大异构向量库统一的检索命中结果契约。"""

    id: str
    score: float
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ModelClientProtocol(Protocol):
    """OmniLoom 大模型统一客户端标准协议（供 governance / chunking / pipeline 依赖注入）。"""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResponse: ...

    def chat_with_image(
        self,
        prompt: str,
        image: str | Path | bytes,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
    ) -> ChatResponse: ...

    def chat_with_images(
        self,
        prompt: str,
        images: Sequence[str | Path | bytes],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
    ) -> ChatResponse: ...

    def llm_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> str: ...

    def llm_cached_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> dict[str, Any]: ...

    def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        dimensions: int | None = None,
        normalize: bool = True,
        model: str | None = None,
        instruction: str | None = None,
    ) -> np.ndarray: ...

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        model: str | None = None,
        return_documents: bool = True,
        instruction: str | None = None,
    ) -> list[RerankItem]: ...

    def parse_with_paddle_ocr(
        self,
        file_path_or_url: str | Path,
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        output_dir: str | Path | None = None,
        poll_interval_s: float = 3.0,
        pending_fallback_s: float = 25.0,
        max_wait_s: float = 180.0,
    ) -> OCRResult: ...

    def ledger_summary(self) -> dict[str, Any]: ...


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """OmniLoom 异构向量库统一抽象协议（FAISS / Qdrant / Milvus / Chroma / LanceDB / Redis / NumPy）。"""

    engine_name: str
    collection_name: str

    def create_collection(
        self,
        name: str | None = None,
        dimension: int | None = None,
        *,
        metric: str = "cosine",
        recreate: bool = False,
        **kwargs: Any,
    ) -> None: ...

    def has_collection(self, name: str | None = None) -> bool: ...

    def drop_collection(self, name: str | None = None) -> None: ...

    def upsert(
        self,
        records: Sequence[VectorRecord],
        *,
        collection: str | None = None,
        batch_size: int = 256,
    ) -> int: ...

    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        top_k: int = 5,
        filters: Any = None,
        collection: str | None = None,
        **kwargs: Any,
    ) -> list[VectorSearchHit]: ...

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        filters: Any = None,
        doc_id: str | None = None,
        collection: str | None = None,
    ) -> int: ...

    def get(
        self,
        ids: Sequence[str],
        *,
        collection: str | None = None,
    ) -> list[VectorRecord]: ...

    def count(
        self,
        *,
        filters: Any = None,
        collection: str | None = None,
    ) -> int: ...

    def health_check(self) -> dict[str, Any]: ...

    def close(self) -> None: ...
