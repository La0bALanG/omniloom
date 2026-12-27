"""OmniLoom 大模型通用 API 高可用调用子 SDK（``omniloom.models``）。

核心能力覆盖：
- OpenAI 兼容大语言模型（LLM）与多模态视觉模型（VLM）同步/异步/流式调用；
- 硅基流动（SiliconFlow）文本与原生 VL 图像 Embedding / Reranker 专属适配；
- 百度 PaddleOCR 官方异步作业 API 专属适配（支持队列拥堵自动平滑降级）；
- 全套生产级高可用组件：可注入时钟、bytes 级增量 SSE、流式自动结账句柄、重试预算、
  RPM/TPM 双令牌桶预扣退回、计费账本与预算保险丝、原子磁盘缓存、脱敏日志、三态单探针熔断器、
  多端点故障转移池、并发批量执行器、多轮对话管理器与内置故障注入 Mock Server。
"""

from __future__ import annotations

from omniloom.models.async_client import AsyncOmniModelClient
from omniloom.models.breaker import CircuitBreaker, CircuitState
from omniloom.models.client import OmniModelClient
from omniloom.models.clock import DEFAULT_CLOCK, Clock, FakeClock, SystemClock
from omniloom.models.conversation import Conversation
from omniloom.models.middleware import (
    BudgetGuard,
    DiskResponseCache,
    DualTokenBucketRateLimiter,
    MiddlewareChain,
    RateLimitReservation,
    RedactingFilter,
    RedactingLogger,
    RequestContext,
    RetryBudget,
    RetryPolicy,
    UsageLedger,
    UsageRecord,
    active_ledger_var,
    ledger_scope,
    redact_secrets,
)
from omniloom.models.mock_server import MockOpenAIServer, MockRule, RecordedRequest
from omniloom.models.paddle_ocr import PaddleOCRAdapter
from omniloom.models.pool import BatchExecutor, BatchItemResult, BatchSummary, EndpointPool
from omniloom.models.pricing import (
    DEFAULT_PRICING,
    DEFAULT_PRICING_TABLE,
    ModelPrice,
    PricingRegistry,
    estimate_cost_usd,
    estimate_tokens_approx,
)
from omniloom.models.siliconflow import (
    DEFAULT_VL_EMBEDDING_MODEL,
    DEFAULT_VL_RERANKER_MODEL,
    SiliconFlowAdapter,
    cosine_similarity,
    encode_image_to_data_uri,
    l2_normalize_rows,
)
from omniloom.models.sse import IncrementalSSEParser, SSEEvent, aiter_sse_events, iter_sse_events
from omniloom.models.stream import AsyncStreamHandle, StreamChunk, StreamHandle, StreamOutcome
from omniloom.models.transport import (
    AsyncHTTPTransport,
    RawHTTPResponse,
    SyncHTTPTransport,
    map_http_status_to_error,
    parse_retry_after,
)

__all__ = [
    # 核心同步/异步门面与多轮对话
    "OmniModelClient",
    "AsyncOmniModelClient",
    "Conversation",
    # 可注入时钟
    "Clock",
    "SystemClock",
    "FakeClock",
    "DEFAULT_CLOCK",
    # 定价与 Token 估算
    "ModelPrice",
    "PricingRegistry",
    "DEFAULT_PRICING_TABLE",
    "DEFAULT_PRICING",
    "estimate_cost_usd",
    "estimate_tokens_approx",
    # SSE 与流式句柄
    "SSEEvent",
    "IncrementalSSEParser",
    "iter_sse_events",
    "aiter_sse_events",
    "StreamChunk",
    "StreamOutcome",
    "StreamHandle",
    "AsyncStreamHandle",
    # 高可用中间件与账本
    "RetryBudget",
    "RetryPolicy",
    "DualTokenBucketRateLimiter",
    "RateLimitReservation",
    "UsageRecord",
    "UsageLedger",
    "BudgetGuard",
    "DiskResponseCache",
    "RedactingFilter",
    "RedactingLogger",
    "redact_secrets",
    "RequestContext",
    "MiddlewareChain",
    "active_ledger_var",
    "ledger_scope",
    # 熔断器、多端点故障转移池与并发批处理
    "CircuitState",
    "CircuitBreaker",
    "EndpointPool",
    "BatchExecutor",
    "BatchItemResult",
    "BatchSummary",
    # 传输层
    "RawHTTPResponse",
    "SyncHTTPTransport",
    "AsyncHTTPTransport",
    "map_http_status_to_error",
    "parse_retry_after",
    # 平台专属适配器
    "SiliconFlowAdapter",
    "DEFAULT_VL_EMBEDDING_MODEL",
    "DEFAULT_VL_RERANKER_MODEL",
    "encode_image_to_data_uri",
    "l2_normalize_rows",
    "cosine_similarity",
    "PaddleOCRAdapter",
    # 本地故障注入 Mock Server
    "MockOpenAIServer",
    "MockRule",
    "RecordedRequest",
]
