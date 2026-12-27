"""流式响应句柄与自动结账状态机（StreamChunk / StreamOutcome / StreamHandle / AsyncStreamHandle）。

核心防坑设计：
1. 流式碎片累积使用 ``list[str]`` 而非字符串 ``+=``，避免长输出 $O(N^2)$ 内存复制；
2. 无论调用方完整读完、循环中途提前 ``break``、还是底层断流报错，退出 ``with`` / ``async with``
   或调用 ``close()`` / ``aclose()`` 时都会幂等触发恰好一次结账回调（更新账本、校正/退回 TPM 令牌桶、
   通知熔断器、释放 HTTP 连接池连接）；
3. 若提前 ``break`` 导致未收到服务端尾包 ``usage``，自动按已接收字符估算补齐 ``completion_tokens``，
   彻底杜绝流式提前取消造成的账单黑洞与配额泄漏。
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any

from omniloom.contracts import ChatResponse
from omniloom.errors import ModelAPIError
from omniloom.models.clock import DEFAULT_CLOCK, Clock
from omniloom.models.pricing import DEFAULT_PRICING, PricingRegistry, estimate_tokens_approx
from omniloom.models.sse import SSEEvent


@dataclass(slots=True)
class StreamChunk:
    """单条 OpenAI 兼容流式增量切片。"""

    content: str = ""  # 本块增量正文文本
    reasoning_content: str = ""  # 本块增量深度思考思维链文本（如 DeepSeek reasoning_content）
    model: str = ""  # 服务端响应模型名
    finish_reason: str | None = None  # 结束原因（stop / length / tool_calls 等）
    index: int = 0  # choice 下标
    usage: dict[str, int] | None = None  # 尾包携带的精确用量信息（若有）
    request_id: str | None = None  # 服务端请求追踪 ID
    raw: dict[str, Any] | None = None  # 原始 JSON 负载


@dataclass
class StreamOutcome:
    """流式调用结束后的完整汇总与结账凭证。"""

    content: str = ""
    reasoning_content: str | None = None
    model: str = ""
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    ttft_ms: float | None = None  # 首字响应延迟（Time To First Token，毫秒）
    completed: bool = False  # 是否正常收到 [DONE] 或 finish_reason 完整结束
    cancelled: bool = False  # 是否由调用方提前 break / close 主动取消
    error: Exception | None = None  # 若流中途异常中断，记录原始异常对象
    chunk_count: int = 0
    request_id: str | None = None
    usage_estimated: bool = False  # 是否因未收到服务端 usage 而采用本地兜底估算

    def to_chat_response(self) -> ChatResponse:
        """转换为统一的 ``ChatResponse`` 契约对象。"""
        return ChatResponse(
            content=self.content,
            model=self.model,
            latency_ms=self.latency_ms,
            reasoning_content=self.reasoning_content,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            cache_hit_tokens=self.cache_hit_tokens,
            cache_miss_tokens=self.cache_miss_tokens,
            cost_usd=self.cost_usd,
            finish_reason=self.finish_reason,
            request_id=self.request_id,
            cached=False,
        )


def parse_openai_sse_event(
    event: SSEEvent,
    *,
    default_model: str = "",
    request_id: str | None = None,
) -> tuple[bool, StreamChunk | None]:
    """将单条 SSE 事件解析为 ``(is_done, StreamChunk | None)``。

    处理细节：
    - ``data: [DONE]`` 返回 ``(True, None)``；
    - 若服务端在流中推送业务错误体 ``{"error": {...}}``，抛出 ``ModelAPIError``；
    - 同时兼容常规 delta 文本块、DeepSeek ``reasoning_content`` 思维链块以及尾包纯 ``usage`` 块。
    """
    payload_str = event.data.strip()
    if not payload_str:
        return False, None
    if payload_str == "[DONE]":
        return True, None

    try:
        data = json.loads(payload_str)
    except json.JSONDecodeError:
        # 跳过非 JSON 心跳负载，避免污染正常正文
        return False, None

    if not isinstance(data, dict):
        return False, None

    if "error" in data and "choices" not in data:
        err_obj = data["error"]
        err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
        raise ModelAPIError(
            f"流式传输中服务端返回错误：{err_msg}",
            code="stream_server_error",
            retryable=False,
            request_id=request_id or data.get("id"),
            details={"raw_error": err_obj},
        )

    model_name = str(data.get("model") or default_model)
    req_id = request_id or data.get("id")
    usage_dict = _extract_usage_dict(data.get("usage"))

    choices = data.get("choices") or []
    content = ""
    reasoning = ""
    finish_reason: str | None = None
    choice_idx = 0

    if choices and isinstance(choices[0], dict):
        first = choices[0]
        choice_idx = int(first.get("index", 0))
        finish_reason = first.get("finish_reason")
        delta = first.get("delta") or {}
        if isinstance(delta, dict):
            if delta.get("content") is not None:
                content = str(delta["content"])
            # 兼容 DeepSeek / Qwen / OpenAI 兼容网关常见思维链字段名
            rc = delta.get("reasoning_content")
            if rc is None:
                rc = delta.get("reasoning")
            if rc is not None:
                reasoning = str(rc)

    if not content and not reasoning and finish_reason is None and usage_dict is None:
        return False, None

    return False, StreamChunk(
        content=content,
        reasoning_content=reasoning,
        model=model_name,
        finish_reason=finish_reason,
        index=choice_idx,
        usage=usage_dict,
        request_id=req_id,
        raw=data,
    )


def _extract_usage_dict(raw_usage: Any) -> dict[str, int] | None:
    """兼容提取 OpenAI 与 DeepSeek 的流式/非流式 usage 与前缀缓存字段。"""
    if not isinstance(raw_usage, dict):
        return None
    prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
    completion_tokens = int(raw_usage.get("completion_tokens") or 0)
    total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    cache_hit = raw_usage.get("prompt_cache_hit_tokens")
    cache_miss = raw_usage.get("prompt_cache_miss_tokens")
    if cache_hit is None:
        details = raw_usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cache_hit = details.get("cached_tokens", 0)
    hit_int = int(cache_hit or 0)
    miss_int = int(cache_miss) if cache_miss is not None else max(prompt_tokens - hit_int, 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cache_hit_tokens": hit_int,
        "cache_miss_tokens": miss_int,
    }


class _StreamStateAccumulator:
    """同步与异步流句柄共享的内部状态累积与幂等结账核心。"""

    def __init__(
        self,
        *,
        model: str,
        start_monotonic: float,
        estimated_prompt_tokens: int,
        clock: Clock,
        pricing: PricingRegistry,
        request_id: str | None = None,
    ) -> None:
        self.model = model
        self.start_monotonic = start_monotonic
        self.estimated_prompt_tokens = max(int(estimated_prompt_tokens), 0)
        self.clock = clock
        self.pricing = pricing
        self.request_id = request_id

        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.finish_reason: str | None = None
        self.usage: dict[str, int] | None = None
        self.ttft_ms: float | None = None
        self.chunk_count: int = 0
        self.done_received: bool = False
        self.error: Exception | None = None

        self._finalized: bool = False
        self._lock = threading.Lock()
        self.outcome = StreamOutcome(model=model, request_id=request_id)

    def observe(self, chunk: StreamChunk) -> None:
        """记录收到的每一块增量内容与首字延迟。"""
        self.chunk_count += 1
        if chunk.model:
            self.model = chunk.model
        if chunk.request_id and not self.request_id:
            self.request_id = chunk.request_id
        if chunk.content:
            if self.ttft_ms is None:
                self.ttft_ms = (self.clock.monotonic() - self.start_monotonic) * 1000.0
            self.content_parts.append(chunk.content)
        if chunk.reasoning_content:
            if self.ttft_ms is None:
                self.ttft_ms = (self.clock.monotonic() - self.start_monotonic) * 1000.0
            self.reasoning_parts.append(chunk.reasoning_content)
        if chunk.finish_reason is not None:
            self.finish_reason = chunk.finish_reason
        if chunk.usage is not None:
            self.usage = chunk.usage

    def build_final_outcome(self, *, cancelled: bool = False, error: Exception | None = None) -> StreamOutcome | None:
        """幂等生成最终结账 ``StreamOutcome``；若已结账则返回 None 防止重复记账。"""
        with self._lock:
            if self._finalized:
                return None
            self._finalized = True

        if error is not None:
            self.error = error
        full_content = "".join(self.content_parts)
        full_reasoning = "".join(self.reasoning_parts) or None
        latency_ms = max((self.clock.monotonic() - self.start_monotonic) * 1000.0, 0.0)

        usage_estimated = False
        if self.usage is not None and (
            self.usage.get("prompt_tokens", 0) > 0 or self.usage.get("completion_tokens", 0) > 0
        ):
            p_tok = self.usage["prompt_tokens"]
            c_tok = self.usage["completion_tokens"]
            t_tok = self.usage["total_tokens"] or (p_tok + c_tok)
            hit_tok = self.usage["cache_hit_tokens"]
            miss_tok = self.usage["cache_miss_tokens"]
        else:
            # 提前 break 或服务端未返回 usage 尾包时的精准兜底结算
            usage_estimated = True
            p_tok = self.estimated_prompt_tokens
            combined_out = full_content + (full_reasoning or "")
            c_tok = estimate_tokens_approx(combined_out) if combined_out else 0
            t_tok = p_tok + c_tok
            hit_tok = 0
            miss_tok = p_tok

        cost_usd = self.pricing.estimate_cost(
            self.model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cache_hit_tokens=hit_tok,
        )
        completed = bool((self.done_received or self.finish_reason is not None) and self.error is None and not cancelled)

        self.outcome = StreamOutcome(
            content=full_content,
            reasoning_content=full_reasoning,
            model=self.model,
            finish_reason=self.finish_reason,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            cache_hit_tokens=hit_tok,
            cache_miss_tokens=miss_tok,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            ttft_ms=self.ttft_ms,
            completed=completed,
            cancelled=cancelled and not completed,
            error=self.error,
            chunk_count=self.chunk_count,
            request_id=self.request_id,
            usage_estimated=usage_estimated,
        )
        return self.outcome


class StreamHandle:
    """同步流式对话句柄（支持 ``with`` 上下文管理器与提前 ``break`` 自动结账）。"""

    def __init__(
        self,
        event_iter: Iterator[SSEEvent],
        *,
        model: str,
        start_monotonic: float,
        estimated_prompt_tokens: int = 0,
        request_id: str | None = None,
        clock: Clock | None = None,
        pricing: PricingRegistry | None = None,
        on_close: Callable[[], None] | None = None,
        on_finalize: Callable[[StreamOutcome], None] | None = None,
    ) -> None:
        self._event_iter = event_iter
        self._on_close = on_close
        self._on_finalize = on_finalize
        self._closed = False
        self._exhausted = False
        self._acc = _StreamStateAccumulator(
            model=model,
            start_monotonic=start_monotonic,
            estimated_prompt_tokens=estimated_prompt_tokens,
            clock=clock or DEFAULT_CLOCK,
            pricing=pricing or DEFAULT_PRICING,
            request_id=request_id,
        )

    @property
    def outcome(self) -> StreamOutcome:
        """返回最终结账结果（流结束或关闭后包含完整统计）。"""
        return self._acc.outcome

    @property
    def text(self) -> str:
        """返回当前已累积的全部正文文本。"""
        return "".join(self._acc.content_parts)

    @property
    def reasoning_text(self) -> str:
        """返回当前已累积的全部深度思考思维链文本。"""
        return "".join(self._acc.reasoning_parts)

    def __enter__(self) -> StreamHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # 无论正常退出、提前 break 还是外部抛错，均保证关闭底层连接并幂等结账
        self.close(cancelled=not self._exhausted, error=exc if isinstance(exc, Exception) else None)

    def __iter__(self) -> Iterator[StreamChunk]:
        try:
            for ev in self._event_iter:
                is_done, chunk = parse_openai_sse_event(
                    ev,
                    default_model=self._acc.model,
                    request_id=self._acc.request_id,
                )
                if is_done:
                    self._acc.done_received = True
                    break
                if chunk is not None:
                    self._acc.observe(chunk)
                    # 只向上层产出包含可见内容、思维链或终止标志的切片（纯 usage 尾包已静默归入账单）
                    if chunk.content or chunk.reasoning_content or chunk.finish_reason is not None:
                        yield chunk
            self._exhausted = True
            self.close(cancelled=False)
        except GeneratorExit:
            # 捕获调用方在未使用 with 的情况下直接 break 退出循环的场景，同样立刻结账！
            self.close(cancelled=not self._exhausted)
            raise
        except Exception as exc:
            self.close(cancelled=False, error=exc)
            raise

    def collect(self) -> ChatResponse:
        """完整消费当前流并返回统一的 ``ChatResponse`` 对象。"""
        with self:
            for _ in self:
                pass
        return self.outcome.to_chat_response()

    def close(self, *, cancelled: bool = True, error: Exception | None = None) -> None:
        """幂等关闭底层 HTTP 流并触发一次且仅一次结账回调。"""
        if not self._closed:
            self._closed = True
            if self._on_close is not None:
                try:
                    self._on_close()
                except Exception:
                    pass
        final_outcome = self._acc.build_final_outcome(cancelled=cancelled, error=error)
        if final_outcome is not None and self._on_finalize is not None:
            self._on_finalize(final_outcome)


class AsyncStreamHandle:
    """异步流式对话句柄（支持 ``async with`` 与提前 ``break`` 自动结账）。"""

    def __init__(
        self,
        event_iter: AsyncIterator[SSEEvent],
        *,
        model: str,
        start_monotonic: float,
        estimated_prompt_tokens: int = 0,
        request_id: str | None = None,
        clock: Clock | None = None,
        pricing: PricingRegistry | None = None,
        on_aclose: Callable[[], Any] | None = None,
        on_finalize: Callable[[StreamOutcome], None] | None = None,
    ) -> None:
        self._event_iter = event_iter
        self._on_aclose = on_aclose
        self._on_finalize = on_finalize
        self._closed = False
        self._exhausted = False
        self._acc = _StreamStateAccumulator(
            model=model,
            start_monotonic=start_monotonic,
            estimated_prompt_tokens=estimated_prompt_tokens,
            clock=clock or DEFAULT_CLOCK,
            pricing=pricing or DEFAULT_PRICING,
            request_id=request_id,
        )

    @property
    def outcome(self) -> StreamOutcome:
        """返回最终结账结果。"""
        return self._acc.outcome

    @property
    def text(self) -> str:
        """返回当前已累积的全部正文文本。"""
        return "".join(self._acc.content_parts)

    @property
    def reasoning_text(self) -> str:
        """返回当前已累积的全部思维链文本。"""
        return "".join(self._acc.reasoning_parts)

    async def __aenter__(self) -> AsyncStreamHandle:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose(cancelled=not self._exhausted, error=exc if isinstance(exc, Exception) else None)

    async def __aiter__(self) -> AsyncIterator[StreamChunk]:
        try:
            async for ev in self._event_iter:
                is_done, chunk = parse_openai_sse_event(
                    ev,
                    default_model=self._acc.model,
                    request_id=self._acc.request_id,
                )
                if is_done:
                    self._acc.done_received = True
                    break
                if chunk is not None:
                    self._acc.observe(chunk)
                    if chunk.content or chunk.reasoning_content or chunk.finish_reason is not None:
                        yield chunk
            self._exhausted = True
            await self.aclose(cancelled=False)
        except GeneratorExit:
            # 异步生成器提前退出时同步触发结账兜底
            final_outcome = self._acc.build_final_outcome(cancelled=not self._exhausted)
            if final_outcome is not None and self._on_finalize is not None:
                self._on_finalize(final_outcome)
            raise
        except Exception as exc:
            await self.aclose(cancelled=False, error=exc)
            raise

    async def collect(self) -> ChatResponse:
        """完整消费当前异步流并返回统一的 ``ChatResponse`` 对象。"""
        async with self:
            async for _ in self:
                pass
        return self.outcome.to_chat_response()

    async def aclose(self, *, cancelled: bool = True, error: Exception | None = None) -> None:
        """幂等关闭底层异步 HTTP 流并触发一次且仅一次结账回调。"""
        if not self._closed:
            self._closed = True
            if self._on_aclose is not None:
                try:
                    maybe_coro = self._on_aclose()
                    if hasattr(maybe_coro, "__await__"):
                        await maybe_coro
                except Exception:
                    pass
        final_outcome = self._acc.build_final_outcome(cancelled=cancelled, error=error)
        if final_outcome is not None and self._on_finalize is not None:
            self._on_finalize(final_outcome)
