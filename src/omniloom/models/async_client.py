"""OmniLoom 异步大模型高可用统一客户端（AsyncOmniModelClient）。

基于 ``httpx.AsyncClient`` 连接池构建原生异步调用链路，与同步客户端共享相同的配置体系、
定价表、高可用中间件策略（重试预算、双令牌桶异步预扣-校正-退回、预算保险丝、原子磁盘缓存、
三态熔断器、多端点故障转移池与脱敏日志），并提供基于 ``asyncio.Semaphore`` 的保序信号量并发批处理。
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.config import EndpointConfig, OmniLoomConfig
from omniloom.contracts import ChatResponse, RerankItem
from omniloom.errors import ModelAPIError
from omniloom.models.breaker import CircuitBreaker
from omniloom.models.client import (
    build_chat_payload,
    build_chat_url,
    build_vlm_messages,
    deserialize_chat_response_from_cache,
    parse_chat_completion_response,
    serialize_chat_response_for_cache,
)
from omniloom.models.clock import DEFAULT_CLOCK, Clock
from omniloom.models.middleware import (
    BudgetGuard,
    DiskResponseCache,
    DualTokenBucketRateLimiter,
    RedactingLogger,
    RequestContext,
    RetryBudget,
    RetryPolicy,
    UsageLedger,
    active_ledger_var,
)
from omniloom.models.pool import BatchItemResult, EndpointPool
from omniloom.models.pricing import DEFAULT_PRICING, PricingRegistry, estimate_tokens_approx
from omniloom.models.siliconflow import SiliconFlowAdapter
from omniloom.models.sse import aiter_sse_events
from omniloom.models.stream import AsyncStreamHandle, StreamOutcome
from omniloom.models.transport import AsyncHTTPTransport, extract_request_id


class AsyncOmniModelClient:
    """OmniLoom 生产级异步大模型统一客户端（支持 ``async with`` 自动清理连接池）。"""

    def __init__(
        self,
        config: OmniLoomConfig | None = None,
        *,
        env_file: str | Path | None = None,
        clock: Clock | None = None,
        transport: AsyncHTTPTransport | None = None,
        pricing: PricingRegistry | None = None,
        cache: DiskResponseCache | None = None,
        rate_limiter: DualTokenBucketRateLimiter | None = None,
        budget_guard: BudgetGuard | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        retry_policy: RetryPolicy | None = None,
        ledger: UsageLedger | None = None,
        logger: RedactingLogger | None = None,
        endpoint_strategy: str = "priority",
        **config_overrides: Any,
    ) -> None:
        self.config = config or OmniLoomConfig.from_env(env_file=env_file, **config_overrides)
        self._clock = clock or DEFAULT_CLOCK
        self._pricing = pricing or DEFAULT_PRICING
        self.ledger = ledger or UsageLedger(clock=self._clock)

        self.logger = logger or RedactingLogger("omniloom.models.async")
        for secret in (
            self.config.llm_api_key,
            self.config.vlm_api_key,
            self.config.siliconflow_api_key,
            self.config.paddle_ocr_token,
            *(ep.api_key for ep in self.config.llm_fallbacks),
        ):
            self.logger.register_secret(secret)

        self._owns_transport = transport is None
        self._transport = transport or AsyncHTTPTransport(
            connect_timeout=self.config.connect_timeout,
            read_timeout=self.config.timeout,
            clock=self._clock,
        )
        self._closed = False

        if retry_policy is not None:
            self.retry_policy = retry_policy
        else:
            budget = RetryBudget(max_retry_ratio=self.config.retry_budget_ratio)
            self.retry_policy = RetryPolicy(
                max_retries=self.config.max_retries,
                base_delay=self.config.retry_base_delay,
                max_delay=self.config.retry_max_delay,
                budget=budget,
                clock=self._clock,
            )

        self.rate_limiter = rate_limiter or DualTokenBucketRateLimiter(
            rpm_limit=self.config.rpm_limit,
            tpm_limit=self.config.tpm_limit,
            clock=self._clock,
        )
        self.budget_guard = budget_guard or (
            BudgetGuard(self.config.budget_limit_usd) if self.config.budget_limit_usd is not None else None
        )
        self.cache = cache or (
            DiskResponseCache(
                self.config.cache_dir,
                ttl_seconds=self.config.cache_ttl_seconds,
                clock=self._clock,
            )
            if self.config.cache_dir
            else None
        )
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=self.config.circuit_failure_threshold,
            recovery_timeout=self.config.circuit_recovery_timeout,
            clock=self._clock,
            name="async-llm-primary",
        )

        primary_ep = EndpointConfig(
            name="primary",
            base_url=self.config.llm_base_url,
            api_key=self.config.llm_api_key,
            model=self.config.llm_model,
        )
        all_eps = [primary_ep, *self.config.llm_fallbacks]
        self.endpoint_pool: EndpointPool | None = (
            EndpointPool(
                all_eps,
                strategy=endpoint_strategy,
                failure_threshold=self.config.circuit_failure_threshold,
                recovery_timeout=self.config.circuit_recovery_timeout,
                clock=self._clock,
            )
            if len(all_eps) > 1
            else None
        )

        self.siliconflow = SiliconFlowAdapter(
            self.config,
            async_transport=self._transport,
            retry_policy=self.retry_policy,
            circuit_breaker=CircuitBreaker(
                failure_threshold=self.config.circuit_failure_threshold,
                recovery_timeout=self.config.circuit_recovery_timeout,
                clock=self._clock,
                name="async-siliconflow",
            ),
            budget_guard=self.budget_guard,
            ledger=self.ledger,
            pricing=self._pricing,
            clock=self._clock,
        )

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _record_chat_usage(
        self,
        *,
        call_type: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache_hit_tokens: int,
        cost_usd: float,
        latency_ms: float,
        cached: bool,
        request_id: str | None,
    ) -> None:
        if self.budget_guard is not None and not cached and cost_usd > 0:
            self.budget_guard.record_spend(cost_usd)

        ledgers = [self.ledger]
        scoped = active_ledger_var.get()
        if scoped is not None and scoped is not self.ledger:
            ledgers.append(scoped)
        for target in ledgers:
            target.record(
                call_type=call_type,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_hit_tokens=cache_hit_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                cached=cached,
                request_id=request_id,
            )

    async def _aexecute_chat_request(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str | None,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        response_format: dict[str, Any] | None,
        tools: list[dict[str, Any]] | None,
        extra_body: dict[str, Any] | None,
        use_vlm_credentials: bool,
        call_type: str,
        use_cache: bool,
    ) -> ChatResponse:
        if use_vlm_credentials:
            self.config.require_vlm()
            default_model = self.config.vlm_model
        else:
            self.config.require_llm()
            default_model = self.config.llm_model

        target_model = model or default_model
        ctx = RequestContext(
            operation=call_type,
            model=target_model,
            estimated_tokens=estimate_tokens_approx(messages) + max(int(max_tokens), 0),
        )

        # 1. 磁盘缓存命中检测
        cache_key: str | None = None
        if use_cache and self.cache is not None and float(temperature) == 0.0:
            cache_key = DiskResponseCache.make_key(
                {
                    "op": call_type,
                    "model": target_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "enable_thinking": enable_thinking,
                    "response_format": response_format,
                    "tools": tools,
                    "extra_body": extra_body,
                }
            )
            ctx.cache_key = cache_key
            t_cache = self._clock.monotonic()
            cached_data = self.cache.get(cache_key)
            if cached_data is not None:
                resp = deserialize_chat_response_from_cache(
                    cached_data,
                    latency_ms=(self._clock.monotonic() - t_cache) * 1000.0,
                )
                self._record_chat_usage(
                    call_type=call_type,
                    model=resp.model,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cache_hit_tokens=resp.cache_hit_tokens,
                    cost_usd=0.0,
                    latency_ms=resp.latency_ms,
                    cached=True,
                    request_id=resp.request_id,
                )
                return resp

        if self.budget_guard is not None:
            self.budget_guard.check_budget()

        t0 = self._clock.monotonic()
        reservation = await self.rate_limiter.areserve(ctx.estimated_tokens)
        try:

            async def _asend_to_endpoint(ep: EndpointConfig) -> tuple[dict[str, Any], dict[str, str], str]:
                ep_model = model or ep.model
                payload = build_chat_payload(
                    messages,
                    model=ep_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                    response_format=response_format,
                    tools=tools,
                    extra_body=extra_body,
                    stream=False,
                )
                url = build_chat_url(ep.base_url)
                headers = {
                    "Authorization": f"Bearer {ep.api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                }
                body, resp_headers = await self._transport.arequest_json(
                    "POST",
                    url,
                    headers=headers,
                    json_body=payload,
                    timeout=self.config.timeout,
                    provider=ep.name,
                )
                return body, resp_headers, ep_model

            if not use_vlm_credentials and self.endpoint_pool is not None:

                async def _acall_with_retry(ep: EndpointConfig) -> tuple[dict[str, Any], dict[str, str], str]:
                    return await self.retry_policy.aexecute(lambda: _asend_to_endpoint(ep))

                (body, resp_headers, used_model), hit_ep = await self.endpoint_pool.aexecute(_acall_with_retry)
                ctx.endpoint_name = hit_ep.name
            else:
                single_ep = EndpointConfig(
                    name="vlm" if use_vlm_credentials else "primary",
                    base_url=self.config.vlm_base_url if use_vlm_credentials else self.config.llm_base_url,
                    api_key=self.config.vlm_api_key if use_vlm_credentials else self.config.llm_api_key,
                    model=target_model,
                )
                body, resp_headers, used_model = await self.retry_policy.aexecute(
                    lambda: self.circuit_breaker.acall(lambda: _asend_to_endpoint(single_ep))
                )

            latency_ms = (self._clock.monotonic() - t0) * 1000.0
            resp = parse_chat_completion_response(
                body,
                fallback_model=used_model,
                latency_ms=latency_ms,
                pricing=self._pricing,
                headers=resp_headers,
            )
            actual_tokens = resp.total_tokens or (resp.prompt_tokens + resp.completion_tokens)
            reservation.reconcile(actual_tokens)
        except BaseException:
            reservation.refund(refund_rpm=False)
            raise

        self._record_chat_usage(
            call_type=call_type,
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cache_hit_tokens=resp.cache_hit_tokens,
            cost_usd=resp.cost_usd,
            latency_ms=resp.latency_ms,
            cached=False,
            request_id=resp.request_id,
        )
        if cache_key is not None and self.cache is not None:
            self.cache.set(cache_key, serialize_chat_response_for_cache(resp))
        return resp

    async def achat(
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
        use_cache: bool = True,
    ) -> ChatResponse:
        """异步发起 OpenAI 兼容大语言模型对话请求。"""
        return await self._aexecute_chat_request(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            response_format=response_format,
            tools=tools,
            extra_body=extra_body,
            use_vlm_credentials=False,
            call_type="chat",
            use_cache=use_cache,
        )

    async def astream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> AsyncStreamHandle:
        """异步两阶段高可用流式对话：阶段一受重试与熔断保护，阶段二返回 ``AsyncStreamHandle``。"""
        self.config.require_llm()
        target_model = model or self.config.llm_model
        est_prompt_tokens = estimate_tokens_approx(messages)
        est_total_tokens = est_prompt_tokens + max(int(max_tokens), 0)

        if self.budget_guard is not None:
            self.budget_guard.check_budget()

        t0 = self._clock.monotonic()
        reservation = await self.rate_limiter.areserve(est_total_tokens)

        async def _aopen_stream(ep: EndpointConfig) -> tuple[Any, Any, dict[str, str], str]:
            ep_model = model or ep.model
            payload = build_chat_payload(
                messages,
                model=ep_model,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                tools=tools,
                extra_body=extra_body,
                stream=True,
            )
            url = build_chat_url(ep.base_url)
            headers = {
                "Authorization": f"Bearer {ep.api_key.get_secret_value()}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            }
            byte_aiter, aclose_fn, resp_headers = await self._transport.astream_bytes(
                "POST",
                url,
                headers=headers,
                json_body=payload,
                timeout=self.config.timeout,
                provider=ep.name,
            )
            return byte_aiter, aclose_fn, resp_headers, ep_model

        try:
            if self.endpoint_pool is not None:
                (byte_aiter, aclose_fn, resp_headers, used_model), _ = await self.endpoint_pool.aexecute(
                    lambda ep: self.retry_policy.aexecute(lambda: _aopen_stream(ep))
                )
            else:
                primary_ep = EndpointConfig(
                    name="primary",
                    base_url=self.config.llm_base_url,
                    api_key=self.config.llm_api_key,
                    model=target_model,
                )
                byte_aiter, aclose_fn, resp_headers, used_model = await self.retry_policy.aexecute(
                    lambda: self.circuit_breaker.acall(lambda: _aopen_stream(primary_ep))
                )
        except BaseException:
            reservation.refund(refund_rpm=False)
            raise

        captured_scoped_ledger = active_ledger_var.get()

        def _on_finalize(outcome: StreamOutcome) -> None:
            actual_total = outcome.total_tokens or (outcome.prompt_tokens + outcome.completion_tokens)
            if outcome.chunk_count == 0 and outcome.error is not None:
                reservation.refund(refund_rpm=False)
            else:
                reservation.reconcile(actual_total)

            if self.budget_guard is not None and outcome.cost_usd > 0:
                self.budget_guard.record_spend(outcome.cost_usd)

            ledgers = [self.ledger]
            if captured_scoped_ledger is not None and captured_scoped_ledger is not self.ledger:
                ledgers.append(captured_scoped_ledger)
            for target in ledgers:
                target.record(
                    call_type="stream",
                    model=outcome.model or used_model,
                    prompt_tokens=outcome.prompt_tokens,
                    completion_tokens=outcome.completion_tokens,
                    cache_hit_tokens=outcome.cache_hit_tokens,
                    cost_usd=outcome.cost_usd,
                    latency_ms=outcome.latency_ms,
                    cached=False,
                    request_id=outcome.request_id,
                )

        return AsyncStreamHandle(
            aiter_sse_events(byte_aiter),
            model=used_model,
            start_monotonic=t0,
            estimated_prompt_tokens=est_prompt_tokens,
            request_id=extract_request_id(resp_headers),
            clock=self._clock,
            pricing=self._pricing,
            on_aclose=aclose_fn,
            on_finalize=_on_finalize,
        )

    async def achat_with_image(
        self,
        prompt: str,
        image: str | Path | bytes,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
    ) -> ChatResponse:
        """异步调用 OpenAI 兼容多模态视觉模型理解单张图像。"""
        return await self.achat_with_images(
            prompt=prompt,
            images=[image],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
        )

    async def achat_with_images(
        self,
        prompt: str,
        images: Sequence[str | Path | bytes],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
        max_side: int | None = None,
    ) -> ChatResponse:
        """异步调用 OpenAI 兼容多模态视觉模型理解多张图像。"""
        messages = build_vlm_messages(prompt, images, system_prompt=system_prompt, max_side=max_side)
        return await self._aexecute_chat_request(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            response_format=None,
            tools=None,
            extra_body=None,
            use_vlm_credentials=True,
            call_type="vlm",
            use_cache=False,
        )

    async def aembed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        dimensions: int | None = None,
        normalize: bool = True,
        model: str | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """异步批量调用硅基流动文本向量化接口。"""
        return await self.siliconflow.aembed_texts(
            texts,
            batch_size=batch_size,
            dimensions=dimensions,
            normalize=normalize,
            model=model,
            instruction=instruction,
        )

    async def arerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        model: str | None = None,
        return_documents: bool = True,
        instruction: str | None = None,
    ) -> list[RerankItem]:
        """异步调用硅基流动交叉精排接口（支持原生业务规则 ``instruction``）。"""
        return await self.siliconflow.arerank(
            query,
            documents,
            top_n=top_n,
            model=model,
            return_documents=return_documents,
            instruction=instruction,
        )

    async def abatch_chat(
        self,
        message_batches: Sequence[list[dict[str, Any]]],
        *,
        max_concurrency: int = 8,
        raise_on_error: bool = False,
        **chat_kwargs: Any,
    ) -> list[BatchItemResult[ChatResponse]]:
        """基于 ``asyncio.Semaphore`` 信号量限流并发执行多组异步对话（保序、绝不吞异常）。"""
        total = len(message_batches)
        if total == 0:
            return []

        sem = asyncio.Semaphore(max(int(max_concurrency), 1))

        async def _worker(idx: int, msgs: list[dict[str, Any]]) -> BatchItemResult[ChatResponse]:
            async with sem:
                t0 = self._clock.monotonic()
                try:
                    resp = await self.achat(msgs, **chat_kwargs)
                    return BatchItemResult(
                        index=idx,
                        ok=True,
                        value=resp,
                        error=None,
                        latency_ms=(self._clock.monotonic() - t0) * 1000.0,
                    )
                except Exception as exc:
                    return BatchItemResult(
                        index=idx,
                        ok=False,
                        value=None,
                        error=exc,
                        latency_ms=(self._clock.monotonic() - t0) * 1000.0,
                    )

        results = list(await asyncio.gather(*(_worker(i, m) for i, m in enumerate(message_batches))))
        if raise_on_error:
            failed = [r for r in results if not r.ok]
            if failed:
                detail = "; ".join(f"#{r.index}: {type(r.error).__name__}({r.error})" for r in failed)
                raise ModelAPIError(
                    f"异步批量对话共 {total} 条，其中 {len(failed)} 条失败：{detail}",
                    code="batch_partial_failure",
                    retryable=False,
                    details={"total": total, "failed": len(failed)},
                )
        return results

    def ledger_summary(self) -> dict[str, Any]:
        """返回当前异步客户端的累计计量与成本汇总。"""
        return self.ledger.summary()

    async def aclose(self) -> None:
        """安全关闭内部异步连接池（不破坏外部共享注入的传输层）。"""
        if not self._closed:
            self._closed = True
            if self._owns_transport:
                await self._transport.aclose()

    async def __aenter__(self) -> AsyncOmniModelClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
