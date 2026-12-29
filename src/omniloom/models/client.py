"""OmniLoom 同步大模型高可用统一客户端（OmniModelClient）。

核心职责：
作为 OmniLoom 全栈模型层的同步主门面，严格实现 ``omniloom.contracts.ModelClientProtocol``，
一站式整合四大能力与全套高可用防护：
1. OpenAI 兼容 LLM 对话与流式输出（DeepSeek / OpenAI / OneAPI / vLLM / 任意兼容中转站，严禁 Anthropic 私有协议）；
2. OpenAI 兼容 VLM 多模态单图/多图理解（支持本地路径 / 原始 bytes / 公网 URL / Base64 Data URI）；
3. 硅基流动 SiliconFlow 文本/多模态 VL Embedding 与 Reranker（MRL、指令前缀、index 保序、float64 L2 归一化、``image_tokens > 0`` 熔断）；
4. 百度 PaddleOCR 官方异步作业 API（队列满/长排队自动降级 ``PP-StructureV3``）；
5. 生产级高可用防护：可注入时钟、洋葱中间件（重试+Retry-After+重试预算、RPM/TPM 双令牌桶预扣-校正-退回、
   计费账本与跨线程 ``contextvars`` 归集、成本预算保险丝、原子磁盘缓存、密钥脱敏日志）、
   三态单探针熔断器、多端点故障转移池与并发批量执行器。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.config import EndpointConfig, OmniLoomConfig
from omniloom.contracts import ChatResponse, OCRResult, RerankItem
from omniloom.errors import InvalidRequestError, ModelAPIError
from omniloom.models.breaker import CircuitBreaker
from omniloom.models.clock import DEFAULT_CLOCK, Clock
from omniloom.models.conversation import Conversation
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
from omniloom.models.paddle_ocr import PaddleOCRAdapter
from omniloom.models.pool import BatchExecutor, BatchItemResult, EndpointPool
from omniloom.models.pricing import DEFAULT_PRICING, PricingRegistry, estimate_tokens_approx
from omniloom.models.siliconflow import (
    DEFAULT_VL_EMBEDDING_MODEL,
    DEFAULT_VL_RERANKER_MODEL,
    SiliconFlowAdapter,
    encode_image_to_data_uri,
)
from omniloom.models.sse import iter_sse_events
from omniloom.models.stream import StreamHandle, StreamOutcome, _extract_usage_dict
from omniloom.models.transport import SyncHTTPTransport, extract_request_id


def build_chat_url(base_url: str) -> str:
    """按 OpenAI 兼容协议规范拼接 ``chat/completions`` 端点地址。"""
    base = (base_url or "").strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def build_chat_payload(
    messages: list[dict[str, Any]],
    *,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    enable_thinking: bool = False,
    response_format: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    """组装标准 OpenAI 兼容对话请求体（智能适配 DeepSeek thinking 开关而不污染通用网关）。"""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    if response_format is not None:
        payload["response_format"] = response_format
    if tools is not None:
        payload["tools"] = tools

    # DeepSeek 思考开关适配：仅在显式开启或模型为 DeepSeek 系列时注入 thinking 字段
    is_deepseek_model = "deepseek" in model.lower()
    if enable_thinking:
        payload["thinking"] = {"type": "enabled"}
    elif is_deepseek_model:
        payload["thinking"] = {"type": "disabled"}

    if extra_body:
        payload.update(extra_body)
    return payload


def build_vlm_messages(
    prompt: str,
    images: Sequence[str | Path | bytes],
    *,
    system_prompt: str | None = None,
    max_side: int | None = None,
) -> list[dict[str, Any]]:
    """构造标准 OpenAI 多模态视觉输入消息（支持单图与多图联合推理）。"""
    if not images:
        raise InvalidRequestError("多模态视觉调用至少需要提供 1 张有效图像。")

    content_parts: list[dict[str, Any]] = []
    if len(images) == 1:
        content_parts.append({"type": "text", "text": prompt})
        content_parts.append(
            {"type": "image_url", "image_url": {"url": encode_image_to_data_uri(images[0], max_side=max_side)}}
        )
    else:
        for idx, img in enumerate(images, start=1):
            content_parts.append({"type": "text", "text": f"【图像 {idx}】"})
            content_parts.append(
                {"type": "image_url", "image_url": {"url": encode_image_to_data_uri(img, max_side=max_side)}}
            )
        content_parts.append({"type": "text", "text": prompt})

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content_parts})
    return messages


def parse_chat_completion_response(
    body: dict[str, Any],
    *,
    fallback_model: str,
    latency_ms: float,
    pricing: PricingRegistry,
    headers: dict[str, str] | None = None,
) -> ChatResponse:
    """将 OpenAI 兼容 ``chat/completions`` JSON 响应解析为统一 ``ChatResponse`` 对象。"""
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ModelAPIError(
            "服务端响应缺少有效 choices 字段。",
            code="invalid_response",
            retryable=False,
            request_id=extract_request_id(headers) or body.get("id"),
            details={"body_keys": list(body.keys())},
        )

    first = choices[0]
    msg = first.get("message") or {}
    content = "" if msg.get("content") is None else str(msg.get("content"))
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    reasoning_str = None if reasoning is None else str(reasoning)
    finish_reason = first.get("finish_reason")
    actual_model = str(body.get("model") or fallback_model)
    req_id = extract_request_id(headers) or body.get("id")

    usage = _extract_usage_dict(body.get("usage")) or {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 0,
    }
    cost_usd = pricing.estimate_cost(
        actual_model,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        cache_hit_tokens=usage["cache_hit_tokens"],
    )

    return ChatResponse(
        content=content,
        model=actual_model,
        latency_ms=round(latency_ms, 2),
        reasoning_content=reasoning_str,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        total_tokens=usage["total_tokens"],
        cache_hit_tokens=usage["cache_hit_tokens"],
        cache_miss_tokens=usage["cache_miss_tokens"],
        cost_usd=cost_usd,
        finish_reason=finish_reason,
        request_id=req_id,
        cached=False,
        raw=body,
    )


def serialize_chat_response_for_cache(resp: ChatResponse) -> dict[str, Any]:
    """将 ``ChatResponse`` 序列化为可安全落盘的 JSON 字典（不含庞大原始体）。"""
    return {
        "content": resp.content,
        "model": resp.model,
        "reasoning_content": resp.reasoning_content,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "total_tokens": resp.total_tokens,
        "cache_hit_tokens": resp.cache_hit_tokens,
        "cache_miss_tokens": resp.cache_miss_tokens,
        "cost_usd": resp.cost_usd,
        "finish_reason": resp.finish_reason,
        "request_id": resp.request_id,
    }


def deserialize_chat_response_from_cache(data: dict[str, Any], *, latency_ms: float) -> ChatResponse:
    """从磁盘缓存记录还原 ``ChatResponse``（标记 ``cached=True``，费用归零）。"""
    return ChatResponse(
        content=str(data.get("content", "")),
        model=str(data.get("model", "")),
        latency_ms=round(latency_ms, 2),
        reasoning_content=data.get("reasoning_content"),
        prompt_tokens=int(data.get("prompt_tokens", 0)),
        completion_tokens=int(data.get("completion_tokens", 0)),
        total_tokens=int(data.get("total_tokens", 0)),
        cache_hit_tokens=int(data.get("cache_hit_tokens", 0)),
        cache_miss_tokens=int(data.get("cache_miss_tokens", 0)),
        cost_usd=0.0,
        finish_reason=data.get("finish_reason"),
        request_id=data.get("request_id"),
        cached=True,
        raw=None,
    )


class OmniModelClient:
    """OmniLoom 生产级同步大模型统一客户端（严格实现 ``ModelClientProtocol``）。"""

    def __init__(
        self,
        config: OmniLoomConfig | None = None,
        *,
        env_file: str | Path | None = None,
        clock: Clock | None = None,
        transport: SyncHTTPTransport | None = None,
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

        # 脱敏日志器：第一时间注册所有已知 SecretStr，确保后续日志零明文泄露
        self.logger = logger or RedactingLogger("omniloom.models")
        for secret in (
            self.config.llm_api_key,
            self.config.vlm_api_key,
            self.config.siliconflow_api_key,
            self.config.paddle_ocr_token,
            *(ep.api_key for ep in self.config.llm_fallbacks),
        ):
            self.logger.register_secret(secret)

        # 连接池所有权标记：仅当 transport 由本客户端自行创建时，close() 才关闭它（防共享复用被误关）
        self._owns_transport = transport is None
        self._transport = transport or SyncHTTPTransport(
            connect_timeout=self.config.connect_timeout,
            read_timeout=self.config.timeout,
            clock=self._clock,
        )
        self._closed = False

        # 装配生产级高可用组件（均可由外部显式注入以支持测试或跨客户端共享配额）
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
            name="llm-primary",
        )

        # 多端点故障转移池（主端点 + 可选备用端点列表）
        primary_ep = EndpointConfig(
            name="primary",
            base_url=self.config.llm_base_url,
            api_key=self.config.llm_api_key,
            model=self.config.llm_model,
        )
        all_eps = [primary_ep, *self.config.llm_fallbacks]
        self._endpoint_strategy = endpoint_strategy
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

        # 平台专属适配器
        self.siliconflow = SiliconFlowAdapter(
            self.config,
            sync_transport=self._transport,
            retry_policy=self.retry_policy,
            circuit_breaker=CircuitBreaker(
                failure_threshold=self.config.circuit_failure_threshold,
                recovery_timeout=self.config.circuit_recovery_timeout,
                clock=self._clock,
                name="siliconflow",
            ),
            budget_guard=self.budget_guard,
            ledger=self.ledger,
            pricing=self._pricing,
            clock=self._clock,
        )
        self.paddle_ocr = PaddleOCRAdapter(
            self.config,
            transport=self._transport,
            ledger=self.ledger,
            clock=self._clock,
        )
        self.batch_executor = BatchExecutor(clock=self._clock)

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

    def _execute_chat_request(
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
        # 每次调用新建独立 RequestContext，杜绝跨请求状态串扰
        ctx = RequestContext(
            operation=call_type,
            model=target_model,
            estimated_tokens=estimate_tokens_approx(messages) + max(int(max_tokens), 0),
        )

        # 1. 磁盘响应缓存查询（仅在显式开启缓存且 temperature == 0 时命中，保证随机采样不被误缓存）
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

        # 2. 成本预算保险丝前置校验
        if self.budget_guard is not None:
            self.budget_guard.check_budget()

        # 3. 双令牌桶预扣（异常退出 with 块时自动全额退回 TPM 配额，绝不泄漏）
        t0 = self._clock.monotonic()
        with self.rate_limiter.reserve(ctx.estimated_tokens) as reservation:

            def _send_to_endpoint(ep: EndpointConfig) -> tuple[dict[str, Any], dict[str, str], str]:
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
                body, resp_headers = self._transport.request_json(
                    "POST",
                    url,
                    headers=headers,
                    json_body=payload,
                    timeout=self.config.timeout,
                    provider=ep.name,
                )
                return body, resp_headers, ep_model

            if not use_vlm_credentials and self.endpoint_pool is not None:
                # 多端点故障转移路径：每个端点受其独立熔断器 + 外层重试保护
                def _call_with_retry(ep: EndpointConfig) -> tuple[dict[str, Any], dict[str, str], str]:
                    return self.retry_policy.execute(
                        lambda: _send_to_endpoint(ep),
                        on_retry=lambda att, err, wait: self.logger.warning(
                            "LLM 端点 [%s] 第 %d 次重试（等待 %.2fs）：%s",
                            ep.name,
                            att,
                            wait,
                            err,
                        ),
                    )

                (body, resp_headers, used_model), hit_ep = self.endpoint_pool.execute(
                    _call_with_retry,
                    on_failover=lambda ep, err: self.logger.warning(
                        "LLM 端点 [%s] 故障，自动切换下一备用节点：%s",
                        ep.name,
                        err,
                    ),
                )
                ctx.endpoint_name = hit_ep.name
            else:
                single_ep = EndpointConfig(
                    name="vlm" if use_vlm_credentials else "primary",
                    base_url=self.config.vlm_base_url if use_vlm_credentials else self.config.llm_base_url,
                    api_key=self.config.vlm_api_key if use_vlm_credentials else self.config.llm_api_key,
                    model=target_model,
                )
                body, resp_headers, used_model = self.retry_policy.execute(
                    lambda: self.circuit_breaker.call(lambda: _send_to_endpoint(single_ep)),
                    on_retry=lambda att, err, wait: self.logger.warning(
                        "%s 第 %d 次重试（等待 %.2fs）：%s",
                        call_type,
                        att,
                        wait,
                        err,
                    ),
                )

            latency_ms = (self._clock.monotonic() - t0) * 1000.0
            resp = parse_chat_completion_response(
                body,
                fallback_model=used_model,
                latency_ms=latency_ms,
                pricing=self._pricing,
                headers=resp_headers,
            )
            # 成功后按真实 Token 消耗校正 TPM 令牌桶（多退少补，绝不钳零）
            actual_tokens = resp.total_tokens or (resp.prompt_tokens + resp.completion_tokens)
            reservation.reconcile(actual_tokens)

        # 4. 记入账本、预算与原子磁盘缓存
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

    # ==================== 1. 核心 LLM / VLM 同步接口 ====================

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
        use_cache: bool = True,
    ) -> ChatResponse:
        """发起一次 OpenAI 兼容大语言模型同步对话请求。"""
        return self._execute_chat_request(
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

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        tools: list[dict[str, Any]] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> StreamHandle:
        """发起 OpenAI 兼容两阶段高可用流式对话请求，返回支持 ``with`` 自动结账的 ``StreamHandle``。

        两阶段设计：
        - 阶段一（建连与状态码校验）：受 ``BudgetGuard`` / ``DualTokenBucketRateLimiter`` /
          ``RetryPolicy`` / ``CircuitBreaker`` / ``EndpointPool`` 完整保护，建连遇 429/5xx 透明重试；
        - 阶段二（SSE 字节增量消费）：采用 ``IncrementalSSEParser`` 安全解码 UTF-8，
          无论正常读完还是提前 ``break``，均自动结账并校正 TPM 预扣配额。
        """
        self.config.require_llm()
        target_model = model or self.config.llm_model
        est_prompt_tokens = estimate_tokens_approx(messages)
        est_total_tokens = est_prompt_tokens + max(int(max_tokens), 0)

        if self.budget_guard is not None:
            self.budget_guard.check_budget()

        t0 = self._clock.monotonic()
        reservation = self.rate_limiter.reserve(est_total_tokens)

        def _open_stream_on_endpoint(
            ep: EndpointConfig,
        ) -> tuple[Any, Any, dict[str, str], str]:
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
            byte_iter, close_fn, resp_headers = self._transport.stream_bytes(
                "POST",
                url,
                headers=headers,
                json_body=payload,
                timeout=self.config.timeout,
                provider=ep.name,
            )
            return byte_iter, close_fn, resp_headers, ep_model

        try:
            if self.endpoint_pool is not None:
                (byte_iter, close_fn, resp_headers, used_model), _ = self.endpoint_pool.execute(
                    lambda ep: self.retry_policy.execute(lambda: _open_stream_on_endpoint(ep))
                )
            else:
                primary_ep = EndpointConfig(
                    name="primary",
                    base_url=self.config.llm_base_url,
                    api_key=self.config.llm_api_key,
                    model=target_model,
                )
                byte_iter, close_fn, resp_headers, used_model = self.retry_policy.execute(
                    lambda: self.circuit_breaker.call(lambda: _open_stream_on_endpoint(primary_ep))
                )
        except BaseException:
            # 阶段一建连失败：立刻全额退回预扣的 TPM 配额
            reservation.refund(refund_rpm=False)
            raise

        # 捕获发起流请求时所在上下文的 scoped ledger，确保即使在下游消费时也能归集到正确账本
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

        return StreamHandle(
            iter_sse_events(byte_iter),
            model=used_model,
            start_monotonic=t0,
            estimated_prompt_tokens=est_prompt_tokens,
            request_id=extract_request_id(resp_headers),
            clock=self._clock,
            pricing=self._pricing,
            on_close=close_fn,
            on_finalize=_on_finalize,
        )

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
    ) -> ChatResponse:
        """调用 OpenAI 兼容多模态视觉模型对单张图像执行理解与问答。"""
        return self.chat_with_images(
            prompt=prompt,
            images=[image],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
        )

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
        max_side: int | None = None,
    ) -> ChatResponse:
        """调用 OpenAI 兼容多模态视觉模型对单张或多张图像执行跨页联合理解。"""
        messages = build_vlm_messages(prompt, images, system_prompt=system_prompt, max_side=max_side)
        return self._execute_chat_request(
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

    def llm_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 768,
        model: str | None = None,
    ) -> str:
        """快捷单轮问答：传入系统与用户提示词，直接返回模型纯文本回复。"""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self.chat(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        ).content

    def llm_cached_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        model: str | None = None,
    ) -> dict[str, Any]:
        """面向 Prefix Caching（上下文前缀缓存）评测的便捷问答接口，返回含缓存命中率的结构化字典。"""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        resp = self.chat(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            use_cache=False,  # 绕过本地磁盘缓存，真实观测服务端 Prompt Prefix Caching 命中率
        )
        hit_rate = round(resp.cache_hit_tokens / resp.prompt_tokens * 100.0, 2) if resp.prompt_tokens > 0 else 0.0
        return {
            "content": resp.content,
            "model": resp.model,
            "latency_ms": resp.latency_ms,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
            "cache_hit_tokens": resp.cache_hit_tokens,
            "cache_miss_tokens": resp.cache_miss_tokens,
            "cache_hit_rate_pct": hit_rate,
            "cost_usd": resp.cost_usd,
            "request_id": resp.request_id,
        }

    # ==================== 2. 硅基流动 Embedding / Rerank / VL 多模态接口 ====================

    def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        dimensions: int | None = None,
        normalize: bool = True,
        model: str | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """批量调用硅基流动文本向量化，返回 ``float32`` 矩阵（支持 MRL、指令前缀与 float64 L2 归一化）。"""
        return self.siliconflow.embed_texts(
            texts,
            batch_size=batch_size,
            dimensions=dimensions,
            normalize=normalize,
            model=model,
            instruction=instruction,
        )

    def embed_vl_texts(
        self,
        texts: Sequence[str],
        *,
        model: str = DEFAULT_VL_EMBEDDING_MODEL,
        dimensions: int | None = 512,
        normalize: bool = True,
        instruction: str | None = None,
        max_workers: int = 4,
    ) -> np.ndarray:
        """调用硅基流动多模态 VL 模型（如 ``Qwen/Qwen3-VL-Embedding-8B``）编码文本至图文共享空间。"""
        return self.siliconflow.embed_vl_texts(
            texts,
            model=model,
            dimensions=dimensions,
            normalize=normalize,
            instruction=instruction,
            max_workers=max_workers,
        )

    def embed_images(
        self,
        images: Sequence[Any],
        *,
        model: str = DEFAULT_VL_EMBEDDING_MODEL,
        dimensions: int | None = None,
        normalize: bool = True,
        batch_size: int = 1,
        max_side: int | None = 1280,
        verify_image_tokens: bool = True,
    ) -> tuple[np.ndarray, list[int]]:
        """调用硅基流动原生多模态 VL 图像嵌入（内置 ``image_tokens > 0`` 熔断校验，支持路径/bytes/PIL Image）。"""
        return self.siliconflow.embed_images(
            images,
            model=model,
            dimensions=dimensions,
            normalize=normalize,
            batch_size=batch_size,
            max_side=max_side,
            verify_image_tokens=verify_image_tokens,
        )

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        model: str | None = None,
        return_documents: bool = True,
        instruction: str | None = None,
    ) -> list[RerankItem]:
        """调用硅基流动 ``/v1/rerank`` 对候选文档列表执行交叉编码精排（支持原生业务规则 ``instruction``）。"""
        return self.siliconflow.rerank(
            query,
            documents,
            top_n=top_n,
            model=model,
            return_documents=return_documents,
            instruction=instruction,
        )

    def rerank_images(
        self,
        query: str,
        images: Sequence[Any],
        *,
        model: str = DEFAULT_VL_RERANKER_MODEL,
        top_n: int | None = None,
        max_side: int | None = 1280,
        verify_image_tokens: bool = True,
        instruction: str | None = None,
    ) -> list[RerankItem]:
        """调用硅基流动原生多模态 VL 视觉精排（内置 ``image_tokens > 0`` 熔断校验，支持 ``instruction``）。"""
        return self.siliconflow.rerank_images(
            query,
            images,
            model=model,
            top_n=top_n,
            max_side=max_side,
            verify_image_tokens=verify_image_tokens,
            instruction=instruction,
        )

    # ==================== 3. 百度 PaddleOCR 官方异步解析接口 ====================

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
    ) -> OCRResult:
        """调用百度 PaddleOCR 官方异步解析接口（支持队列满/长排队自动平滑降级）。"""
        return self.paddle_ocr.parse(
            file_path_or_url,
            model=model,
            fallback_model=fallback_model,
            output_dir=output_dir,
            poll_interval_s=poll_interval_s,
            pending_fallback_s=pending_fallback_s,
            max_wait_s=max_wait_s,
        )

    # ==================== 4. 并发批量、多轮对话与生命周期管理 ====================

    def batch_chat(
        self,
        message_batches: Sequence[list[dict[str, Any]]],
        *,
        max_workers: int = 4,
        raise_on_error: bool = False,
        **chat_kwargs: Any,
    ) -> list[BatchItemResult[ChatResponse]]:
        """基于 ``BatchExecutor`` 并发执行多组对话请求（传播 ``contextvars`` 账本、保序且绝不吞异常）。"""
        return self.batch_executor.map(
            lambda msgs: self.chat(msgs, **chat_kwargs),
            message_batches,
            max_workers=max_workers,
            raise_on_error=raise_on_error,
        )

    def conversation(
        self,
        system_prompt: str | None = None,
        *,
        max_turns: int | None = None,
        max_tokens_budget: int | None = None,
        model: str | None = None,
        strict_empty_reply: bool = False,
    ) -> Conversation:
        """创建一个绑定当前客户端的多轮对话管理器实例。"""
        return Conversation(
            client=self,
            system_prompt=system_prompt,
            max_turns=max_turns,
            max_tokens_budget=max_tokens_budget,
            model=model,
            strict_empty_reply=strict_empty_reply,
        )

    def ledger_summary(self) -> dict[str, Any]:
        """返回当前客户端累计用量、缓存命中率、视觉 Token 与 USD 成本汇总。"""
        return self.ledger.summary()

    def close(self) -> None:
        """安全释放客户端自身持有的 HTTP 连接池（绝不误关外部注入的共享传输层）。"""
        if not self._closed:
            self._closed = True
            if self._owns_transport:
                self._transport.close()

    def __enter__(self) -> OmniModelClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
