"""生产级高可用中间件六件套（重试预算、双令牌桶预扣退回、计费与预算保险丝、原子磁盘缓存、脱敏日志、洋葱管线）。

设计亮点与防坑要点：
1. ``RetryPolicy`` + ``RetryBudget``：只重试 ``retryable=True`` 异常，401/400 等立刻失败；
   遇到 HTTP 429 携带 ``Retry-After`` 时严格尊重服务端冷却秒数；滑动窗口重试预算防止故障期重试风暴。
2. ``DualTokenBucketRateLimiter``：RPM/TPM 双令牌桶，**TPM 余额允许透支为负（绝不钳到 0）**，
   并实现完整的「预扣（reserve） -> 成功校正（reconcile） / 失败全额退回（refund）」闭环，杜绝配额泄露。
3. ``UsageLedger`` + ``BudgetGuard`` + ``contextvars`` 作用域账本：多线程安全累计 Token、缓存命中率与 USD 成本，
   超预算立即抛出 ``BudgetExceededError``。
4. ``DiskResponseCache``：基于规范化请求 SHA-256 哈希，采用同目录临时文件 + ``os.replace`` 原子落盘，
   杜绝并发撕裂写或半截损坏 JSON。
5. ``RedactingLogger``：自动注册所有 ``SecretStr`` 并配合正则拦截 ``sk-``、``Bearer`` 等敏感凭据，确保 0 明文泄露。
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import random
import re
import threading
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, TypeVar

from omniloom.config import SecretStr
from omniloom.errors import BudgetExceededError, OmniLoomError, RateLimitError
from omniloom.models.clock import DEFAULT_CLOCK, Clock

T = TypeVar("T")

# ==============================================================================
# 1. 密钥脱敏日志器（RedactingLogger）
# ==============================================================================

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Authorization 头中的 Bearer / bearer 令牌
    (re.compile(r"(?i)(bearer\s+)([A-Za-z0-9._\-/+=]{6,})"), r"\1****"),
    # 常见 sk- / sess- / key- 等 API 密钥形态
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{6,})\b"), "sk-****"),
    # 常见 JSON/Query 键值对中的敏感字段
    (re.compile(r'(?i)(["\']?(?:api_key|token|authorization|secret|password)["\']?\s*[:=]\s*["\']?)([^"\'\s,&}]+)'), r"\1****"),
)


def redact_secrets(text: str, extra_secrets: tuple[str, ...] | list[str] | set[str] = ()) -> str:
    """对任意文本执行密钥脱敏替换，保证日志与异常字符串中不出现明文凭据。"""
    if not text:
        return text
    masked = text
    # 优先替换显式注册的真实 SecretStr 明文（按长度降序避免子串干扰）
    for raw in sorted((s for s in extra_secrets if s and len(s) >= 4), key=len, reverse=True):
        if raw in masked:
            masked = masked.replace(raw, SecretStr(raw).masked())
    for pattern, repl in _SECRET_PATTERNS:
        masked = pattern.sub(repl, masked)
    return masked


class RedactingFilter(logging.Filter):
    """标准库 ``logging.Filter`` 脱敏过滤器，自动清洗日志消息与格式化参数。"""

    def __init__(self, secrets: set[str] | None = None) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._secrets: set[str] = set(secrets or ())

    def register_secret(self, secret: SecretStr | str | None) -> None:
        """动态注册需要拦截脱敏的密钥值。"""
        if secret is None:
            return
        raw = secret.get_secret_value() if isinstance(secret, SecretStr) else str(secret).strip()
        if raw:
            with self._lock:
                self._secrets.add(raw)

    def _snapshot_secrets(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = self._snapshot_secrets()
        if isinstance(record.msg, str):
            # 若存在 % 格式化参数，先完成格式化再整体脱敏，防止密钥藏在 args 里绕过
            if record.args:
                try:
                    rendered = record.msg % record.args
                except Exception:
                    rendered = f"{record.msg} {record.args}"
                record.msg = redact_secrets(rendered, secrets)
                record.args = None
            else:
                record.msg = redact_secrets(record.msg, secrets)
        elif record.msg is not None:
            record.msg = redact_secrets(str(record.msg), secrets)
            record.args = None
        return True


class RedactingLogger:
    """面向 OmniLoom 的安全脱敏日志包装器（内置密钥注册表，杜绝明文 Key 落盘）。"""

    def __init__(
        self,
        name: str = "omniloom.models",
        *,
        logger: logging.Logger | None = None,
        secrets: list[SecretStr | str] | None = None,
    ) -> None:
        self._logger = logger or logging.getLogger(name)
        self._filter = RedactingFilter()
        if secrets:
            for s in secrets:
                self._filter.register_secret(s)
        # 避免重复挂载多个同名过滤器
        if not any(isinstance(f, RedactingFilter) for f in self._logger.filters):
            self._logger.addFilter(self._filter)
        else:
            # 若外部 logger 已挂载，直接复用同一过滤器的注册表引用
            for f in self._logger.filters:
                if isinstance(f, RedactingFilter):
                    self._filter = f
                    if secrets:
                        for s in secrets:
                            self._filter.register_secret(s)
                    break

    @property
    def raw_logger(self) -> logging.Logger:
        return self._logger

    def register_secret(self, secret: SecretStr | str | None) -> None:
        """注册新的敏感密钥，后续所有日志自动脱敏。"""
        self._filter.register_secret(secret)

    def sanitize(self, text: str) -> str:
        """对任意字符串应用当前日志器的脱敏规则。"""
        return redact_secrets(text, self._filter._snapshot_secrets())

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.debug(self._format_safe(msg, args), **kwargs)

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.info(self._format_safe(msg, args), **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.warning(self._format_safe(msg, args), **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.error(self._format_safe(msg, args), **kwargs)

    def _format_safe(self, msg: str, args: tuple[Any, ...]) -> str:
        text = msg % args if args else msg
        return self.sanitize(text)


# ==============================================================================
# 2. 重试策略与重试预算（RetryPolicy & RetryBudget）
# ==============================================================================


class RetryBudget:
    """滑动窗口重试预算熔断器：防止上游抖动时重试流量放大引发雪崩。

    规则：维护最近 ``window_size`` 次事件（首发请求标记为 False，重试请求标记为 True）；
    当样本数达到 ``min_requests`` 且 ``retries / total > max_retry_ratio`` 时拒绝继续重试。
    """

    def __init__(
        self,
        *,
        max_retry_ratio: float = 0.35,
        min_requests: int = 10,
        window_size: int = 100,
    ) -> None:
        if not (0.0 <= max_retry_ratio <= 1.0):
            raise ValueError("max_retry_ratio 必须在 [0.0, 1.0] 之间")
        self.max_retry_ratio = float(max_retry_ratio)
        self.min_requests = max(int(min_requests), 1)
        self.window_size = max(int(window_size), self.min_requests)
        self._lock = threading.Lock()
        self._events: deque[bool] = deque(maxlen=self.window_size)
        self._total_denied: int = 0

    def record_request(self) -> None:
        """记录一次首发请求进入窗口。"""
        with self._lock:
            self._events.append(False)

    def try_acquire_retry(self) -> bool:
        """尝试扣减一次重试预算；允许则返回 True 并记入窗口，超限返回 False。"""
        with self._lock:
            total = len(self._events)
            retries = sum(1 for is_retry in self._events if is_retry)
            # 当样本达到最低基线后，严格校验本次重试是否超出比例红线
            if total >= self.min_requests and ((retries + 1) / (total + 1)) > self.max_retry_ratio:
                self._total_denied += 1
                return False
            self._events.append(True)
            return True

    def current_ratio(self) -> float:
        """返回当前窗口内的重试占比。"""
        with self._lock:
            if not self._events:
                return 0.0
            return sum(1 for is_retry in self._events if is_retry) / len(self._events)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = len(self._events)
            retries = sum(1 for is_retry in self._events if is_retry)
            return {
                "window_total": total,
                "window_retries": retries,
                "retry_ratio": round(retries / total, 4) if total else 0.0,
                "max_retry_ratio": self.max_retry_ratio,
                "total_denied": self._total_denied,
            }


class RetryPolicy:
    """智能指数退避重试策略（Full Jitter + 尊重 Retry-After + 重试预算保护）。"""

    def __init__(
        self,
        *,
        max_retries: int = 3,
        base_delay: float = 0.8,
        max_delay: float = 16.0,
        max_retry_after: float = 60.0,
        jitter: bool = True,
        budget: RetryBudget | None = None,
        clock: Clock | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.max_retries = max(int(max_retries), 0)
        self.base_delay = max(float(base_delay), 0.0)
        self.max_delay = max(float(max_delay), 0.0)
        self.max_retry_after = max(float(max_retry_after), 0.0)
        self.jitter = bool(jitter)
        self.budget = budget
        self._clock = clock or DEFAULT_CLOCK
        self._rng = rng or random.Random()

    def is_retryable(self, exc: Exception) -> bool:
        """仅对显式标记 ``retryable=True`` 的 ``OmniLoomError`` 执行重试。"""
        return isinstance(exc, OmniLoomError) and bool(exc.retryable)

    def compute_delay(self, attempt: int, exc: Exception) -> float:
        """计算第 ``attempt`` 次重试前应等待的秒数（attempt 从 1 开始）。"""
        # 优先严格尊重上游 HTTP 429 响应头透传的 Retry-After 秒数
        if isinstance(exc, RateLimitError) and exc.retry_after is not None:
            return min(max(float(exc.retry_after), 0.0), self.max_retry_after)

        exp_delay = min(self.max_delay, self.base_delay * (2 ** max(attempt - 1, 0)))
        if not self.jitter:
            return exp_delay
        # Full Jitter：在 [0, exp_delay] 均匀采样，最大化打散并发重试波峰
        return self._rng.uniform(0.0, exp_delay)

    def execute(
        self,
        fn: Callable[[], T],
        *,
        on_retry: Callable[[int, Exception, float], None] | None = None,
    ) -> T:
        """同步执行目标函数，遇到可重试异常按策略退避重试。"""
        if self.budget is not None:
            self.budget.record_request()

        attempt = 0
        while True:
            try:
                return fn()
            except Exception as exc:
                if not self.is_retryable(exc) or attempt >= self.max_retries:
                    raise
                if self.budget is not None and not self.budget.try_acquire_retry():
                    # 重试预算已耗尽，主动熔断重试，直接上抛原始异常
                    raise
                attempt += 1
                delay = self.compute_delay(attempt, exc)
                if on_retry is not None:
                    on_retry(attempt, exc, delay)
                self._clock.sleep(delay)

    async def aexecute(
        self,
        afn: Callable[[], Awaitable[T]],
        *,
        on_retry: Callable[[int, Exception, float], None] | None = None,
    ) -> T:
        """异步执行目标协程函数，遇到可重试异常按策略异步退避重试。"""
        if self.budget is not None:
            self.budget.record_request()

        attempt = 0
        while True:
            try:
                return await afn()
            except Exception as exc:
                if not self.is_retryable(exc) or attempt >= self.max_retries:
                    raise
                if self.budget is not None and not self.budget.try_acquire_retry():
                    raise
                attempt += 1
                delay = self.compute_delay(attempt, exc)
                if on_retry is not None:
                    on_retry(attempt, exc, delay)
                await self._clock.asleep(delay)


# ==============================================================================
# 3. RPM / TPM 双令牌桶限流器（预扣 - 校正 - 退回，TPM 余额绝不钳零）
# ==============================================================================


class _TokenBucket:
    """内部可透支令牌桶（allow_negative=True 时允许负债，绝不把负数钳回 0）。"""

    def __init__(self, capacity: float, refill_per_sec: float, *, allow_negative: bool, clock: Clock) -> None:
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.allow_negative = allow_negative
        self._clock = clock
        self._tokens = float(capacity)
        self._last_refill = clock.monotonic()

    def _refill(self, now: float) -> None:
        elapsed = max(now - self._last_refill, 0.0)
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_per_sec)
            self._last_refill = now

    @property
    def available(self) -> float:
        self._refill(self._clock.monotonic())
        return self._tokens

    def wait_time_for(self, amount: float, now: float) -> float:
        """计算获取 ``amount`` 个令牌所需等待秒数（不修改余额）。"""
        self._refill(now)
        # 若单次请求额大于整桶容量，只要当前余额 >= 0 即可放行（靠后续负数负债平滑节流）
        effective_need = amount if amount <= self.capacity else 0.0
        if self._tokens >= effective_need:
            return 0.0
        deficit = effective_need - self._tokens
        if self.refill_per_sec <= 0:
            return 0.0
        return deficit / self.refill_per_sec

    def consume(self, amount: float, now: float) -> None:
        """扣减令牌；allow_negative=True 时严格保留负余额，绝不钳到 0。"""
        self._refill(now)
        self._tokens -= amount
        if not self.allow_negative and self._tokens < 0.0:
            self._tokens = 0.0

    def adjust(self, delta: float, now: float) -> None:
        """按差额校正或退回令牌（delta > 0 为退回，delta < 0 为补扣，仅限上界不超过容量）。"""
        self._refill(now)
        self._tokens = min(self.capacity, self._tokens + delta)
        if not self.allow_negative and self._tokens < 0.0:
            self._tokens = 0.0


class RateLimitReservation:
    """单次请求的限流预扣凭证：支持成功校正 ``reconcile`` 与失败退回 ``refund``。

    支持作为上下文管理器使用：如果离开 ``with`` 块时既未调用 ``reconcile`` 也未手动 ``refund``
    （典型场景：请求尚未完成即发生异常），则自动全额退回预扣的 TPM 配额，杜绝配额慢性泄漏！
    """

    def __init__(
        self,
        limiter: DualTokenBucketRateLimiter,
        estimated_tokens: int,
        *,
        rpm_consumed: bool,
    ) -> None:
        self._limiter = limiter
        self.estimated_tokens = max(int(estimated_tokens), 0)
        self._rpm_consumed = rpm_consumed
        self._settled = False
        self._lock = threading.Lock()

    @property
    def is_settled(self) -> bool:
        return self._settled

    def reconcile(self, actual_tokens: int) -> None:
        """请求成功后按真实消耗 Token 校正 TPM 桶（多退少补，允许扣至负余额）。"""
        with self._lock:
            if self._settled:
                return
            self._settled = True
        diff = self.estimated_tokens - max(int(actual_tokens), 0)
        if diff != 0:
            self._limiter._adjust_tpm(float(diff))

    def refund(self, *, refund_rpm: bool = False) -> None:
        """请求失败/取消未产生真实消耗时全额退回预扣的 TPM 配额（可选退回 RPM）。"""
        with self._lock:
            if self._settled:
                return
            self._settled = True
        if self.estimated_tokens > 0:
            self._limiter._adjust_tpm(float(self.estimated_tokens))
        if refund_rpm and self._rpm_consumed:
            self._limiter._adjust_rpm(1.0)

    def __enter__(self) -> RateLimitReservation:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._settled:
            # 异常退出或未结算退出：自动全额退回 TPM，杜绝漏配额
            self.refund(refund_rpm=False)


class DualTokenBucketRateLimiter:
    """线程安全 RPM / TPM 双令牌桶限流器（预扣 -> 校正 / 退回闭环）。"""

    def __init__(
        self,
        *,
        rpm_limit: int = 0,
        tpm_limit: int = 0,
        clock: Clock | None = None,
    ) -> None:
        self.rpm_limit = max(int(rpm_limit), 0)
        self.tpm_limit = max(int(tpm_limit), 0)
        self._clock = clock or DEFAULT_CLOCK
        self._lock = threading.Lock()
        self._rpm_bucket = (
            _TokenBucket(self.rpm_limit, self.rpm_limit / 60.0, allow_negative=False, clock=self._clock)
            if self.rpm_limit > 0
            else None
        )
        # 关键防坑：TPM 桶 allow_negative=True，绝不把超额负债钳回 0！
        self._tpm_bucket = (
            _TokenBucket(self.tpm_limit, self.tpm_limit / 60.0, allow_negative=True, clock=self._clock)
            if self.tpm_limit > 0
            else None
        )

    @property
    def enabled(self) -> bool:
        return self._rpm_bucket is not None or self._tpm_bucket is not None

    @property
    def rpm_available(self) -> float | None:
        with self._lock:
            return self._rpm_bucket.available if self._rpm_bucket is not None else None

    @property
    def tpm_available(self) -> float | None:
        with self._lock:
            return self._tpm_bucket.available if self._tpm_bucket is not None else None

    def _try_acquire_locked(self, est_tokens: int) -> float:
        """在持锁状态下尝试预扣；成功返回 0.0，否则返回需要等待的秒数。"""
        now = self._clock.monotonic()
        wait_rpm = self._rpm_bucket.wait_time_for(1.0, now) if self._rpm_bucket is not None else 0.0
        wait_tpm = self._tpm_bucket.wait_time_for(float(est_tokens), now) if self._tpm_bucket is not None else 0.0
        wait_s = max(wait_rpm, wait_tpm)
        if wait_s > 0.0:
            return wait_s
        if self._rpm_bucket is not None:
            self._rpm_bucket.consume(1.0, now)
        if self._tpm_bucket is not None and est_tokens > 0:
            self._tpm_bucket.consume(float(est_tokens), now)
        return 0.0

    def reserve(self, estimated_tokens: int = 0) -> RateLimitReservation:
        """同步等待并预扣 1 个 RPM 与 ``estimated_tokens`` 个 TPM，返回结账凭证。"""
        est = max(int(estimated_tokens), 0)
        if not self.enabled:
            return RateLimitReservation(self, est, rpm_consumed=False)

        while True:
            with self._lock:
                wait_s = self._try_acquire_locked(est)
                if wait_s <= 0.0:
                    return RateLimitReservation(self, est, rpm_consumed=self._rpm_bucket is not None)
            self._clock.sleep(wait_s)

    async def areserve(self, estimated_tokens: int = 0) -> RateLimitReservation:
        """异步等待并预扣 1 个 RPM 与 ``estimated_tokens`` 个 TPM，返回结账凭证。"""
        est = max(int(estimated_tokens), 0)
        if not self.enabled:
            return RateLimitReservation(self, est, rpm_consumed=False)

        while True:
            with self._lock:
                wait_s = self._try_acquire_locked(est)
                if wait_s <= 0.0:
                    return RateLimitReservation(self, est, rpm_consumed=self._rpm_bucket is not None)
            await self._clock.asleep(wait_s)

    def _adjust_tpm(self, delta: float) -> None:
        if self._tpm_bucket is None:
            return
        with self._lock:
            self._tpm_bucket.adjust(delta, self._clock.monotonic())

    def _adjust_rpm(self, delta: float) -> None:
        if self._rpm_bucket is None:
            return
        with self._lock:
            self._rpm_bucket.adjust(delta, self._clock.monotonic())


# ==============================================================================
# 4. 计量账本、contextvars 作用域账本与预算保险丝（UsageLedger & BudgetGuard）
# ==============================================================================


@dataclass(slots=True)
class UsageRecord:
    """单次模型调用的结构化计量明细。"""

    call_type: str  # chat / vlm / stream / embedding / vl_embedding / rerank / vl_rerank / ocr
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    embedding_tokens: int = 0
    image_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    request_id: str | None = None
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.call_type,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "embedding_tokens": self.embedding_tokens,
            "image_tokens": self.image_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "latency_ms": round(self.latency_ms, 1),
            "cached": self.cached,
            "request_id": self.request_id,
        }


class UsageLedger:
    """线程安全多模态 API 计量与成本账本。"""

    def __init__(self, *, clock: Clock | None = None) -> None:
        self._lock = threading.Lock()
        self._clock = clock or DEFAULT_CLOCK
        self.chat_calls: int = 0
        self.vlm_calls: int = 0
        self.stream_calls: int = 0
        self.embedding_calls: int = 0
        self.rerank_calls: int = 0
        self.ocr_jobs: int = 0
        self.cache_hits: int = 0

        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.cache_hit_tokens: int = 0
        self.embedding_tokens: int = 0
        self.image_tokens: int = 0
        self.total_latency_ms: float = 0.0
        self._total_cost: Decimal = Decimal("0")
        self._records: list[UsageRecord] = []

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return float(self._total_cost)

    @property
    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [r.to_dict() for r in self._records]

    def record(
        self,
        *,
        call_type: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cache_hit_tokens: int = 0,
        embedding_tokens: int = 0,
        image_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
        cached: bool = False,
        request_id: str | None = None,
    ) -> UsageRecord:
        """线程安全地记入一条模型调用明细。"""
        rec = UsageRecord(
            call_type=call_type,
            model=model,
            prompt_tokens=max(int(prompt_tokens), 0),
            completion_tokens=max(int(completion_tokens), 0),
            cache_hit_tokens=max(int(cache_hit_tokens), 0),
            embedding_tokens=max(int(embedding_tokens), 0),
            image_tokens=max(int(image_tokens), 0),
            cost_usd=max(float(cost_usd), 0.0),
            latency_ms=max(float(latency_ms), 0.0),
            cached=bool(cached),
            request_id=request_id,
            timestamp=self._clock.wall_time(),
        )
        with self._lock:
            if rec.cached:
                self.cache_hits += 1
            if call_type == "chat":
                self.chat_calls += 1
            elif call_type == "vlm":
                self.vlm_calls += 1
            elif call_type == "stream":
                self.stream_calls += 1
            elif call_type in {"embedding", "vl_embedding"}:
                self.embedding_calls += 1
            elif call_type in {"rerank", "vl_rerank"}:
                self.rerank_calls += 1
            elif call_type == "ocr":
                self.ocr_jobs += 1

            self.prompt_tokens += rec.prompt_tokens
            self.completion_tokens += rec.completion_tokens
            self.cache_hit_tokens += rec.cache_hit_tokens
            self.embedding_tokens += rec.embedding_tokens
            self.image_tokens += rec.image_tokens
            self.total_latency_ms += rec.latency_ms
            if not rec.cached:
                self._total_cost += Decimal(str(rec.cost_usd))
            self._records.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        """汇总当前账本的全部调用次数、缓存命中率、视觉 Token 与美元总成本。"""
        with self._lock:
            hit_rate = (
                round(self.cache_hit_tokens / self.prompt_tokens * 100.0, 2)
                if self.prompt_tokens > 0
                else 0.0
            )
            return {
                "chat_calls": self.chat_calls,
                "vlm_calls": self.vlm_calls,
                "stream_calls": self.stream_calls,
                "embedding_calls": self.embedding_calls,
                "rerank_calls": self.rerank_calls,
                "ocr_jobs": self.ocr_jobs,
                "cache_hits": self.cache_hits,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cache_hit_tokens": self.cache_hit_tokens,
                "cache_hit_rate_pct": hit_rate,
                "embedding_tokens": self.embedding_tokens,
                "image_tokens": self.image_tokens,
                "total_cost_usd": round(float(self._total_cost), 6),
                "total_latency_s": round(self.total_latency_ms / 1000.0, 3),
                "record_count": len(self._records),
            }

    def reset(self) -> None:
        """清空账本统计数据。"""
        with self._lock:
            self.chat_calls = 0
            self.vlm_calls = 0
            self.stream_calls = 0
            self.embedding_calls = 0
            self.rerank_calls = 0
            self.ocr_jobs = 0
            self.cache_hits = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.cache_hit_tokens = 0
            self.embedding_tokens = 0
            self.image_tokens = 0
            self.total_latency_ms = 0.0
            self._total_cost = Decimal("0")
            self._records.clear()


# 基于 contextvars 的请求级作用域账本（配合 BatchExecutor 跨线程传播）
active_ledger_var: contextvars.ContextVar[UsageLedger | None] = contextvars.ContextVar(
    "omniloom_active_ledger", default=None
)


@contextlib.contextmanager
def ledger_scope(ledger: UsageLedger | None = None) -> Iterator[UsageLedger]:
    """在当前协程/线程上下文激活一个独立作用域账本，自动收集子调用与批量线程消耗。"""
    target = ledger or UsageLedger()
    token = active_ledger_var.set(target)
    try:
        yield target
    finally:
        active_ledger_var.reset(token)


class BudgetGuard:
    """线程/协程安全的成本预算保险丝：超限时立即抛 ``BudgetExceededError`` 阻断新请求。"""

    def __init__(self, limit_usd: float) -> None:
        if limit_usd < 0:
            raise ValueError("budget limit_usd 必须 >= 0")
        self.limit_usd = Decimal(str(limit_usd))
        self._spent = Decimal("0")
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return float(self._spent)

    @property
    def remaining_usd(self) -> float:
        with self._lock:
            return max(float(self.limit_usd - self._spent), 0.0)

    def check_budget(self, estimated_cost_usd: float = 0.0) -> None:
        """请求前校验剩余预算；若已达到或将超出上限，立刻抛出 ``BudgetExceededError``。"""
        est = Decimal(str(max(float(estimated_cost_usd), 0.0)))
        with self._lock:
            if self._spent >= self.limit_usd or (est > 0 and (self._spent + est) > self.limit_usd):
                raise BudgetExceededError(
                    f"已触发 OmniLoom 成本预算保险丝：累计消费 ${float(self._spent):.6f}，"
                    f"预算上限 ${float(self.limit_usd):.6f}。",
                    spent_usd=float(self._spent),
                    limit_usd=float(self.limit_usd),
                )

    def record_spend(self, cost_usd: float) -> float:
        """请求完成后线程安全累加实际开销，并返回最新累计消费额。"""
        cost = Decimal(str(max(float(cost_usd), 0.0)))
        with self._lock:
            self._spent += cost
            return float(self._spent)

    def reset(self) -> None:
        with self._lock:
            self._spent = Decimal("0")


# ==============================================================================
# 5. 原子磁盘响应缓存（DiskResponseCache）
# ==============================================================================


class DiskResponseCache:
    """线程/进程安全的原子磁盘响应缓存（临时文件 + ``os.replace`` 落盘，支持 TTL 与自愈）。"""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        ttl_seconds: float = 3600.0,
        clock: Clock | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock or DEFAULT_CLOCK
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        """对规范化请求载荷生成确定性 SHA-256 缓存键。"""
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _entry_path(self, key: str) -> Path:
        # 两级子目录分桶，避免单目录海量缓存文件导致文件系统性能下降
        safe_key = re.sub(r"[^a-zA-Z0-9_\-]", "_", key)
        prefix = safe_key[:2] if len(safe_key) >= 2 else "00"
        return self.cache_dir / prefix / f"{safe_key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """读取缓存项；若不存在、已过期或磁盘文件损坏则自动清理并返回 None。"""
        path = self._entry_path(key)
        if not path.is_file():
            with self._lock:
                self._misses += 1
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            expires_at = float(raw.get("expires_at", 0.0))
            if self.ttl_seconds > 0 and self._clock.wall_time() > expires_at:
                path.unlink(missing_ok=True)
                with self._lock:
                    self._misses += 1
                return None
            value = raw.get("value")
            if not isinstance(value, dict):
                raise ValueError("缓存值结构损坏")
            with self._lock:
                self._hits += 1
            return value
        except Exception:
            # 损坏文件自愈删除，不阻断正常请求链路
            path.unlink(missing_ok=True)
            with self._lock:
                self._misses += 1
            return None

    def set(self, key: str, value: dict[str, Any], *, ttl_seconds: float | None = None) -> Path:
        """使用同目录唯一临时文件 + ``os.replace`` 原子写入缓存，杜绝并发写撕裂。"""
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        now = self._clock.wall_time()
        envelope = {
            "created_at": now,
            "expires_at": now + ttl if ttl > 0 else 0.0,
            "value": value,
        }
        serialized = json.dumps(envelope, ensure_ascii=False)
        tmp_name = f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_path = path.parent / tmp_name
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
            # POSIX 原子替换，读取端要么看到旧完整文件，要么看到新完整文件
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return path

    def delete(self, key: str) -> None:
        self._entry_path(key).unlink(missing_ok=True)

    def clear(self) -> int:
        """清空缓存目录下的所有缓存条目并返回删除数量。"""
        removed = 0
        for fp in self.cache_dir.rglob("*.json"):
            try:
                fp.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "cache_dir": str(self.cache_dir),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
            }


# ==============================================================================
# 6. 请求级独立上下文与洋葱中间件管线（RequestContext & MiddlewareChain）
# ==============================================================================


@dataclass
class RequestContext:
    """单次请求的独立上下文对象（每次请求新建，严禁跨请求复用以杜绝状态污染）。"""

    operation: str
    model: str
    endpoint_name: str = "primary"
    estimated_tokens: int = 0
    attempt: int = 0
    cache_key: str | None = None
    request_id: str = field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    metadata: dict[str, Any] = field(default_factory=dict)


SyncMiddleware = Callable[[RequestContext, Callable[[RequestContext], Any]], Any]
AsyncMiddleware = Callable[[RequestContext, Callable[[RequestContext], Awaitable[Any]]], Awaitable[Any]]


class MiddlewareChain:
    """洋葱模型同步/异步中间件编排器（外层先进入、后退出）。"""

    def __init__(
        self,
        sync_middlewares: list[SyncMiddleware] | None = None,
        async_middlewares: list[AsyncMiddleware] | None = None,
    ) -> None:
        self._sync_mws: list[SyncMiddleware] = list(sync_middlewares or [])
        self._async_mws: list[AsyncMiddleware] = list(async_middlewares or [])

    def execute(self, ctx: RequestContext, core_fn: Callable[[RequestContext], T]) -> T:
        """按洋葱顺序同步包裹执行核心调用函数。"""
        handler: Callable[[RequestContext], Any] = core_fn
        for mw in reversed(self._sync_mws):
            next_handler = handler

            def _wrapped(c: RequestContext, _mw: SyncMiddleware = mw, _nxt: Callable[[RequestContext], Any] = next_handler) -> Any:
                return _mw(c, _nxt)

            handler = _wrapped
        return handler(ctx)

    async def aexecute(self, ctx: RequestContext, core_afn: Callable[[RequestContext], Awaitable[T]]) -> T:
        """按洋葱顺序异步包裹执行核心协程函数。"""
        handler: Callable[[RequestContext], Awaitable[Any]] = core_afn
        for mw in reversed(self._async_mws):
            next_handler = handler

            async def _awrapped(
                c: RequestContext,
                _mw: AsyncMiddleware = mw,
                _nxt: Callable[[RequestContext], Awaitable[Any]] = next_handler,
            ) -> Any:
                return await _mw(c, _nxt)

            handler = _awrapped
        return await handler(ctx)
