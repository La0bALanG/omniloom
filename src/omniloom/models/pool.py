"""多端点故障转移池（EndpointPool）与并发批量执行器（BatchExecutor）。

核心防坑设计：
1. ``EndpointPool``：
   - 每个端点拥有独立的 ``CircuitBreaker`` 实例，避免单节点抖动误伤健康备用节点；
   - 仅在遇到节点级/网络级/限流/熔断/鉴权（可能某节点 Key 过期而备用节点 Key 有效）故障时触发故障转移；
     遇到调用方自身参数错误（400/422）或本端预算保险丝（``BudgetExceededError``）时立刻终止并上抛；
   - 若全部节点均失败，抛出 ``AllEndpointsFailedError`` 并完整保留每个端点的原始异常轨迹。
2. ``BatchExecutor``：
   - 向 ``ThreadPoolExecutor`` 提交任务时显式执行 ``contextvars.copy_context().run(...)``，
     彻底解决标准库线程池默认不继承 ``contextvars`` 导致作用域账本归零的陷阱；
   - 绝不静默吞异常：每条任务返回结构化 ``BatchItemResult(index, ok, value, error)``，严格保留输入顺序。
"""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from omniloom.config import EndpointConfig
from omniloom.errors import (
    AllEndpointsFailedError,
    BudgetExceededError,
    CircuitOpenError,
    InvalidRequestError,
    ModelAPIError,
)
from omniloom.models.breaker import CircuitBreaker, CircuitState
from omniloom.models.clock import DEFAULT_CLOCK, Clock

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class _EndpointSlot:
    """故障转移池中的单个节点槽位与独立运行指标。"""

    endpoint: EndpointConfig
    breaker: CircuitBreaker
    calls: int = 0
    successes: int = 0
    failures: int = 0


def _should_failover(exc: Exception) -> bool:
    """判断异常是否应触发向下一备用端点的故障转移。"""
    # 预算上限属于本端全局硬红线，绝不切换节点绕过
    if isinstance(exc, BudgetExceededError):
        return False
    # 调用方请求参数非法（如无效 JSON / prompt 超长），切节点通常同样失败
    if isinstance(exc, InvalidRequestError) and exc.status_code in (400, 422):
        return False
    # 其余（5xx / 429 / 超时 / 断连 / 熔断 / 401 单节点 Key 失效 / 404 模型未部署）均可尝试备用端点
    return True


class EndpointPool:
    """多端点高可用故障转移池（支持 priority 优先级故障转移与 round_robin 轮询负载均衡）。"""

    def __init__(
        self,
        endpoints: Sequence[EndpointConfig],
        *,
        strategy: str = "priority",
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        clock: Clock | None = None,
    ) -> None:
        if not endpoints:
            raise ValueError("EndpointPool 至少需要 1 个有效端点配置")
        if strategy not in ("priority", "round_robin"):
            raise ValueError(f"不支持的路由策略：{strategy!r}（可选 priority / round_robin）")

        self.strategy = strategy
        self._clock = clock or DEFAULT_CLOCK
        self._lock = threading.Lock()
        self._rr_cursor = 0
        self._slots: list[_EndpointSlot] = [
            _EndpointSlot(
                endpoint=ep,
                breaker=CircuitBreaker(
                    failure_threshold=failure_threshold,
                    recovery_timeout=recovery_timeout,
                    clock=self._clock,
                    name=ep.name,
                ),
            )
            for ep in endpoints
        ]

    @property
    def endpoints(self) -> list[EndpointConfig]:
        return [slot.endpoint for slot in self._slots]

    def _ordered_slots(self) -> list[_EndpointSlot]:
        if self.strategy == "priority" or len(self._slots) == 1:
            return list(self._slots)
        with self._lock:
            start = self._rr_cursor % len(self._slots)
            self._rr_cursor += 1
        return self._slots[start:] + self._slots[:start]

    def execute(
        self,
        fn: Callable[[EndpointConfig], R],
        *,
        on_failover: Callable[[EndpointConfig, Exception], None] | None = None,
    ) -> tuple[R, EndpointConfig]:
        """同步按策略依次尝试端点，返回 ``(成功结果, 实际命中端点)``；全部失败则抛出 ``AllEndpointsFailedError``。"""
        errors: list[Exception] = []
        slots = self._ordered_slots()

        for slot in slots:
            with self._lock:
                slot.calls += 1
            try:
                result = slot.breaker.call(lambda ep=slot.endpoint: fn(ep))
                with self._lock:
                    slot.successes += 1
                return result, slot.endpoint
            except CircuitOpenError as exc:
                errors.append(exc)
                if on_failover is not None:
                    on_failover(slot.endpoint, exc)
                continue
            except Exception as exc:
                with self._lock:
                    slot.failures += 1
                if not _should_failover(exc):
                    raise
                errors.append(exc)
                if on_failover is not None:
                    on_failover(slot.endpoint, exc)

        summary = "; ".join(f"[{type(e).__name__}] {e}" for e in errors)
        raise AllEndpointsFailedError(
            f"多端点故障转移池全部 {len(slots)} 个节点均调用失败：{summary}",
            errors=errors,
            details={"endpoint_count": len(slots), "error_count": len(errors)},
        )

    async def aexecute(
        self,
        afn: Callable[[EndpointConfig], Awaitable[R]],
        *,
        on_failover: Callable[[EndpointConfig, Exception], None] | None = None,
    ) -> tuple[R, EndpointConfig]:
        """异步按策略依次尝试端点，全部失败时抛出 ``AllEndpointsFailedError``。"""
        errors: list[Exception] = []
        slots = self._ordered_slots()

        for slot in slots:
            with self._lock:
                slot.calls += 1
            try:
                result = await slot.breaker.acall(lambda ep=slot.endpoint: afn(ep))
                with self._lock:
                    slot.successes += 1
                return result, slot.endpoint
            except CircuitOpenError as exc:
                errors.append(exc)
                if on_failover is not None:
                    on_failover(slot.endpoint, exc)
                continue
            except Exception as exc:
                with self._lock:
                    slot.failures += 1
                if not _should_failover(exc):
                    raise
                errors.append(exc)
                if on_failover is not None:
                    on_failover(slot.endpoint, exc)

        summary = "; ".join(f"[{type(e).__name__}] {e}" for e in errors)
        raise AllEndpointsFailedError(
            f"异步多端点故障转移池全部 {len(slots)} 个节点均调用失败：{summary}",
            errors=errors,
            details={"endpoint_count": len(slots), "error_count": len(errors)},
        )

    def health_snapshot(self) -> list[dict[str, Any]]:
        """返回每个端点的熔断器状态与成功/失败统计快照（脱敏，绝不含明文密钥）。"""
        out: list[dict[str, Any]] = []
        with self._lock:
            for slot in self._slots:
                out.append(
                    {
                        "name": slot.endpoint.name,
                        "base_url": slot.endpoint.base_url,
                        "model": slot.endpoint.model,
                        "state": slot.breaker.state.value,
                        "healthy": slot.breaker.state == CircuitState.CLOSED,
                        "calls": slot.calls,
                        "successes": slot.successes,
                        "failures": slot.failures,
                    }
                )
        return out


# ==============================================================================
# 并发批量执行器（ThreadPoolExecutor + contextvars 完整传播 + 绝不吞异常）
# ==============================================================================


@dataclass(slots=True)
class BatchItemResult(Generic[R]):
    """批量执行中单条任务的执行结果（严格区分成功值与异常对象）。"""

    index: int
    ok: bool
    value: R | None = None
    error: Exception | None = None
    latency_ms: float = 0.0

    def unwrap(self) -> R:
        """若成功则返回结果值；若失败则重新抛出原始异常。"""
        if not self.ok:
            if self.error is not None:
                raise self.error
            raise ModelAPIError(f"批量任务第 {self.index} 条失败且缺少异常对象")
        return self.value  # type: ignore[return-value]


@dataclass
class BatchSummary(Generic[R]):
    """批量并发执行汇总报告。"""

    total: int
    succeeded: int
    failed: int
    results: list[BatchItemResult[R]] = field(default_factory=list)

    @property
    def all_succeeded(self) -> bool:
        return self.failed == 0


class BatchExecutor:
    """并发批量执行器：向工作线程传播 ``contextvars``，严格保序且绝不静默吞异常。"""

    def __init__(self, *, max_workers: int = 8, clock: Clock | None = None) -> None:
        self.max_workers = max(int(max_workers), 1)
        self._clock = clock or DEFAULT_CLOCK

    def map(
        self,
        fn: Callable[[T], R],
        items: Sequence[T],
        *,
        max_workers: int | None = None,
        raise_on_error: bool = False,
    ) -> list[BatchItemResult[R]]:
        """并发对 ``items`` 中每项执行 ``fn``，传播调用方 ``contextvars`` 并严格按原始顺序返回结果列表。"""
        total = len(items)
        if total == 0:
            return []

        workers = min(max(int(max_workers or self.max_workers), 1), total)
        ordered_results: list[BatchItemResult[R] | None] = [None] * total

        def _run_one(idx: int, item: T) -> BatchItemResult[R]:
            t0 = self._clock.monotonic()
            try:
                val = fn(item)
                latency_ms = (self._clock.monotonic() - t0) * 1000.0
                return BatchItemResult(index=idx, ok=True, value=val, error=None, latency_ms=latency_ms)
            except Exception as exc:
                latency_ms = (self._clock.monotonic() - t0) * 1000.0
                return BatchItemResult(index=idx, ok=False, value=None, error=exc, latency_ms=latency_ms)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {}
            for idx, item in enumerate(items):
                # 关键防坑：每次提交都独立拷贝当前线程的 contextvars，保证作用域账本与追踪上下文无缝跨线程传播
                ctx = contextvars.copy_context()
                fut = pool.submit(ctx.run, _run_one, idx, item)
                futures[fut] = idx

            for fut in as_completed(futures):
                idx = futures[fut]
                ordered_results[idx] = fut.result()

        final_list = [res for res in ordered_results if res is not None]
        if raise_on_error:
            failed_items = [r for r in final_list if not r.ok]
            if failed_items:
                detail = "; ".join(f"#{r.index}: {type(r.error).__name__}({r.error})" for r in failed_items)
                raise ModelAPIError(
                    f"批量并发执行共 {total} 条，其中 {len(failed_items)} 条失败：{detail}",
                    code="batch_partial_failure",
                    retryable=False,
                    details={"total": total, "failed": len(failed_items), "failed_indices": [r.index for r in failed_items]},
                )
        return final_list

    def summarize(self, results: Sequence[BatchItemResult[R]]) -> BatchSummary[R]:
        """根据批量结果列表构建成功/失败计数汇总对象。"""
        ok_cnt = sum(1 for r in results if r.ok)
        fail_cnt = len(results) - ok_cnt
        return BatchSummary(total=len(results), succeeded=ok_cnt, failed=fail_cnt, results=list(results))
