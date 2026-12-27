"""三态熔断器（CLOSED / OPEN / HALF_OPEN），内置半开单探针互斥防惊群机制。

核心防坑（对应高并发生产故障）：
当熔断器在 ``OPEN`` 冷却期到期瞬间，若线上同时有 50 个并发线程请求进来，
朴素实现会让 50 个线程同时看到 ``now - opened_at >= recovery_timeout``，
于是 50 个请求一起涌入刚恢复的上游服务引发二次雪崩（惊群效应）。

本实现使用 ``threading.Lock`` + ``_half_open_probe_in_flight`` 原子占位标记，
严格保证 ``HALF_OPEN`` 阶段**同时仅放行 1 个探针请求**，其余并发线程立即收到
``CircuitOpenError`` 快速失败；探针成功则恢复 ``CLOSED``，探针失败则立即重回 ``OPEN``。
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any, TypeVar

from omniloom.errors import CircuitOpenError, OmniLoomError
from omniloom.models.clock import DEFAULT_CLOCK, Clock

T = TypeVar("T")


class CircuitState(StrEnum):
    """三态熔断器状态枚举。"""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def default_should_trip(exc: BaseException) -> bool:
    """判定某个异常是否属于应计入熔断器故障计数的上游异常。

    设计原则：
    - 上游瞬时/服务端故障（5xx / 429 / 超时 / 断连，即 ``OmniLoomError.retryable=True``）计入故障；
    - 客户端错误（400 参数非法 / 401 鉴权错误 / 成本预算超限）属于调用方自身问题，不拖垮全站熔断器；
    - 非 SDK 原生异常（如裸 ``TimeoutError`` / ``OSError`` / ``RuntimeError``）默认计入故障。
    """
    if isinstance(exc, CircuitOpenError):
        return False
    if isinstance(exc, OmniLoomError):
        return bool(exc.retryable)
    return isinstance(exc, Exception)


class CircuitBreaker:
    """线程安全三态熔断器（支持连续失败阈值、滑动窗口失败阈值与半开单探针互斥）。"""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        success_threshold: int = 1,
        window_size: int | None = None,
        clock: Clock | None = None,
        name: str = "default",
        trip_predicate: Callable[[BaseException], bool] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold 必须 >= 1")
        if recovery_timeout < 0:
            raise ValueError("recovery_timeout 必须 >= 0")
        if success_threshold < 1:
            raise ValueError("success_threshold 必须 >= 1")

        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = float(recovery_timeout)
        self.success_threshold = success_threshold
        self.window_size = window_size
        self._clock = clock or DEFAULT_CLOCK
        self._should_trip = trip_predicate or default_should_trip

        self._lock = threading.Lock()
        self._state: CircuitState = CircuitState.CLOSED
        self._consecutive_failures: int = 0
        self._half_open_successes: int = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight: bool = False
        self._window: deque[bool] | None = deque(maxlen=window_size) if window_size else None

        # 运维观测计数
        self._total_rejected: int = 0
        self._total_trips: int = 0
        self._half_open_probes: int = 0

    @property
    def state(self) -> CircuitState:
        """返回当前熔断器状态（若 OPEN 已过冷却期则返回 HALF_OPEN 视角而不占用探针）。"""
        with self._lock:
            if self._state == CircuitState.OPEN and self._opened_at is not None:
                if (self._clock.monotonic() - self._opened_at) >= self.recovery_timeout:
                    return CircuitState.HALF_OPEN
            return self._state

    def before_call(self) -> bool:
        """请求放行前检查：返回 True 表示本次调用持有 HALF_OPEN 唯一探针通行证。

        若当前处于 OPEN 冷却期内，或处于 HALF_OPEN 且已有探针在飞，则立即抛出 ``CircuitOpenError``。
        """
        now = self._clock.monotonic()
        with self._lock:
            if self._state == CircuitState.CLOSED:
                return False

            if self._state == CircuitState.OPEN:
                assert self._opened_at is not None
                reset_at = self._opened_at + self.recovery_timeout
                if now < reset_at:
                    self._total_rejected += 1
                    remaining = max(reset_at - now, 0.0)
                    raise CircuitOpenError(
                        f"熔断器 [{self.name}] 处于 OPEN 状态，拒绝放行请求（距冷却恢复还剩 {remaining:.1f}s）。",
                        reset_at=reset_at,
                        provider=self.name,
                    )
                # 冷却期已到：原子切换至 HALF_OPEN 并授予当前唯一线程探针通行证
                self._state = CircuitState.HALF_OPEN
                self._half_open_successes = 0
                self._half_open_probe_in_flight = True
                self._half_open_probes += 1
                return True

            # 当前已处于 HALF_OPEN 状态：严格执行单探针互斥，阻断惊群
            if self._half_open_probe_in_flight:
                self._total_rejected += 1
                raise CircuitOpenError(
                    f"熔断器 [{self.name}] 处于 HALF_OPEN 探测中（已有探针在执行），拒绝并发惊群请求。",
                    provider=self.name,
                )
            self._half_open_probe_in_flight = True
            self._half_open_probes += 1
            return True

    def record_success(self, *, is_probe: bool = False) -> None:
        """记录单次调用成功，推动 HALF_OPEN 恢复至 CLOSED 或清零连续失败计数。"""
        with self._lock:
            if self._state == CircuitState.HALF_OPEN or is_probe:
                self._half_open_probe_in_flight = False
                self._half_open_successes += 1
                if self._half_open_successes >= self.success_threshold:
                    self._transition_to_closed_locked()
            elif self._state == CircuitState.CLOSED:
                self._consecutive_failures = 0
                if self._window is not None:
                    self._window.append(True)

    def record_failure(self, exc: BaseException, *, is_probe: bool = False) -> None:
        """记录单次调用异常；若属于上游故障则累加计数并在达到阈值时跳闸至 OPEN。"""
        should_trip = self._should_trip(exc)
        now = self._clock.monotonic()
        with self._lock:
            if self._state == CircuitState.HALF_OPEN or is_probe:
                self._half_open_probe_in_flight = False
                if should_trip:
                    # 探针遭遇上游故障：立刻重回 OPEN 并重置冷却计时
                    self._transition_to_open_locked(now)
                return

            if not should_trip:
                return

            if self._state == CircuitState.CLOSED:
                self._consecutive_failures += 1
                if self._window is not None:
                    self._window.append(False)
                    failed_in_window = sum(1 for ok in self._window if not ok)
                    if failed_in_window >= self.failure_threshold:
                        self._transition_to_open_locked(now)
                elif self._consecutive_failures >= self.failure_threshold:
                    self._transition_to_open_locked(now)

    def release_probe_without_outcome(self, *, is_probe: bool) -> None:
        """在探针被外部取消等无结果场景下安全释放探针槽位，防止熔断器永久锁死。"""
        if not is_probe:
            return
        with self._lock:
            self._half_open_probe_in_flight = False

    def call(self, fn: Callable[[], T]) -> T:
        """同步受熔断器保护执行目标函数。"""
        is_probe = self.before_call()
        settled = False
        try:
            result = fn()
            self.record_success(is_probe=is_probe)
            settled = True
            return result
        except BaseException as exc:
            self.record_failure(exc, is_probe=is_probe)
            settled = True
            raise
        finally:
            if not settled:
                self.release_probe_without_outcome(is_probe=is_probe)

    async def acall(self, afn: Callable[[], Awaitable[T]]) -> T:
        """异步受熔断器保护执行协程函数。"""
        is_probe = self.before_call()
        settled = False
        try:
            result = await afn()
            self.record_success(is_probe=is_probe)
            settled = True
            return result
        except BaseException as exc:
            self.record_failure(exc, is_probe=is_probe)
            settled = True
            raise
        finally:
            if not settled:
                self.release_probe_without_outcome(is_probe=is_probe)

    def reset(self) -> None:
        """人工强制复位熔断器至 CLOSED 状态（用于运维恢复或测试重置）。"""
        with self._lock:
            self._transition_to_closed_locked()

    def snapshot(self) -> dict[str, Any]:
        """导出当前熔断器运维状态快照。"""
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "consecutive_failures": self._consecutive_failures,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout": self.recovery_timeout,
                "half_open_probe_in_flight": self._half_open_probe_in_flight,
                "half_open_probes": self._half_open_probes,
                "total_trips": self._total_trips,
                "total_rejected": self._total_rejected,
            }

    def _transition_to_open_locked(self, now: float) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = now
        self._half_open_successes = 0
        self._half_open_probe_in_flight = False
        self._total_trips += 1

    def _transition_to_closed_locked(self) -> None:
        self._state = CircuitState.CLOSED
        self._opened_at = None
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._half_open_probe_in_flight = False
        if self._window is not None:
            self._window.clear()
