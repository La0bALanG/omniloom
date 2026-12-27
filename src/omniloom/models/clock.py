"""可注入时钟抽象（Clock / SystemClock / FakeClock）。

设计动机：
高可用 SDK 中存在大量与时间相关的逻辑（指数退避重试、Retry-After、双令牌桶限流补充、
三态熔断器冷却恢复、缓存 TTL 过期、PaddleOCR 异步轮询与排队超时降级）。
如果业务代码直接调用 ``time.sleep`` 或 ``time.monotonic``，单元测试将被迫真实等待数分钟。
通过将所有时间读取与休眠行为收口到 ``Clock`` 协议，生产环境注入 ``SystemClock``，
离线测试注入 ``FakeClock``，即可在 0 毫秒真实等待下对复杂时序边界做 100% 确定性验证。
"""

from __future__ import annotations

import asyncio
import threading
import time
from abc import ABC, abstractmethod


class Clock(ABC):
    """统一时钟抽象基类，约束同步与异步的时间读取及休眠行为。"""

    @abstractmethod
    def monotonic(self) -> float:
        """返回单调递增时钟（秒），用于延迟统计、令牌桶补充与超时判定。"""

    @abstractmethod
    def wall_time(self) -> float:
        """返回 Unix 纪元挂钟时间戳（秒），用于缓存过期时间、审计日志与 HTTP-date 解析。"""

    @abstractmethod
    def sleep(self, seconds: float) -> None:
        """同步休眠指定秒数（小于等于 0 时不等待）。"""

    @abstractmethod
    async def asleep(self, seconds: float) -> None:
        """异步休眠指定秒数（小于等于 0 时不等待）。"""


class SystemClock(Clock):
    """生产环境真实系统时钟实现。"""

    def monotonic(self) -> float:
        return time.monotonic()

    def wall_time(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    async def asleep(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)


class FakeClock(Clock):
    """线程安全的确定性虚拟时钟，供单元测试零真实等待运行。

    每次调用 ``sleep`` 或 ``asleep`` 会立即推进内部单调时钟与挂钟时间，
    并把等待时长记录到 ``sleep_calls`` 以便断言退避策略与 ``Retry-After`` 行为。
    """

    def __init__(self, start_monotonic: float = 1000.0, start_wall: float = 1_700_000_000.0) -> None:
        self._lock = threading.Lock()
        self._monotonic = float(start_monotonic)
        self._wall = float(start_wall)
        self._sleep_calls: list[float] = []

    @property
    def sleep_calls(self) -> list[float]:
        """返回历史所有休眠调用秒数的拷贝。"""
        with self._lock:
            return list(self._sleep_calls)

    @property
    def total_slept(self) -> float:
        """返回累计虚拟休眠总秒数。"""
        with self._lock:
            return sum(self._sleep_calls)

    def monotonic(self) -> float:
        with self._lock:
            return self._monotonic

    def wall_time(self) -> float:
        with self._lock:
            return self._wall

    def advance(self, seconds: float) -> float:
        """手动向前推进虚拟时钟指定秒数，并返回新的单调时间。"""
        if seconds < 0:
            raise ValueError(f"虚拟时钟不允许倒退：{seconds}")
        with self._lock:
            self._monotonic += seconds
            self._wall += seconds
            return self._monotonic

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._lock:
            self._sleep_calls.append(float(seconds))
            self._monotonic += seconds
            self._wall += seconds

    async def asleep(self, seconds: float) -> None:
        # 虚拟时钟异步休眠仍执行一次最小调度让出，避免事件循环饥饿，但不消耗真实墙钟时间
        self.sleep(seconds)
        await asyncio.sleep(0)

    def reset_records(self) -> None:
        """清空已记录的休眠调用日志（不回拨当前虚拟时间）。"""
        with self._lock:
            self._sleep_calls.clear()


DEFAULT_CLOCK = SystemClock()
