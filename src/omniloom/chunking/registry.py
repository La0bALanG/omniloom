# ==============================================================================
# omniloom/chunking/registry.py
# 插件化策略注册中心（Registry Pattern）：支持配置驱动切换策略与业务方无侵入扩展
# ==============================================================================

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from omniloom.chunking.base import BaseChunker
from omniloom.errors import StrategyNotFoundError

# 泛型约束：被注册类必须是 BaseChunker 的子类
TChunker = TypeVar("TChunker", bound=type[BaseChunker])


class ChunkerRegistry:
    """全局切片策略注册中心：维护 `策略名 -> 切片器类` 的映射表。"""

    def __init__(self) -> None:
        self._registry: dict[str, type[BaseChunker]] = {}

    def register(self, name: str, cls: type[BaseChunker], overwrite: bool = False) -> type[BaseChunker]:
        """将切片器类注册到中心；默认禁止意外覆盖同名策略，需显式开启 overwrite。"""
        key = name.strip().lower()
        if not key:
            raise ValueError("策略注册名不能为空")
        if not issubclass(cls, BaseChunker):
            raise TypeError(f"注册类 {cls.__name__} 必须继承 BaseChunker")
        if key in self._registry and not overwrite:
            raise KeyError(f"切片策略 '{key}' 已注册，如需替换请显式指定 overwrite=True")
        cls.strategy_name = key
        self._registry[key] = cls
        return cls

    def get(self, name: str) -> type[BaseChunker]:
        """按注册名获取切片器类，不存在时抛出 StrategyNotFoundError 并给出可用列表提示。"""
        key = name.strip().lower()
        if key not in self._registry:
            available_list = sorted(self._registry.keys())
            available = ", ".join(available_list)
            raise StrategyNotFoundError(
                f"未知切片策略 '{name}'，当前已注册策略：[{available}]",
                code="strategy_not_found",
                details={"strategy": name, "available": available_list},
            )
        return self._registry[key]

    def create(self, name: str, **kwargs: Any) -> BaseChunker:
        """工厂方法：按策略名称与配置字典动态实例化切片器（适配 YAML/JSON 管道配置）。"""
        cls = self.get(name)
        return cls(**kwargs)

    def list_strategies(self) -> list[dict[str, str]]:
        """列出所有已注册策略的名称、所属家族、类名与简介。"""
        items: list[dict[str, str]] = []
        for name in sorted(self._registry.keys()):
            cls = self._registry[name]
            items.append(
                {
                    "name": name,
                    "family": getattr(cls, "strategy_family", "generic"),
                    "class_name": cls.__name__,
                    "description": getattr(cls, "description", ""),
                }
            )
        return items

    def names(self) -> list[str]:
        """返回按字母序排列的所有已注册策略名列表。"""
        return sorted(self._registry.keys())


# 创建进程级默认全局注册中心单例
DEFAULT_REGISTRY = ChunkerRegistry()


def register_chunker(name: str, overwrite: bool = False) -> Callable[[TChunker], TChunker]:
    """类装饰器：一行代码将内置或业务自定义切片器注册到全局中心。"""

    def _decorator(cls: TChunker) -> TChunker:
        DEFAULT_REGISTRY.register(name=name, cls=cls, overwrite=overwrite)
        return cls

    return _decorator


def create_chunker(name: str, **kwargs: Any) -> BaseChunker:
    """快捷工厂函数：从全局注册中心按名称创建切片器实例。"""
    return DEFAULT_REGISTRY.create(name=name, **kwargs)


def list_chunkers() -> list[dict[str, str]]:
    """快捷查询函数：列出全局注册中心中的所有可用切片策略。"""
    return DEFAULT_REGISTRY.list_strategies()
