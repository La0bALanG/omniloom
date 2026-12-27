"""OmniLoom 异构向量库插件注册中心与统一工厂入口（create_vector_store）。

设计要点：
1. 采用懒导入（lazy import）机制：注册表中记录模块路径与类名，仅在真正实例化某引擎时才导入对应适配器，
   确保只安装 `pip install omniloom` 核心包的用户也能安全导入 `omniloom.stores` 并立即使用 `numpy` 引擎。
2. 统一核心工厂入口 `create_vector_store(engine, ...)`：仅修改一个 `engine` 参数，业务代码零改动即可在
   `qdrant` / `milvus` / `chroma` / `lancedb` / `faiss` / `redis` / `numpy` 七大引擎间无缝切换。
3. 支持通过 `@register_vector_store` 装饰器扩展第三方自定义向量库后端。
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omniloom.errors import EngineNotSupportedError, OptionalDependencyError
from omniloom.stores.base import BaseVectorStore


@dataclass(slots=True)
class EngineSpec:
    """向量库引擎注册元数据描述。"""

    name: str
    aliases: tuple[str, ...]
    module_path: str
    class_name: str
    required_modules: tuple[str, ...]
    package_name: str
    extra: str
    description: str
    store_cls: type[BaseVectorStore] | None = None

    def is_available(self) -> bool:
        """通过 `find_spec` 零副作用探测当前 Python 环境是否已安装所需依赖。"""
        if self.store_cls is not None and not self.required_modules:
            return True
        return all(importlib.util.find_spec(mod) is not None for mod in self.required_modules)

    def load_class(self) -> type[BaseVectorStore]:
        """按需懒加载引擎适配器类；缺依赖时抛出清晰的 `OptionalDependencyError`。"""
        if self.store_cls is not None:
            return self.store_cls
        if not self.is_available():
            raise OptionalDependencyError(self.package_name, self.extra, f"{self.name} 向量库引擎")
        module = importlib.import_module(self.module_path)
        cls = getattr(module, self.class_name)
        self.store_cls = cls
        return cls


class VectorStoreRegistry:
    """异构向量库引擎注册中心（支持规范名与多别名路由）。"""

    def __init__(self) -> None:
        self._specs: dict[str, EngineSpec] = {}
        self._alias_map: dict[str, str] = {}

    def register_spec(self, spec: EngineSpec) -> None:
        """注册懒加载引擎规范及其全部别名。"""
        canonical = spec.name.strip().lower()
        self._specs[canonical] = spec
        self._alias_map[canonical] = canonical
        for alias in spec.aliases:
            self._alias_map[alias.strip().lower()] = canonical

    def register_class(
        self,
        name: str,
        store_cls: type[BaseVectorStore],
        *,
        aliases: Sequence[str] = (),
        required_modules: Sequence[str] = (),
        package_name: str = "",
        extra: str = "stores",
        description: str = "",
    ) -> None:
        """直接注册已导入的自定义 `BaseVectorStore` 子类。"""
        spec = EngineSpec(
            name=name.strip().lower(),
            aliases=tuple(a.strip().lower() for a in aliases),
            module_path=store_cls.__module__,
            class_name=store_cls.__name__,
            required_modules=tuple(required_modules),
            package_name=package_name,
            extra=extra,
            description=description or (store_cls.__doc__ or "").strip().splitlines()[0],
            store_cls=store_cls,
        )
        self.register_spec(spec)

    def resolve_name(self, engine: str) -> str:
        """将引擎名或别名解析为规范引擎名，未注册时抛出 `EngineNotSupportedError`。"""
        key = (engine or "").strip().lower()
        if key not in self._alias_map:
            supported = ", ".join(sorted(self._specs.keys()))
            raise EngineNotSupportedError(
                f"不支持的向量库引擎 '{engine}'。已注册引擎：{supported}",
                details={"engine": engine, "supported_engines": sorted(self._specs.keys())},
            )
        return self._alias_map[key]

    def get_spec(self, engine: str) -> EngineSpec:
        """获取指定引擎的注册规范。"""
        return self._specs[self.resolve_name(engine)]

    def list_engines(self) -> list[dict[str, Any]]:
        """返回所有已注册引擎的清单与当前环境依赖就绪状态。"""
        rows: list[dict[str, Any]] = []
        for canonical in sorted(self._specs.keys()):
            spec = self._specs[canonical]
            rows.append(
                {
                    "name": spec.name,
                    "aliases": list(spec.aliases),
                    "available": spec.is_available(),
                    "package": spec.package_name or "(core)",
                    "extra": spec.extra or "(core)",
                    "description": spec.description,
                }
            )
        return rows

    def create(
        self,
        engine: str,
        *,
        path: str | Path | None = None,
        collection_name: str = "default",
        dimension: int | None = None,
        metric: str = "cosine",
        **kwargs: Any,
    ) -> BaseVectorStore:
        """按引擎名称实例化对应的统一向量库适配器。"""
        spec = self.get_spec(engine)
        cls = spec.load_class()
        return cls(
            path=path,
            collection_name=collection_name,
            dimension=dimension,
            metric=metric,
            **kwargs,
        )


# 全局默认注册表实例，并预注册 OmniLoom 全部 7 大内置向量库引擎
_DEFAULT_REGISTRY = VectorStoreRegistry()

_BUILTIN_SPECS: tuple[EngineSpec, ...] = (
    EngineSpec(
        name="numpy",
        aliases=("local", "memory"),
        module_path="omniloom.stores.numpy_store",
        class_name="NumpyVectorStore",
        required_modules=(),
        package_name="numpy",
        extra="",
        description="零第三方重依赖纯 NumPy + JSON/NPZ 本地持久化兜底向量库（开箱即用）",
    ),
    EngineSpec(
        name="faiss",
        aliases=("faiss_cpu",),
        module_path="omniloom.stores.faiss_store",
        class_name="FaissVectorStore",
        required_modules=("faiss",),
        package_name="faiss-cpu",
        extra="faiss",
        description="Meta FAISS 高性能单机向量引擎（Flat/HNSW/IVF + Filtered-ANN 过滤坍塌自适应路由）",
    ),
    EngineSpec(
        name="qdrant",
        aliases=("qdrant_local",),
        module_path="omniloom.stores.qdrant_store",
        class_name="QdrantVectorStore",
        required_modules=("qdrant_client",),
        package_name="qdrant-client",
        extra="qdrant",
        description="Qdrant 本地持久化与分布式集群引擎（UUID5 映射 + Filterable HNSW + 可选 1-bit BQ）",
    ),
    EngineSpec(
        name="milvus",
        aliases=("milvus_lite",),
        module_path="omniloom.stores.milvus_store",
        class_name="MilvusVectorStore",
        required_modules=("pymilvus",),
        package_name="pymilvus",
        extra="milvus",
        description="Milvus Lite 单文件嵌入式与分布式集群引擎（动态 JSON 字段 + 布尔表达式预过滤）",
    ),
    EngineSpec(
        name="chroma",
        aliases=("chromadb",),
        module_path="omniloom.stores.chroma_store",
        class_name="ChromaVectorStore",
        required_modules=("chromadb",),
        package_name="chromadb",
        extra="chroma",
        description="ChromaDB 轻量嵌入式与 HTTP 服务向量库（原生 where/where_document 双过滤）",
    ),
    EngineSpec(
        name="lancedb",
        aliases=("lance",),
        module_path="omniloom.stores.lancedb_store",
        class_name="LanceDBVectorStore",
        required_modules=("lancedb", "pyarrow"),
        package_name="lancedb",
        extra="lancedb",
        description="LanceDB 列式 Arrow/Lance 磁盘原生向量库（SQL prefilter + 零拷贝持久化）",
    ),
    EngineSpec(
        name="redis",
        aliases=("redisearch", "redis_stack"),
        module_path="omniloom.stores.redis_store",
        class_name="RedisVectorStore",
        required_modules=("redis",),
        package_name="redis",
        extra="redis",
        description="Redis RediSearch 内存低延迟向量检索引擎（HNSW/FLAT + TAG/NUMERIC 预过滤 + TTL）",
    ),
)

for _spec in _BUILTIN_SPECS:
    _DEFAULT_REGISTRY.register_spec(_spec)


def get_default_registry() -> VectorStoreRegistry:
    """获取全局默认向量库注册中心实例。"""
    return _DEFAULT_REGISTRY


def register_vector_store(
    name: str,
    *,
    aliases: Sequence[str] = (),
    required_modules: Sequence[str] = (),
    package_name: str = "",
    extra: str = "stores",
    description: str = "",
) -> Callable[[type[BaseVectorStore]], type[BaseVectorStore]]:
    """类装饰器：将自定义 `BaseVectorStore` 子类注册到全局默认注册中心。"""

    def _decorator(cls: type[BaseVectorStore]) -> type[BaseVectorStore]:
        _DEFAULT_REGISTRY.register_class(
            name,
            cls,
            aliases=aliases,
            required_modules=required_modules,
            package_name=package_name,
            extra=extra,
            description=description,
        )
        return cls

    return _decorator


def list_vector_stores() -> list[dict[str, Any]]:
    """列出全部已注册的异构向量库引擎及当前运行环境可用状态。"""
    return _DEFAULT_REGISTRY.list_engines()


def create_vector_store(
    engine: str,
    *,
    path: str | Path | None = None,
    collection_name: str = "default",
    dimension: int | None = None,
    metric: str = "cosine",
    **kwargs: Any,
) -> BaseVectorStore:
    """OmniLoom 异构向量库统一核心工厂入口。

    仅修改 `engine` 参数（`qdrant` / `milvus` / `milvus_lite` / `chroma` / `chromadb` /
    `lancedb` / `lance` / `faiss` / `redis` / `numpy`），即可无缝切换底层向量存储引擎。
    """
    return _DEFAULT_REGISTRY.create(
        engine,
        path=path,
        collection_name=collection_name,
        dimension=dimension,
        metric=metric,
        **kwargs,
    )


__all__ = [
    "EngineSpec",
    "VectorStoreRegistry",
    "get_default_registry",
    "register_vector_store",
    "list_vector_stores",
    "create_vector_store",
]
