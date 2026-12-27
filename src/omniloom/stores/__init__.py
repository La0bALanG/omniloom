"""OmniLoom 异构向量库统一封装子包（统一入口 + 声明式过滤 + 7 大引擎 + SQLiteDocStore）。

核心设计：
- 默认仅导入零第三方重依赖的核心协议、过滤器、注册表、`NumpyVectorStore` 与 `SQLiteDocStore`；
- 六大主流向量库类（`FaissVectorStore` / `QdrantVectorStore` / `MilvusVectorStore` /
  `ChromaVectorStore` / `LanceDBVectorStore` / `RedisVectorStore`）通过 PEP 562 `__getattr__`
  实现按需懒导入，确保未安装可选扩展依赖时也能安全导入本模块。
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from omniloom.stores.base import BaseVectorStore, resolve_posix_db_dir, supports_posix_atomic_fs
from omniloom.stores.benchmark import (
    BenchmarkReport,
    EngineBenchmarkResult,
    VectorStoreBenchmark,
    generate_clustered_dataset,
)
from omniloom.stores.docstore import SQLiteDocStore
from omniloom.stores.filters import (
    FieldCondition,
    MetadataFilter,
    combine_filters,
    compile_chroma_filter,
    compile_lancedb_filter,
    compile_milvus_filter,
    compile_qdrant_filter,
    compile_redis_filter,
    parse_filter,
)
from omniloom.stores.numpy_store import NumpyVectorStore
from omniloom.stores.registry import (
    EngineSpec,
    VectorStoreRegistry,
    create_vector_store,
    get_default_registry,
    list_vector_stores,
    register_vector_store,
)

if TYPE_CHECKING:
    from omniloom.stores.chroma_store import ChromaVectorStore
    from omniloom.stores.faiss_store import FaissVectorStore
    from omniloom.stores.lancedb_store import LanceDBVectorStore
    from omniloom.stores.milvus_store import MilvusVectorStore
    from omniloom.stores.qdrant_store import QdrantVectorStore
    from omniloom.stores.redis_store import RedisVectorStore

_LAZY_STORES: dict[str, tuple[str, str]] = {
    "FaissVectorStore": ("omniloom.stores.faiss_store", "FaissVectorStore"),
    "QdrantVectorStore": ("omniloom.stores.qdrant_store", "QdrantVectorStore"),
    "MilvusVectorStore": ("omniloom.stores.milvus_store", "MilvusVectorStore"),
    "ChromaVectorStore": ("omniloom.stores.chroma_store", "ChromaVectorStore"),
    "LanceDBVectorStore": ("omniloom.stores.lancedb_store", "LanceDBVectorStore"),
    "RedisVectorStore": ("omniloom.stores.redis_store", "RedisVectorStore"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_STORES:
        mod_path, cls_name = _LAZY_STORES[name]
        module = importlib.import_module(mod_path)
        return getattr(module, cls_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseVectorStore",
    "resolve_posix_db_dir",
    "supports_posix_atomic_fs",
    "FieldCondition",
    "MetadataFilter",
    "parse_filter",
    "combine_filters",
    "compile_qdrant_filter",
    "compile_milvus_filter",
    "compile_chroma_filter",
    "compile_lancedb_filter",
    "compile_redis_filter",
    "EngineSpec",
    "VectorStoreRegistry",
    "get_default_registry",
    "register_vector_store",
    "list_vector_stores",
    "create_vector_store",
    "NumpyVectorStore",
    "FaissVectorStore",
    "QdrantVectorStore",
    "MilvusVectorStore",
    "ChromaVectorStore",
    "LanceDBVectorStore",
    "RedisVectorStore",
    "SQLiteDocStore",
    "generate_clustered_dataset",
    "EngineBenchmarkResult",
    "BenchmarkReport",
    "VectorStoreBenchmark",
]
