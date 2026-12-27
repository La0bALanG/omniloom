# ==============================================================================
# omniloom/chunking/ingestion.py
# 端到端全策略切分、质检、向量化与持久化入库/检索编排层
# 完整打通：OmniLoom Governance 同构资产（.md + .content_list.json）
#       -> 任意切片策略（16 种内置策略 + 自定义插件 / recipe.json / --auto-profile）
#       -> 8 项自动化结构质检门禁（严格模式抛 ValidationFailedError）
#       -> 策略感知向量编码（通过 OmniModelClient / ModelClientProtocol，含 Late Chunking 后池化）
#       -> 双库幂等持久化（委托 omniloom.stores 解锁全部 7 种向量后端 + SQLiteDocStore）
#       -> 语义检索 + 噪音角色隔离 + Small-to-Big 父块回查 + PDF bbox 双向溯源
# ==============================================================================

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.chunking.base import BaseChunker, TokenCounter, load_default_model_client
from omniloom.chunking.multi_index import MultiIndexChunkRouter
from omniloom.chunking.profiler import DocumentProfiler, get_builtin_recipe
from omniloom.chunking.registry import DEFAULT_REGISTRY
from omniloom.chunking.schema import (
    Chunk,
    ChunkDocument,
    ChunkingRecipe,
    IngestionBundle,
    SearchHit,
)
from omniloom.chunking.strategies.frontier_llm import LateChunkingApproximator
from omniloom.chunking.strategies.hierarchical import (
    DocSummaryChunker,
    MultiRepresentationChunker,
    ParentChildChunker,
)
from omniloom.chunking.strategies.hybrid_modal import HybridModalChunker
from omniloom.chunking.strategies.ir_rechunker import IRRechunker
from omniloom.chunking.validator import validate_chunks
from omniloom.config import OmniLoomConfig
from omniloom.contracts import (
    ModelClientProtocol,
    VectorRecord,
    VectorSearchHit,
    VectorStoreProtocol,
)
from omniloom.errors import ValidationFailedError

EmbedFn = Callable[[list[str]], np.ndarray]
LLMTextFn = Callable[[str, str], str]
LLMCachedChatFn = Callable[[str, str], dict[str, Any] | str]

# 全部支持的向量库后端清单（由 omniloom.stores 统一承载）
SUPPORTED_BACKENDS: tuple[str, ...] = (
    "qdrant",
    "milvus",
    "chroma",
    "lancedb",
    "faiss",
    "redis",
    "numpy",
)

# 需要严格表头门禁校验的结构感知策略集合（规则盲切基线如 fixed_token 天然可能切开表格，质检给告警而非误判）
_STRUCTURE_STRICT_STRATEGIES: frozenset[str] = frozenset(
    {"hybrid_modal", "ir_rechunk", "markdown_hierarchy", "parent_child", "doc_summary", "contextual_retrieval"}
)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """将向量矩阵统一规范化为 L2 单位长度的 float32 二维矩阵，避免零向量除零。"""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _chunk_to_vector_record(chunk: Chunk, vector: np.ndarray) -> VectorRecord:
    """将标准 Chunk 与其向量编码封装为跨 7 大向量引擎通用的 VectorRecord 契约。"""
    m = chunk.metadata
    payload: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "doc_id": m.doc_id,
        "source_name": m.source_name,
        "doc_type": m.doc_type,
        "strategy": m.strategy,
        "chunk_index": int(m.chunk_index),
        "chunk_role": m.chunk_role,
        "section_path": m.section_path,
        "page_num": int(m.page_num) if m.page_num is not None else -1,
        "parent_id": m.parent_id or "",
        "index_text": chunk.index_text,
        "display_text": chunk.display_text,
        "window_context": m.window_context or "",
        "page_nums_json": json.dumps(m.page_nums, ensure_ascii=False),
        "md_source_map_json": json.dumps(m.md_source_map, ensure_ascii=False),
        "pdf_source_map_json": json.dumps(m.pdf_source_map, ensure_ascii=False),
        "asset_uris_json": json.dumps(m.asset_uris, ensure_ascii=False),
        "labels_json": json.dumps(m.labels, ensure_ascii=False),
        "block_types_json": json.dumps(m.block_types, ensure_ascii=False),
    }
    return VectorRecord(
        id=chunk.chunk_id,
        vector=np.asarray(vector, dtype=np.float32),
        text=chunk.index_text,
        metadata=payload,
    )


def _decode_vector_hit(hit: VectorSearchHit) -> dict[str, Any]:
    """反序列化 VectorSearchHit 中的扁平元数据，统一还原 page_num / SourceMap / labels / asset_uris。"""
    rec = hit.metadata or {}

    def _safe_loads(raw: Any, default: Any) -> Any:
        if isinstance(raw, (list, dict)):
            return raw
        try:
            val = json.loads(raw) if raw else default
            return default if val is None and default is not None else val
        except Exception:
            return default

    raw_page = rec.get("page_num", -1)
    page_num = int(raw_page) if isinstance(raw_page, (int, float)) and int(raw_page) > 0 else None
    return {
        "chunk_id": str(rec.get("chunk_id") or hit.id or ""),
        "doc_id": str(rec.get("doc_id") or ""),
        "source_name": str(rec.get("source_name") or ""),
        "strategy": str(rec.get("strategy") or ""),
        "chunk_role": str(rec.get("chunk_role") or "standard"),
        "section_path": str(rec.get("section_path") or ""),
        "page_num": page_num,
        "page_nums": _safe_loads(rec.get("page_nums_json"), []),
        "md_source_map": _safe_loads(rec.get("md_source_map_json"), None),
        "pdf_source_map": _safe_loads(rec.get("pdf_source_map_json"), []),
        "asset_uris": _safe_loads(rec.get("asset_uris_json"), []),
        "labels": _safe_loads(rec.get("labels_json"), {}),
        "parent_id": str(rec.get("parent_id") or "") or None,
        "index_text": str(rec.get("index_text") or hit.text or ""),
        "display_text": str(rec.get("display_text") or hit.text or ""),
        "window_context": str(rec.get("window_context") or "") or None,
    }


def _passes_filters(
    rec: dict[str, Any],
    exclude_roles: tuple[str, ...] | list[str] | None = None,
    labels_filter: dict[str, str] | None = None,
    doc_id_filter: str | None = None,
) -> bool:
    """跨 7 大向量引擎一致的后置精确过滤校验：角色隔离、文档限定与业务标签精确匹配。"""
    if doc_id_filter and rec.get("doc_id") != doc_id_filter:
        return False
    if exclude_roles and rec.get("chunk_role") in set(exclude_roles):
        return False
    if labels_filter:
        rec_labels = rec.get("labels") or {}
        for k, v in labels_filter.items():
            if str(rec_labels.get(k, "")) != str(v):
                return False
    return True


def _adapt_strategy_kwargs(
    cls: type[BaseChunker],
    raw_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """根据策略构造函数签名，将通用预算参数自动适配为策略真实形参名（保障 16 种策略一键无缝切换）。"""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    adapted = dict(raw_kwargs)

    # 快捷参数 max_tokens 跨策略智能别名映射（例如 fixed_token 用 chunk_size、ast_code 用 max_non_ws_chars）
    if "max_tokens" in adapted and "max_tokens" not in params:
        val = adapted.pop("max_tokens")
        if "chunk_size" in params and "chunk_size" not in adapted:
            adapted["chunk_size"] = val
        elif "base_max_tokens" in params and "base_max_tokens" not in adapted:
            adapted["base_max_tokens"] = val
        elif "section_max_tokens" in params and "section_max_tokens" not in adapted:
            adapted["section_max_tokens"] = val
        elif "parent_max_tokens" in params and "parent_max_tokens" not in adapted:
            adapted["parent_max_tokens"] = max(int(val), 180)
        elif "child_max_tokens" in params and "child_max_tokens" not in adapted:
            adapted["child_max_tokens"] = min(int(val), 160)
        elif "max_non_ws_chars" in params and "max_non_ws_chars" not in adapted:
            adapted["max_non_ws_chars"] = max(int(val) * 3, 400)

    # 快捷参数 overlap_tokens 跨策略智能别名映射
    if "overlap_tokens" in adapted and "overlap_tokens" not in params:
        val = adapted.pop("overlap_tokens")
        if "chunk_overlap" in params and "chunk_overlap" not in adapted:
            adapted["chunk_overlap"] = val
        elif "child_overlap_tokens" in params and "child_overlap_tokens" not in adapted:
            adapted["child_overlap_tokens"] = val

    if has_var_kw:
        return adapted
    return {k: v for k, v in adapted.items() if k in params}


class IngestionPipeline:
    """端到端知识库入库与检索编排引擎：打通 omniloom.models 与 omniloom.stores 全部 7 种向量引擎。"""

    def __init__(
        self,
        backend: str = "qdrant",
        db_dir: str | Path = "./omniloom_kb",
        collection_name: str = "omniloom_kb",
        vector_store: VectorStoreProtocol | None = None,
        doc_store: Any | None = None,
        model_client: ModelClientProtocol | None = None,
        embed_fn: EmbedFn | None = None,
        llm_fn: LLMTextFn | None = None,
        llm_chat_fn: LLMCachedChatFn | None = None,
        env_file: str | Path | None = None,
        token_counter: TokenCounter | None = None,
        **store_kwargs: Any,
    ) -> None:
        self._backend = backend.strip().lower()
        self.db_dir = Path(db_dir)
        self.collection_name = collection_name
        self._store_kwargs = dict(store_kwargs)
        # 延迟初始化向量库与父块 DocStore，保证纯离线 prepare_bundle() 与 CLI `chunk` 零副作用
        self._vector_store: VectorStoreProtocol | None = vector_store
        self._doc_store: Any | None = doc_store
        self.backend_name: str = (
            getattr(vector_store, "engine_name", None)
            or getattr(vector_store, "backend_name", None)
            or self._backend
        )
        self.token_counter = token_counter or TokenCounter()
        self._env_file = env_file
        self._model_client: ModelClientProtocol | None = model_client
        self._embed_fn = embed_fn
        self._llm_fn = llm_fn
        self._llm_chat_fn = llm_chat_fn

    @property
    def vector_store(self) -> VectorStoreProtocol:
        """按需懒加载 omniloom.stores 异构向量库实例（若未显式注入）。"""
        if self._vector_store is None:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            from omniloom.stores import create_vector_store

            sig = inspect.signature(create_vector_store)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            call_kwargs: dict[str, Any] = dict(self._store_kwargs)

            # 兼容 engine / backend 两种工厂命名
            if "engine" in params:
                call_kwargs.setdefault("engine", self._backend)
            elif "backend" in params:
                call_kwargs.setdefault("backend", self._backend)
            elif has_var_kw:
                call_kwargs.setdefault("engine", self._backend)

            # 兼容 collection_name / collection 命名
            if "collection_name" in params:
                call_kwargs.setdefault("collection_name", self.collection_name)
            elif "collection" in params:
                call_kwargs.setdefault("collection", self.collection_name)
            elif has_var_kw:
                call_kwargs.setdefault("collection_name", self.collection_name)

            # 兼容 persist_dir / db_dir / path / storage_dir 持久化目录参数命名
            for dir_key in ("persist_dir", "db_dir", "path", "storage_dir"):
                if dir_key in params:
                    call_kwargs.setdefault(dir_key, str(self.db_dir))
                    break
            else:
                if has_var_kw:
                    call_kwargs.setdefault("persist_dir", str(self.db_dir))

            if not has_var_kw:
                call_kwargs = {k: v for k, v in call_kwargs.items() if k in params}

            self._vector_store = create_vector_store(**call_kwargs)
            self.backend_name = (
                getattr(self._vector_store, "engine_name", None)
                or getattr(self._vector_store, "backend_name", None)
                or self._backend
            )
        return self._vector_store

    @property
    def doc_store(self) -> Any:
        """按需懒加载 omniloom.stores.SQLiteDocStore 父块存储实例（若未显式注入）。"""
        if self._doc_store is None:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            from omniloom.stores import SQLiteDocStore

            self._doc_store = SQLiteDocStore(self.db_dir / f"docstore_{self.collection_name}.sqlite")
        return self._doc_store

    def _get_model_client(self) -> ModelClientProtocol:
        """按需懒加载 OmniModelClient，保证离线纯规则/结构/画像路径零密钥依赖。"""
        if self._model_client is None:
            self._model_client = load_default_model_client(env_file=self._env_file)
        return self._model_client

    def _has_configured_llm_key(self) -> bool:
        """静默探测当前环境是否配置了可用 LLM 密钥（用于 DocSummary 离线优雅降级判断）。"""
        if self._llm_fn is not None or self._model_client is not None:
            return True
        try:
            cfg = OmniLoomConfig.from_env(self._env_file)
            return bool(cfg.llm_api_key)
        except Exception:
            return False

    def get_embed_fn(self) -> EmbedFn:
        """返回生效的 Embedding 向量化回调：外部显式 embed_fn > model_client > OmniModelClient。"""
        if self._embed_fn is not None:
            return self._embed_fn
        return self._get_model_client().embed_texts

    def get_llm_fn(self) -> LLMTextFn:
        """返回生效的纯文本 LLM 回调：外部显式 llm_fn > model_client > OmniModelClient。"""
        if self._llm_fn is not None:
            return self._llm_fn
        return self._get_model_client().llm_text

    def get_llm_chat_fn(self) -> LLMCachedChatFn:
        """返回生效的前缀缓存对话回调：外部显式 llm_chat_fn > model_client > OmniModelClient。"""
        if self._llm_chat_fn is not None:
            return self._llm_chat_fn
        return self._get_model_client().llm_cached_chat

    def create_configured_chunker(
        self,
        strategy: str,
        strategy_kwargs: dict[str, Any] | None = None,
    ) -> BaseChunker:
        """按策略注册名自动装配模型回调与共享 TokenCounter 并实例化切片器。"""
        cls = DEFAULT_REGISTRY.get(strategy)
        sig = inspect.signature(cls.__init__)
        params = sig.parameters
        kwargs = _adapt_strategy_kwargs(cls, strategy_kwargs or {})

        if "token_counter" in params and "token_counter" not in kwargs:
            kwargs["token_counter"] = self.token_counter
        if "model_client" in params and "model_client" not in kwargs and self._model_client is not None:
            kwargs["model_client"] = self._model_client

        # HybridModalChunker 按需懒注入：仅当使用 semantic 正文内核或 LLM 增强层时才触发模型客户端加载
        if issubclass(cls, HybridModalChunker):
            rec: ChunkingRecipe | None = kwargs.get("recipe")
            t_strat = kwargs.get("text_strategy") or (rec.block_policy.text_strategy if rec else "recursive_char")
            enh = kwargs.get("enhancement_mode") or (rec.enhancement_mode if rec else "none")
            if "embed_fn" not in kwargs and (self._embed_fn is not None or t_strat == "semantic"):
                kwargs["embed_fn"] = self.get_embed_fn()
            if "llm_chat_fn" not in kwargs and enh == "contextual_retrieval":
                kwargs["llm_chat_fn"] = self.get_llm_chat_fn()
            if "llm_fn" not in kwargs and enh == "doc_summary":
                if self._has_configured_llm_key():
                    kwargs["llm_fn"] = self.get_llm_fn()
            return cls(**kwargs)

        if "embed_fn" in params and "embed_fn" not in kwargs:
            kwargs["embed_fn"] = self.get_embed_fn()
        if "llm_chat_fn" in params and "llm_chat_fn" not in kwargs:
            kwargs["llm_chat_fn"] = self.get_llm_chat_fn()
        if "llm_fn" in params and "llm_fn" not in kwargs:
            if issubclass(cls, DocSummaryChunker):
                if self._has_configured_llm_key():
                    kwargs["llm_fn"] = self.get_llm_fn()
            else:
                kwargs["llm_fn"] = self.get_llm_fn()

        return cls(**kwargs)

    @staticmethod
    def _resolve_recipe(recipe: ChunkingRecipe | str | Path | None) -> ChunkingRecipe | None:
        """支持传入 ChunkingRecipe 实例、本地 JSON 路径或内置配方名（如 multimodal_hybrid / tech_code_doc）。"""
        if recipe is None:
            return None
        if isinstance(recipe, ChunkingRecipe):
            return recipe.model_copy(deep=True)
        cand = Path(recipe)
        if cand.is_file():
            return ChunkingRecipe.from_json_file(cand)
        return get_builtin_recipe(str(recipe))

    def prepare_bundle(
        self,
        doc_or_path: ChunkDocument | str | Path,
        strategy: str = "ir_rechunk",
        strategy_kwargs: dict[str, Any] | None = None,
        labels: dict[str, str] | None = None,
        strict_gate: bool = False,
        recipe: ChunkingRecipe | str | Path | None = None,
        auto_profile: bool = False,
        use_llm_profiler: bool = False,
    ) -> tuple[ChunkDocument, BaseChunker, IngestionBundle]:
        """加载文档 -> 可选自动画像/加载配方 -> 切分分流 -> 运行 8 项自动化结构质量门禁。"""
        # 1. 统一加载文档（本地路径自动配对伴生 .content_list.json）
        if isinstance(doc_or_path, Path):
            doc = ChunkDocument.from_file(doc_or_path, labels=labels)
        elif isinstance(doc_or_path, str) and len(doc_or_path) < 512 and Path(doc_or_path).is_file():
            doc = ChunkDocument.from_file(doc_or_path, labels=labels)
        else:
            chunker_tmp = IRRechunker(token_counter=self.token_counter)
            doc = chunker_tmp.normalize_document(doc_or_path, labels=labels)

        # 2. 解析生效配方（优先级：显式 recipe > auto_profile 自动画像 > 显式 strategy）
        active_recipe = self._resolve_recipe(recipe)
        if active_recipe is None and auto_profile:
            profiler = DocumentProfiler(token_counter=self.token_counter, model_client=self._model_client)
            llm_cb = self.get_llm_fn() if use_llm_profiler else None
            prof = profiler.profile(doc, use_llm=use_llm_profiler, llm_fn=llm_cb)
            active_recipe = prof.recommended_recipe

        eff_strategy = strategy
        eff_kwargs = dict(strategy_kwargs or {})
        if active_recipe is not None:
            eff_strategy = active_recipe.base_strategy
            if eff_strategy == "hybrid_modal":
                eff_kwargs["recipe"] = active_recipe
            else:
                eff_kwargs.setdefault("max_tokens", active_recipe.max_tokens)
                eff_kwargs.setdefault("overlap_tokens", active_recipe.overlap_tokens)
                eff_kwargs.update(active_recipe.extra_kwargs)

        # 3. 实例化目标策略并确保 Frontmatter 与外部业务标签融合
        chunker = self.create_configured_chunker(strategy=eff_strategy, strategy_kwargs=eff_kwargs)
        doc = chunker.normalize_document(doc, labels=labels)

        # 4. 按策略形态自动分流至 vector_chunks 与 docstore_parents
        vector_chunks: list[Chunk] = []
        docstore_parents: list[Chunk] = []
        doc_summary_chunk: Chunk | None = None
        use_late_vectors = isinstance(chunker, LateChunkingApproximator)

        if isinstance(chunker, HybridModalChunker) and chunker.enhancement_mode == "parent_child":
            pc_res = chunker.chunk_with_parents(doc)
            vector_chunks = pc_res.children
            docstore_parents = pc_res.parents
        elif isinstance(chunker, HybridModalChunker) and chunker.enhancement_mode == "doc_summary":
            ds_res = chunker.chunk_with_summary(doc)
            doc_summary_chunk = ds_res.doc_summary
            vector_chunks = [ds_res.doc_summary] + ds_res.section_chunks
            docstore_parents = [ds_res.doc_summary]
        elif isinstance(chunker, ParentChildChunker):
            pc_res = chunker.chunk_with_parents(doc)
            vector_chunks = pc_res.children
            docstore_parents = pc_res.parents
        elif isinstance(chunker, MultiRepresentationChunker):
            mr_res = chunker.chunk_with_parents(doc)
            vector_chunks = mr_res.index_chunks
            docstore_parents = mr_res.parents
        elif isinstance(chunker, DocSummaryChunker):
            ds_res = chunker.chunk_with_summary(doc)
            doc_summary_chunk = ds_res.doc_summary
            vector_chunks = [ds_res.doc_summary] + ds_res.section_chunks
            docstore_parents = [ds_res.doc_summary]
        else:
            vector_chunks = chunker.chunk(doc)

        # 5. 运行 8 项自动化结构质量门禁（严格模式下抛出 ValidationFailedError）
        strict_tbl = eff_strategy in _STRUCTURE_STRICT_STRATEGIES
        strict_orphan = eff_strategy in {"ir_rechunk", "hybrid_modal"}
        strict_vis = eff_strategy in {"ir_rechunk", "hybrid_modal"}
        report = validate_chunks(
            chunks=vector_chunks,
            parent_chunks=docstore_parents if docstore_parents else None,
            strict_table_header=strict_tbl,
            strict_orphan_heading=strict_orphan,
            strict_visual_binding=strict_vis,
        )
        if strict_gate and not report.passed:
            raise ValidationFailedError(
                f"切片质量门禁未通过（doc={doc.source_name}, strategy={eff_strategy}）：{report.issues[:5]}",
                code="chunk_validation_failed",
                details={
                    "doc_id": doc.doc_id,
                    "source_name": doc.source_name,
                    "strategy": eff_strategy,
                    "issues": report.issues,
                    "validation": report.model_dump(),
                },
            )

        # 6. 汇总降噪统计与旁路视觉资产清单
        ir_stats = chunker.last_stats if isinstance(chunker, (IRRechunker, HybridModalChunker)) else {}
        isolated_cnt = sum(1 for c in vector_chunks if c.metadata.chunk_role in {"reference", "toc"})
        vision_assets = MultiIndexChunkRouter.extract_vision_assets(doc)
        strategy_label = f"{eff_strategy}:{active_recipe.recipe_name}" if active_recipe is not None else eff_strategy

        bundle = IngestionBundle(
            doc_id=doc.doc_id,
            source_name=doc.source_name,
            strategy=strategy_label,
            vector_chunks=vector_chunks,
            docstore_parents=docstore_parents,
            doc_summary_chunk=doc_summary_chunk,
            vision_assets=vision_assets,
            use_late_vectors=use_late_vectors,
            skipped_noise_blocks=int(ir_stats.get("skipped_noise_blocks", 0)),
            isolated_aux_chunks=isolated_cnt,
            validation=report,
        )
        return doc, chunker, bundle

    # -------------------- DocStore 兼容适配调用辅助 --------------------

    def _docstore_delete_document(self, doc_id: str) -> None:
        if hasattr(self.doc_store, "delete_document"):
            self.doc_store.delete_document(doc_id)

    def _docstore_upsert_parents(self, parents: list[Chunk]) -> int:
        if not parents:
            return 0
        if hasattr(self.doc_store, "upsert_parents"):
            try:
                return int(self.doc_store.upsert_parents(parents))
            except TypeError:
                # 兼容仅接受纯 JSON 字典列表的 DocStore 实现
                return int(self.doc_store.upsert_parents([p.model_dump() for p in parents]))
        return 0

    def _docstore_upsert_vision_assets(self, doc_id: str, assets: list[dict[str, Any]]) -> int:
        if not assets or not hasattr(self.doc_store, "upsert_vision_assets"):
            return 0
        return int(self.doc_store.upsert_vision_assets(doc_id, assets))

    def _docstore_record_document(
        self,
        *,
        doc_id: str,
        source_name: str,
        doc_type: str,
        strategy: str,
        backend: str,
        vector_count: int,
        parent_count: int,
        vision_asset_count: int,
        labels: dict[str, str],
    ) -> None:
        if hasattr(self.doc_store, "record_document"):
            self.doc_store.record_document(
                doc_id=doc_id,
                source_name=source_name,
                doc_type=doc_type,
                strategy=strategy,
                backend=backend,
                vector_count=vector_count,
                parent_count=parent_count,
                vision_asset_count=vision_asset_count,
                labels=labels,
            )

    def _docstore_get_parent(self, parent_id: str) -> Chunk | None:
        if not parent_id or not hasattr(self.doc_store, "get_parent"):
            return None
        raw = self.doc_store.get_parent(parent_id)
        if raw is None:
            return None
        if isinstance(raw, Chunk):
            return raw
        if isinstance(raw, str):
            return Chunk.model_validate_json(raw)
        if isinstance(raw, dict):
            if "chunk_json" in raw and isinstance(raw["chunk_json"], str):
                return Chunk.model_validate_json(raw["chunk_json"])
            return Chunk.model_validate(raw)
        return None

    def _safe_vector_count(self) -> int:
        """安全查询向量库当前记录数（集合尚未创建时返回 0）。"""
        if not self.vector_store.has_collection(self.collection_name):
            return 0
        return int(self.vector_store.count(collection=self.collection_name))

    def ingest_document(
        self,
        doc_or_path: ChunkDocument | str | Path,
        strategy: str = "ir_rechunk",
        strategy_kwargs: dict[str, Any] | None = None,
        labels: dict[str, str] | None = None,
        strict_gate: bool = False,
        recipe: ChunkingRecipe | str | Path | None = None,
        auto_profile: bool = False,
        use_llm_profiler: bool = False,
    ) -> dict[str, Any]:
        """单文档端到端闭环：切分 -> 8 项质检 -> 编码 -> 按 doc_id 幂等删除旧片 -> 双库落盘。"""
        doc, chunker, bundle = self.prepare_bundle(
            doc_or_path=doc_or_path,
            strategy=strategy,
            strategy_kwargs=strategy_kwargs,
            labels=labels,
            strict_gate=strict_gate,
            recipe=recipe,
            auto_profile=auto_profile,
            use_llm_profiler=use_llm_profiler,
        )
        eff_strategy = bundle.strategy
        if not bundle.vector_chunks:
            return {
                "doc_id": doc.doc_id,
                "source_name": doc.source_name,
                "strategy": eff_strategy,
                "backend": self.backend_name,
                "vector_chunks": 0,
                "docstore_parents": 0,
                "vision_assets": len(bundle.vision_assets),
                "validation_passed": False,
            }

        # 策略感知向量编码：Late Chunking 走 encode_late_vectors()，其余策略批量编码 index_text
        embed_fn = self.get_embed_fn()
        encoding_mode = "standard_dense"
        if bundle.use_late_vectors and isinstance(chunker, LateChunkingApproximator):
            vectors, encoding_mode = chunker.encode_late_vectors(doc, bundle.vector_chunks, embed_fn=embed_fn)
        else:
            vectors = embed_fn([c.index_text for c in bundle.vector_chunks])

        norm_vecs = _normalize_vectors(vectors)
        dim = int(norm_vecs.shape[1])

        # 确保目标集合就绪并执行文档级幂等清理
        store = self.vector_store
        if not store.has_collection(self.collection_name):
            store.create_collection(name=self.collection_name, dimension=dim, metric="cosine")
        else:
            store.delete(doc_id=doc.doc_id, collection=self.collection_name)

        self._docstore_delete_document(doc.doc_id)

        records = [
            _chunk_to_vector_record(chunk, norm_vecs[idx])
            for idx, chunk in enumerate(bundle.vector_chunks)
        ]
        vec_written = int(store.upsert(records, collection=self.collection_name))
        parent_written = self._docstore_upsert_parents(bundle.docstore_parents)
        vis_written = self._docstore_upsert_vision_assets(doc.doc_id, bundle.vision_assets)
        self._docstore_record_document(
            doc_id=doc.doc_id,
            source_name=doc.source_name,
            doc_type=doc.doc_type,
            strategy=eff_strategy,
            backend=self.backend_name,
            vector_count=vec_written,
            parent_count=parent_written,
            vision_asset_count=vis_written,
            labels=doc.labels,
        )

        pdf_cov = sum(1 for c in bundle.vector_chunks if c.metadata.pdf_source_map)
        md_cov = sum(1 for c in bundle.vector_chunks if c.metadata.md_source_map)
        routing_decisions = dict(getattr(chunker, "last_stats", {}).get("routing_decisions", {}))
        return {
            "doc_id": doc.doc_id,
            "source_name": doc.source_name,
            "doc_type": doc.doc_type,
            "strategy": eff_strategy,
            "backend": self.backend_name,
            "encoding_mode": encoding_mode,
            "vector_chunks": vec_written,
            "docstore_parents": parent_written,
            "vision_assets": vis_written,
            "skipped_noise_blocks": bundle.skipped_noise_blocks,
            "isolated_aux_chunks": bundle.isolated_aux_chunks,
            "pdf_bbox_chunks": pdf_cov,
            "md_line_chunks": md_cov,
            "routing_decisions": routing_decisions,
            "total_vectors_in_store": self._safe_vector_count(),
            "validation": bundle.validation.model_dump(),
            "labels": doc.labels,
        }

    def ingest_directory(
        self,
        dir_path: str | Path,
        strategy: str = "ir_rechunk",
        strategy_kwargs: dict[str, Any] | None = None,
        labels: dict[str, str] | None = None,
        strict_gate: bool = False,
        recursive: bool = True,
        recipe: ChunkingRecipe | str | Path | None = None,
        auto_profile: bool = False,
        use_llm_profiler: bool = False,
    ) -> list[dict[str, Any]]:
        """批量扫描目录内同构 .md 治理资产（自动配对 .content_list.json 并忽略 macOS ._* 文件）逐篇幂等入库。"""
        root = Path(dir_path)
        if not root.is_dir():
            raise NotADirectoryError(f"输入目录不存在: {root}")
        iterator = root.rglob("*.md") if recursive else root.glob("*.md")
        md_files = sorted(
            p for p in iterator if p.is_file() and not p.name.startswith("._") and p.name.lower() != "readme.md"
        )
        receipts: list[dict[str, Any]] = []
        for fp in md_files:
            receipts.append(
                self.ingest_document(
                    doc_or_path=fp,
                    strategy=strategy,
                    strategy_kwargs=strategy_kwargs,
                    labels=labels,
                    strict_gate=strict_gate,
                    recipe=recipe,
                    auto_profile=auto_profile,
                    use_llm_profiler=use_llm_profiler,
                )
            )
        return receipts

    def search(
        self,
        query: str,
        top_k: int = 5,
        exclude_roles: tuple[str, ...] = ("reference", "toc"),
        labels_filter: dict[str, str] | None = None,
        doc_id_filter: str | None = None,
        resolve_parent: bool = True,
    ) -> list[SearchHit]:
        """端到端持久化检索：排除参考文献/目录噪音、触发 Small-to-Big 父块回查并输出双向溯源坐标。"""
        store = self.vector_store
        total_cnt = self._safe_vector_count()
        if total_cnt <= 0:
            return []

        q_vec = _normalize_vectors(self.get_embed_fn()([query]))[0]
        has_filters = bool(exclude_roles or labels_filter or doc_id_filter)
        fetch_k = min(total_cnt, max(top_k * 6, top_k + 40) if has_filters else top_k)
        fetch_k = max(1, fetch_k)

        raw_hits = store.search(query_vector=q_vec, top_k=fetch_k, collection=self.collection_name)
        filtered: list[tuple[float, dict[str, Any]]] = []
        for hit in raw_hits:
            rec = _decode_vector_hit(hit)
            if _passes_filters(
                rec,
                exclude_roles=exclude_roles,
                labels_filter=labels_filter,
                doc_id_filter=doc_id_filter,
            ):
                filtered.append((float(hit.score), rec))
                if len(filtered) >= top_k:
                    break

        # 若过采样窗口过滤后不足 top_k 且库内仍有更多候选，则全量扩大召回确保不漏结果
        if has_filters and len(filtered) < top_k and fetch_k < total_cnt:
            raw_hits_all = store.search(query_vector=q_vec, top_k=total_cnt, collection=self.collection_name)
            filtered = []
            for hit in raw_hits_all:
                rec = _decode_vector_hit(hit)
                if _passes_filters(
                    rec,
                    exclude_roles=exclude_roles,
                    labels_filter=labels_filter,
                    doc_id_filter=doc_id_filter,
                ):
                    filtered.append((float(hit.score), rec))
                    if len(filtered) >= top_k:
                        break

        results: list[SearchHit] = []
        for rank_idx, (score, rec) in enumerate(filtered, start=1):
            parent_id = rec.get("parent_id")
            resolved_from_docstore = False
            gen_text = rec.get("window_context") or rec.get("display_text") or rec.get("index_text") or ""
            md_map = rec.get("md_source_map")
            pdf_map = list(rec.get("pdf_source_map") or [])
            assets = list(rec.get("asset_uris") or [])

            if resolve_parent and parent_id:
                parent_chunk = self._docstore_get_parent(parent_id)
                if parent_chunk is not None:
                    gen_text = parent_chunk.display_text
                    resolved_from_docstore = True
                    if not md_map and parent_chunk.metadata.md_source_map:
                        md_map = parent_chunk.metadata.md_source_map
                    if not pdf_map and parent_chunk.metadata.pdf_source_map:
                        pdf_map = parent_chunk.metadata.pdf_source_map
                    if not assets and parent_chunk.metadata.asset_uris:
                        assets = parent_chunk.metadata.asset_uris

            results.append(
                SearchHit(
                    rank=rank_idx,
                    chunk_id=rec["chunk_id"],
                    score=round(float(score), 4),
                    doc_id=rec["doc_id"],
                    source_name=rec["source_name"],
                    strategy=rec["strategy"],
                    chunk_role=rec["chunk_role"],
                    section_path=rec["section_path"],
                    page_num=rec["page_num"],
                    page_nums=rec["page_nums"],
                    md_source_map=md_map,
                    pdf_source_map=pdf_map,
                    asset_uris=assets,
                    labels=rec["labels"],
                    parent_id=parent_id,
                    resolved_from_docstore=resolved_from_docstore,
                    matched_text=rec["index_text"],
                    display_text=rec["display_text"],
                    generation_text=gen_text,
                )
            )
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        """返回当前持久化知识库中的全部已入库文档台账摘要。"""
        if hasattr(self.doc_store, "list_documents"):
            return list(self.doc_store.list_documents())
        return []

    def close(self) -> None:
        """安全释放已初始化的底层向量库与 DocStore 句柄。"""
        if self._vector_store is not None and hasattr(self._vector_store, "close"):
            self._vector_store.close()
        if self._doc_store is not None and hasattr(self._doc_store, "close"):
            self._doc_store.close()
