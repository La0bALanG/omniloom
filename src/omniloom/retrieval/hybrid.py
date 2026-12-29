"""多通道混合检索与 ApeRAG 风格自适应意图路由总控引擎（生产级实现）。

包含五大核心组件：
1. `DenseRetriever(BaseRetriever)`：双塔指令感知稠密向量检索，支持 SHA-256 原子磁盘向量缓存、可注入离线 `embed_fn` 与 `dimensions=512`；
2. `SummaryRetriever(BaseRetriever)`：ApeRAG 风格文档级摘要索引通道，加速宏观综述/架构全景检索，严格执行文档级 ACL 过滤；
3. `ColBERTLateInteractionRetriever(BaseRetriever)`：懒加载多子句 `MaxSim` 晚期交互通道，高精度捕捉局部跨句细粒度匹配；
4. `QdrantNativeHybridRetriever(BaseRetriever)`：基于 `qdrant-client` 的单次原生 `Prefetch(dense + sparse)` + `Fusion.RRF / Fusion.DBSF`
   + 服务端索引级硬 ACL Pre-Filter（未安装 `qdrant-client` 时严格抛出 `OptionalDependencyError("qdrant-client", "qdrant")`）；
5. `HybridRetrievalOrchestrator`：ApeRAG 风格自适应多通道检索总控，支持热注册任意 `BaseRetriever`（含未来视觉与图谱通道）、
   意图路由分类 `classify_intent`、四模式融合校准（`rrf/dbsf/zscore/minmax`）、批编码并发多查询 `retrieve_multi_query_parallel`、
   Self-Query 安全放宽 `retrieve_self_query` 与全栈自适应流水线 `retrieve_adaptive`。
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np

from omniloom.errors import OptionalDependencyError
from omniloom.retrieval.fusion import (
    apply_time_authority_governance,
    expand_parent_context,
    fuse_hit_lists,
    fuse_rrf,
    matches_filters,
    mmr_select,
)
from omniloom.retrieval.lexical import (
    EXACT_ID_PATTERN,
    BM25Retriever,
    ExactIDRetriever,
    RAGFlowTermWeighter,
    SparseLexicalRetriever,
)
from omniloom.retrieval.query_transform import QueryTransformer
from omniloom.retrieval.schema import (
    ACCESS_LEVEL_RANK,
    BaseRetriever,
    RetrievalDocument,
    RetrievalHit,
)
from omniloom.vectors.metrics import cosine_similarity, l2_normalize

# Qwen3-Embedding 默认非对称查询指令（仅在经由 model_client 编码查询时自动生效）
DEFAULT_QUERY_INSTRUCTION = "Given a technical enterprise query, retrieve relevant corporate documents."

# 自适应路由意图识别规则常量
_META_FILTER_HINTS: tuple[str, ...] = (
    "2024",
    "2023",
    "2022",
    "2021",
    "旧版",
    "老版",
    "已废止",
    "废止",
    "历史版本",
    "研发部",
    "财务部",
    "硬件部",
    "运维部",
    "法务部",
    "人事部",
)
_MACRO_SUMMARY_HINTS: tuple[str, ...] = (
    "总体",
    "概览",
    "汇总",
    "全貌",
    "核心架构",
    "主要包含哪些",
    "全景",
    "综述",
    "总结一下",
    "整体介绍",
)
_DEPARTMENT_RULE_MAP: dict[str, str] = {
    "财务部": "finance",
    "财务": "finance",
    "运维部": "ops",
    "运维": "ops",
    "硬件部": "hardware",
    "硬件": "hardware",
    "研发部": "rd",
    "研发": "rd",
    "高管": "executive",
}
_SAFE_FILTER_KEYS: frozenset[str] = frozenset({"max_access_level", "access_level", "access_level_rank"})


# ==============================================================================
# 公共向量编码与 SHA-256 原子磁盘缓存助手
# ==============================================================================
def _compute_embed_matrix(
    texts: Sequence[str],
    *,
    model_client: Any = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    dimensions: int | None = 512,
    batch_size: int = 16,
    model: str | None = None,
    instruction: str | None = None,
) -> np.ndarray:
    """统一编码入口：优先调用注入的离线 `embed_fn`，否则调用 `model_client.embed_texts`，并做 float64 L2 归一化。"""
    text_list = list(texts)
    if not text_list:
        dim = int(dimensions or 1)
        return np.empty((0, dim), dtype=np.float32)

    if embed_fn is not None:
        raw = np.asarray(embed_fn(text_list), dtype=np.float32)
    elif model_client is not None:
        kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "dimensions": dimensions,
            "normalize": True,
        }
        if model is not None:
            kwargs["model"] = model
        if instruction is not None:
            kwargs["instruction"] = instruction
        raw = np.asarray(model_client.embed_texts(text_list, **kwargs), dtype=np.float32)
    else:
        raise ValueError("向量编码需要提供 `embed_fn`（离线测试）或 `model_client`（OmniModelClient）。")

    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.shape[0] != len(text_list):
        raise ValueError(f"编码返回行数（{raw.shape[0]}）与输入文本数（{len(text_list)}）不一致")
    return l2_normalize(raw, dtype=np.float32)


def _embed_with_optional_cache(
    texts: Sequence[str],
    *,
    model_client: Any = None,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
    dimensions: int | None = 512,
    batch_size: int = 16,
    model: str | None = None,
    instruction: str | None = None,
    cache_dir: str | Path | None = None,
    cache_tag: str = "dense",
) -> np.ndarray:
    """基于 SHA-256 内容指纹的可选原子磁盘 `.npy` 向量缓存，避免重复实验或重启服务重复编码。"""
    text_list = list(texts)
    if not text_list:
        return _compute_embed_matrix(
            text_list,
            model_client=model_client,
            embed_fn=embed_fn,
            dimensions=dimensions,
            batch_size=batch_size,
            model=model,
            instruction=instruction,
        )

    cache_file: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        resolved_model = model or getattr(getattr(model_client, "config", None), "embedding_model", "")
        header = f"tag={cache_tag}|dim={dimensions}|model={resolved_model}|inst={instruction or ''}|n={len(text_list)}"
        digest = hashlib.sha256(
            (header + "\n<<<SEP>>>\n" + "\n<<<SEP>>>\n".join(text_list)).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = cdir / f".embed_cache_{cache_tag}_{digest}.npy"
        if cache_file.is_file():
            try:
                cached = np.load(cache_file)
                if cached.ndim == 2 and cached.shape[0] == len(text_list):
                    return np.ascontiguousarray(cached, dtype=np.float32)
            except Exception:
                # 损坏缓存文件安全忽略并重新计算
                pass

    arr = _compute_embed_matrix(
        text_list,
        model_client=model_client,
        embed_fn=embed_fn,
        dimensions=dimensions,
        batch_size=batch_size,
        model=model,
        instruction=instruction,
    )

    if cache_file is not None:
        tmp_path = cache_file.parent / f".{cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "wb") as fp:
                np.save(fp, arr)
            os.replace(tmp_path, cache_file)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    return arr


# ==============================================================================
# 1. DenseRetriever：双塔指令感知稠密向量检索器（支持 SHA-256 缓存与离线 embed_fn）
# ==============================================================================
class DenseRetriever(BaseRetriever):
    """指令感知双塔稠密向量检索通道（支持 MRL `dimensions=512`、SHA-256 磁盘缓存与离线 `embed_fn` 注入）。"""

    channel_name: str = "dense"

    def __init__(
        self,
        documents: Sequence[RetrievalDocument],
        model_client: Any = None,
        *,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        dimensions: int | None = 512,
        batch_size: int = 16,
        query_instruction: str | None = DEFAULT_QUERY_INSTRUCTION,
        cache_dir: str | Path | None = None,
        cache_tag: str = "dense",
        model: str | None = None,
        channel_name: str | None = None,
    ) -> None:
        self.documents: list[RetrievalDocument] = list(documents)
        self.model_client = model_client
        self.embed_fn = embed_fn
        self.dimensions = dimensions
        self.batch_size = int(batch_size)
        self.query_instruction = query_instruction
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_tag = cache_tag
        self.model = model
        if channel_name:
            self.channel_name = channel_name

        self.chunk_ids: list[str] = [d.chunk_id for d in self.documents]
        self.dense_matrix: np.ndarray = _embed_with_optional_cache(
            [d.text for d in self.documents],
            model_client=self.model_client,
            embed_fn=self.embed_fn,
            dimensions=self.dimensions,
            batch_size=self.batch_size,
            model=self.model,
            instruction=None,
            cache_dir=self.cache_dir,
            cache_tag=self.cache_tag,
        )
        self.doc_embeddings: dict[str, np.ndarray] = {
            cid: self.dense_matrix[i]
            for i, cid in enumerate(self.chunk_ids)
        }

    @property
    def vector_dim(self) -> int:
        """返回当前底库稠密向量的实际维度。"""
        if self.dense_matrix.ndim == 2 and self.dense_matrix.shape[1] > 0:
            return int(self.dense_matrix.shape[1])
        return int(self.dimensions or 512)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """批量编码多条查询向量（1 次 API 往返服务 Multi-Query 并发加速）。"""
        return _compute_embed_matrix(
            list(queries),
            model_client=self.model_client,
            embed_fn=self.embed_fn,
            dimensions=self.dimensions,
            batch_size=self.batch_size,
            model=self.model,
            instruction=self.query_instruction if self.embed_fn is None else None,
        )

    def encode_query(self, query: str) -> np.ndarray:
        """将单条查询编码为单位归一化稠密向量。"""
        return self.encode_queries([query])[0]

    def score_all(
        self,
        query: str,
        *,
        query_vec: np.ndarray | None = None,
    ) -> dict[str, float]:
        """计算查询与全库文档切片的余弦相似度得分字典。"""
        if not self.documents:
            return {}
        qvec = (
            l2_normalize(np.asarray(query_vec, dtype=np.float32), dtype=np.float32)
            if query_vec is not None
            else self.encode_query(query)
        )
        sims = cosine_similarity(qvec, self.dense_matrix, assume_normalized=True)
        return {cid: float(sc) for cid, sc in zip(self.chunk_ids, sims.tolist(), strict=False)}

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        query_vec: np.ndarray | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        if not self.documents or top_k <= 0:
            return []
        score_map = self.score_all(query, query_vec=query_vec)
        matched = [
            (doc, score_map[doc.chunk_id])
            for doc in self.documents
            if matches_filters(doc, filters)
        ]
        matched.sort(key=lambda pair: pair[1], reverse=True)
        return [
            RetrievalHit(document=doc, score=float(sc), source=self.channel_name, rank=idx)
            for idx, (doc, sc) in enumerate(matched[:top_k], start=1)
        ]


# ==============================================================================
# 2. SummaryRetriever：ApeRAG 风格文档级摘要索引通道（加速宏观综述题）
# ==============================================================================
class SummaryRetriever(BaseRetriever):
    """ApeRAG 风格文档级摘要索引通道：按文档聚合全貌摘要并向量化，专攻宏观概览与跨章节全景查询。"""

    channel_name: str = "summary"

    def __init__(
        self,
        documents: Sequence[RetrievalDocument],
        model_client: Any = None,
        *,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        dimensions: int | None = 512,
        batch_size: int = 16,
        query_instruction: str | None = DEFAULT_QUERY_INSTRUCTION,
        cache_dir: str | Path | None = None,
        cache_tag: str = "summary",
        model: str | None = None,
        max_chunks_per_summary: int = 6,
        snippet_chars: int = 180,
        channel_name: str | None = None,
    ) -> None:
        self.documents: list[RetrievalDocument] = list(documents)
        self.model_client = model_client
        self.embed_fn = embed_fn
        self.dimensions = dimensions
        self.batch_size = int(batch_size)
        self.query_instruction = query_instruction
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_tag = cache_tag
        self.model = model
        self.max_chunks_per_summary = max(1, int(max_chunks_per_summary))
        self.snippet_chars = max(40, int(snippet_chars))
        if channel_name:
            self.channel_name = channel_name

        self._by_doc: dict[str, list[RetrievalDocument]] = {}
        for doc in self.documents:
            self._by_doc.setdefault(doc.doc_id, []).append(doc)

        self.doc_summaries: dict[str, str] = {}
        self.summary_doc_ids: list[str] = []
        summary_texts: list[str] = []

        for did, chunk_list in self._by_doc.items():
            head = chunk_list[0]
            # 优先使用文档自带的治理摘要；若未提供则按 ApeRAG 范式确定性聚合前 N 个切片核心内容
            explicit_summary = next((c.summary.strip() for c in chunk_list if c.summary and c.summary.strip()), "")
            if explicit_summary:
                body = explicit_summary
            else:
                pieces = [
                    c.clean_text.replace("\n", " ").strip()[: self.snippet_chars]
                    for c in chunk_list[: self.max_chunks_per_summary]
                    if c.clean_text.strip()
                ]
                body = " | ".join(pieces)

            summary_text = (
                f"文档[{did}] 部门={head.department} 年份={head.effective_year} "
                f"状态={head.status} 权威度={head.authority_score:.2f} | 全篇摘要：{body}"
            )
            self.doc_summaries[did] = summary_text
            self.summary_doc_ids.append(did)
            summary_texts.append(summary_text)

        self.summary_matrix: np.ndarray = _embed_with_optional_cache(
            summary_texts,
            model_client=self.model_client,
            embed_fn=self.embed_fn,
            dimensions=self.dimensions,
            batch_size=self.batch_size,
            model=self.model,
            instruction=None,
            cache_dir=self.cache_dir,
            cache_tag=self.cache_tag,
        )

    def _encode_query(self, query: str) -> np.ndarray:
        return _compute_embed_matrix(
            [query],
            model_client=self.model_client,
            embed_fn=self.embed_fn,
            dimensions=self.dimensions,
            batch_size=self.batch_size,
            model=self.model,
            instruction=self.query_instruction if self.embed_fn is None else None,
        )[0]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        query_vec: np.ndarray | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        if not self.summary_doc_ids or top_k <= 0:
            return []

        qvec = (
            l2_normalize(np.asarray(query_vec, dtype=np.float32), dtype=np.float32)
            if query_vec is not None
            else self._encode_query(query)
        )
        sims = cosine_similarity(qvec, self.summary_matrix, assume_normalized=True)
        doc_rank = sorted(
            zip(self.summary_doc_ids, sims.tolist(), strict=False),
            key=lambda pair: pair[1],
            reverse=True,
        )

        hits: list[RetrievalHit] = []
        for did, sc in doc_rank:
            # 严格校验文档下是否存在通过 ACL/元数据过滤的切片，杜绝摘要层越权泄露
            allowed_chunks = [c for c in self._by_doc[did] if matches_filters(c, filters)]
            if not allowed_chunks:
                continue
            base_doc = allowed_chunks[0]
            sum_text = self.doc_summaries[did]
            summary_doc = RetrievalDocument(
                chunk_id=f"{did}__summary",
                doc_id=base_doc.doc_id,
                text=sum_text,
                clean_text=sum_text,
                parent_id=f"{did}::summary",
                parent_text=sum_text,
                section_path=base_doc.section_path,
                department=base_doc.department,
                effective_date=base_doc.effective_date,
                effective_year=base_doc.effective_year,
                status=base_doc.status,
                access_level=base_doc.access_level,
                authority_score=base_doc.authority_score,
                summary=sum_text,
                metadata={**base_doc.metadata, "is_summary": True, "chunk_count": len(allowed_chunks)},
            )
            hits.append(
                RetrievalHit(
                    document=summary_doc,
                    score=float(sc),
                    source=self.channel_name,
                    rank=len(hits) + 1,
                    metadata={"is_summary": True},
                )
            )
            if len(hits) >= top_k:
                break
        return hits


# ==============================================================================
# 3. ColBERTLateInteractionRetriever：懒加载多子句 MaxSim 晚期交互通道
# ==============================================================================
class ColBERTLateInteractionRetriever(BaseRetriever):
    """ColBERT 风格子句级多向量 `MaxSim` 晚期交互检索器（严格懒加载，按需构建并支持磁盘缓存）。"""

    channel_name: str = "colbert_maxsim"

    def __init__(
        self,
        documents: Sequence[RetrievalDocument],
        model_client: Any = None,
        *,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        dimensions: int | None = 512,
        batch_size: int = 16,
        max_doc_clauses: int = 3,
        max_query_terms: int = 3,
        min_clause_chars: int = 10,
        cache_dir: str | Path | None = None,
        cache_tag: str = "colbert",
        model: str | None = None,
        channel_name: str | None = None,
    ) -> None:
        self.documents: list[RetrievalDocument] = list(documents)
        self.model_client = model_client
        self.embed_fn = embed_fn
        self.dimensions = dimensions
        self.batch_size = int(batch_size)
        self.max_doc_clauses = max(1, int(max_doc_clauses))
        self.max_query_terms = max(1, int(max_query_terms))
        self.min_clause_chars = max(1, int(min_clause_chars))
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_tag = cache_tag
        self.model = model
        if channel_name:
            self.channel_name = channel_name

        # 严格懒加载：未调用检索前不触发任何多子句向量编码
        self._doc_mats: list[np.ndarray] | None = None
        self._lock = threading.Lock()

    @property
    def is_indexed(self) -> bool:
        """返回文档侧多子句向量矩阵是否已构建完成。"""
        return self._doc_mats is not None

    def ensure_index(self) -> list[np.ndarray]:
        """线程安全地按需构建或加载文档侧子句级多向量矩阵。"""
        if self._doc_mats is not None:
            return self._doc_mats
        with self._lock:
            if self._doc_mats is not None:
                return self._doc_mats
            if not self.documents:
                self._doc_mats = []
                return self._doc_mats

            all_clauses: list[str] = []
            ranges: list[tuple[int, int]] = []
            for doc in self.documents:
                parts = [
                    p.strip()
                    for p in re.split(r"[。！？；\n.!?;]+", doc.text)
                    if len(p.strip()) >= self.min_clause_chars
                ]
                if not parts:
                    parts = [doc.text.strip() or doc.chunk_id]
                parts = parts[: self.max_doc_clauses]
                start = len(all_clauses)
                all_clauses.extend(parts)
                ranges.append((start, len(all_clauses)))

            flat = _embed_with_optional_cache(
                all_clauses,
                model_client=self.model_client,
                embed_fn=self.embed_fn,
                dimensions=self.dimensions,
                batch_size=self.batch_size,
                model=self.model,
                instruction=None,
                cache_dir=self.cache_dir,
                cache_tag=self.cache_tag,
            )
            self._doc_mats = [flat[s:e] for s, e in ranges]
            return self._doc_mats

    def encode_query_terms(self, query: str) -> np.ndarray:
        """将查询拆分为完整主句 + 若干核心长语义短语，单次批量编码为多查询向量矩阵 `(Q, D)`。"""
        sub_terms = [
            t.strip()
            for t in re.split(r"[，,、？?和与及\s]+", query or "")
            if len(t.strip()) >= 4
        ]
        terms = [query] + [t for t in sub_terms if t != query][: self.max_query_terms]
        return _compute_embed_matrix(
            terms,
            model_client=self.model_client,
            embed_fn=self.embed_fn,
            dimensions=self.dimensions,
            batch_size=self.batch_size,
            model=self.model,
            instruction=None,
        )

    def score_all(
        self,
        query: str,
        *,
        query_mat: np.ndarray | None = None,
    ) -> dict[str, float]:
        """在 float64 下执行精确 `MaxSim(Q, D) = mean_q max_m (q · d_m)` 晚期交互评分。"""
        if not self.documents:
            return {}
        doc_mats = self.ensure_index()
        q_raw = query_mat if query_mat is not None else self.encode_query_terms(query)
        q64 = l2_normalize(np.asarray(q_raw, dtype=np.float64), dtype=np.float64)
        if q64.ndim == 1:
            q64 = q64.reshape(1, -1)

        scores: dict[str, float] = {}
        for doc, d_mat in zip(self.documents, doc_mats, strict=False):
            d64 = np.asarray(d_mat, dtype=np.float64)
            if d64.ndim == 1:
                d64 = d64.reshape(1, -1)
            sim_mat = np.einsum("qd,md->qm", q64, d64)
            scores[doc.chunk_id] = float(np.mean(np.max(sim_mat, axis=1)))
        return scores

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        query_mat: np.ndarray | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        if not self.documents or top_k <= 0:
            return []
        score_map = self.score_all(query, query_mat=query_mat)
        matched = [
            (doc, score_map[doc.chunk_id])
            for doc in self.documents
            if matches_filters(doc, filters)
        ]
        matched.sort(key=lambda pair: pair[1], reverse=True)
        return [
            RetrievalHit(document=doc, score=float(sc), source=self.channel_name, rank=idx)
            for idx, (doc, sc) in enumerate(matched[:top_k], start=1)
        ]


# ==============================================================================
# 4. QdrantNativeHybridRetriever：单次原生 Prefetch(dense + sparse) + RRF/DBSF + 硬 ACL Pre-Filter
# ==============================================================================
def _import_qdrant() -> tuple[Any, Any]:
    """延迟导入 `qdrant-client`；未安装时严格抛出 `OptionalDependencyError('qdrant-client', 'qdrant')`。"""
    try:
        from qdrant_client import QdrantClient, models  # type: ignore[import-untyped]
    except ImportError as exc:
        raise OptionalDependencyError(
            "qdrant-client",
            "qdrant",
            feature="Qdrant 原生 Dense+Sparse 混合检索",
        ) from exc
    return QdrantClient, models


class QdrantNativeHybridRetriever(BaseRetriever):
    """Qdrant 原生混合检索通道：单次 `query_points` 完成 `Prefetch(dense + sparse)`、硬 ACL Pre-Filter 与 `Fusion.RRF/DBSF`。"""

    channel_name: str = "qdrant_native"

    def __init__(
        self,
        documents: Sequence[RetrievalDocument],
        model_client: Any = None,
        *,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        dense_retriever: DenseRetriever | None = None,
        sparse_retriever: SparseLexicalRetriever | None = None,
        term_weighter: RAGFlowTermWeighter | None = None,
        fusion_mode: Literal["rrf", "dbsf"] = "dbsf",
        dimensions: int | None = 512,
        location: str = ":memory:",
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str = "omniloom_hybrid",
        cache_dir: str | Path | None = None,
        client: Any = None,
        channel_name: str | None = None,
    ) -> None:
        QdrantClient, models = _import_qdrant()
        self._qdrant_models = models

        mode = (fusion_mode or "dbsf").strip().lower()
        if mode not in ("rrf", "dbsf"):
            raise ValueError(f"Qdrant fusion_mode 仅支持 'rrf' 或 'dbsf'，当前为 {fusion_mode!r}")

        self.documents: list[RetrievalDocument] = list(documents)
        self.id_to_doc: dict[str, RetrievalDocument] = {d.chunk_id: d for d in self.documents}
        self.fusion_mode: Literal["rrf", "dbsf"] = mode  # type: ignore[assignment]
        self.collection_name = collection_name
        if channel_name:
            self.channel_name = channel_name

        # 复用或构建稠密与稀疏编码器（复用可避免重复调 Embedding API）
        self.dense_retriever = dense_retriever or DenseRetriever(
            self.documents,
            model_client=model_client,
            embed_fn=embed_fn,
            dimensions=dimensions,
            cache_dir=cache_dir,
            cache_tag="qdrant_dense",
        )
        self.sparse_retriever = sparse_retriever or SparseLexicalRetriever(
            self.documents,
            term_weighter=term_weighter,
        )

        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key)
        else:
            self.client = QdrantClient(location=location)

        self._build_collection()

    def _build_collection(self) -> None:
        models = self._qdrant_models
        vec_dim = self.dense_retriever.vector_dim

        # 若集合已存在则安全重建，确保集合 Schema 与当前语料严格同步
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={"dense": models.VectorParams(size=vec_dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )
        if not self.documents:
            return

        points: list[Any] = []
        for idx, doc in enumerate(self.documents):
            s_indices, s_values = self.sparse_retriever.encode_document_sparse_vector(idx)
            payload: dict[str, Any] = {
                "chunk_id": doc.chunk_id,
                "doc_id": doc.doc_id,
                "department": doc.department,
                "effective_year": int(doc.effective_year),
                "effective_date": doc.effective_date,
                "status": doc.status,
                "access_level": doc.access_level,
                "access_level_rank": ACCESS_LEVEL_RANK.get(str(doc.access_level).lower(), 99),
                "authority_score": float(doc.authority_score),
            }
            for mk, mv in doc.metadata.items():
                if mk not in payload and isinstance(mv, (str, int, float, bool)):
                    payload[mk] = mv

            points.append(
                models.PointStruct(
                    id=idx,
                    vector={
                        "dense": self.dense_retriever.dense_matrix[idx].tolist(),
                        "sparse": models.SparseVector(indices=s_indices, values=s_values),
                    },
                    payload=payload,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)

    def _build_qdrant_filter(self, filters: dict[str, Any] | None) -> Any:
        """将统一过滤字典编译为 Qdrant 服务端原生 `models.Filter(must=...)` 硬前置过滤对象。"""
        if not filters:
            return None
        models = self._qdrant_models
        must_conds: list[Any] = []
        must_not_conds: list[Any] = []

        for key, val in filters.items():
            if val is None or val == "":
                continue

            # 分层 ACL 权限上限 -> 编译为原生整数字段 range(lte=allowed_rank) 硬过滤
            if key == "max_access_level":
                allowed_rank = ACCESS_LEVEL_RANK.get(str(val).strip().lower(), -1)
                must_conds.append(
                    models.FieldCondition(
                        key="access_level_rank",
                        range=models.Range(lte=allowed_rank),
                    )
                )
                continue

            if key.endswith(("_gte", "_lte", "_gt", "_lt")):
                base_field, op = key.rsplit("_", 1)
                must_conds.append(
                    models.FieldCondition(key=base_field, range=models.Range(**{op: val}))
                )
                continue

            if key.startswith("min_") and key != "min_score":
                must_conds.append(
                    models.FieldCondition(key=key[4:], range=models.Range(gte=val))
                )
                continue

            if key.startswith("max_") and key != "max_access_level":
                must_conds.append(
                    models.FieldCondition(key=key[4:], range=models.Range(lte=val))
                )
                continue

            if isinstance(val, dict):
                range_kwargs: dict[str, Any] = {}
                for raw_op, target in val.items():
                    if target is None:
                        continue
                    op = raw_op.lstrip("$").lower()
                    if op in ("gt", "gte", "lt", "lte"):
                        range_kwargs[op] = target
                    elif op == "eq":
                        must_conds.append(
                            models.FieldCondition(key=key, match=models.MatchValue(value=target))
                        )
                    elif op == "ne":
                        must_not_conds.append(
                            models.FieldCondition(key=key, match=models.MatchValue(value=target))
                        )
                    elif op == "in":
                        items = list(target) if isinstance(target, (list, tuple, set)) else [target]
                        must_conds.append(
                            models.FieldCondition(key=key, match=models.MatchAny(any=items))
                        )
                    elif op == "not_in":
                        items = list(target) if isinstance(target, (list, tuple, set)) else [target]
                        must_not_conds.append(
                            models.FieldCondition(key=key, match=models.MatchAny(any=items))
                        )
                if range_kwargs:
                    must_conds.append(
                        models.FieldCondition(key=key, range=models.Range(**range_kwargs))
                    )
                continue

            if isinstance(val, (list, tuple, set, frozenset)):
                must_conds.append(
                    models.FieldCondition(key=key, match=models.MatchAny(any=list(val)))
                )
                continue

            must_conds.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=val))
            )

        if not must_conds and not must_not_conds:
            return None
        return models.Filter(
            must=must_conds or None,
            must_not=must_not_conds or None,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        fusion_mode: Literal["rrf", "dbsf"] | None = None,
        query_vec: np.ndarray | None = None,
        prefetch_limit: int | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        if not self.documents or top_k <= 0:
            return []

        models = self._qdrant_models
        mode = (fusion_mode or self.fusion_mode).strip().lower()
        fusion_enum = models.Fusion.DBSF if mode == "dbsf" else models.Fusion.RRF

        qvec = (
            l2_normalize(np.asarray(query_vec, dtype=np.float32), dtype=np.float32)
            if query_vec is not None
            else self.dense_retriever.encode_query(query)
        )
        s_indices, s_values = self.sparse_retriever.encode_sparse_vector(query, is_query=True)
        q_filter = self._build_qdrant_filter(filters)
        pf_limit = int(prefetch_limit or max(25, top_k * 4))

        prefetches: list[Any] = [
            models.Prefetch(
                query=qvec.tolist(),
                using="dense",
                limit=pf_limit,
                filter=q_filter,
            )
        ]
        if s_indices:
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(indices=s_indices, values=s_values),
                    using="sparse",
                    limit=pf_limit,
                    filter=q_filter,
                )
            )

        resp = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=fusion_enum),
            limit=top_k,
            with_payload=True,
        )

        hits: list[RetrievalHit] = []
        for idx, pt in enumerate(resp.points, start=1):
            payload = pt.payload or {}
            cid = str(payload.get("chunk_id", ""))
            doc = self.id_to_doc.get(cid)
            if doc is None:
                continue
            hits.append(
                RetrievalHit(
                    document=doc,
                    score=float(pt.score),
                    source=f"{self.channel_name}_{mode}",
                    rank=idx,
                    metadata={"qdrant_fusion": mode},
                )
            )
        return hits


# ==============================================================================
# 5. HybridRetrievalOrchestrator：ApeRAG 风格自适应多通道检索总控
# ==============================================================================
class HybridRetrievalOrchestrator:
    """ApeRAG 风格可插拔多通道检索与自适应意图路由总控。

    支持：
    - 热注册任意实现了 `BaseRetriever` 协议的通道（文本稠密、BM25、稀疏、摘要、ColBERT、Qdrant 原生及未来视觉/图谱通道）；
    - 四种跨通道融合模式（`rrf` / `dbsf` / `zscore` / `minmax`）并发扇出；
    - `retrieve_multi_query_parallel`：批编码 + 并发扇出多子查询检索；
    - `retrieve_self_query`：Self-Query 自动结构化过滤 + 服务端硬 ACL 隔离 + 空召回分层放宽非安全字段；
    - `retrieve_adaptive`：意图分类 + 最优通道自动编排 + 时效权威治理 + MMR 多样性 + Parent-Child 上下文回溯。
    """

    def __init__(
        self,
        retrievers: Sequence[BaseRetriever] | dict[str, BaseRetriever] | None = None,
        *,
        query_transformer: QueryTransformer | None = None,
        doc_embeddings: dict[str, np.ndarray] | None = None,
        default_weights: dict[str, float] | None = None,
        default_fusion: str = "dbsf",
        max_workers: int = 4,
    ) -> None:
        self._retrievers: dict[str, BaseRetriever] = {}
        self._weights: dict[str, float] = dict(default_weights or {})
        self.query_transformer = query_transformer
        self.doc_embeddings: dict[str, np.ndarray] = dict(doc_embeddings or {})
        self.default_fusion = default_fusion
        self.max_workers = max(1, int(max_workers))

        if isinstance(retrievers, dict):
            for name, ret in retrievers.items():
                self.register_retriever(ret, name=name)
        elif retrievers is not None:
            for ret in retrievers:
                self.register_retriever(ret)

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[RetrievalDocument],
        model_client: Any = None,
        *,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        term_weighter: RAGFlowTermWeighter | None = None,
        dimensions: int | None = 512,
        cache_dir: str | Path | None = None,
        include_summary: bool = True,
        include_colbert: bool = False,
        include_qdrant: bool = False,
        enable_summary: bool | None = None,
        enable_colbert: bool | None = None,
        enable_qdrant: bool | None = None,
        fast_model: str | None = None,
    ) -> HybridRetrievalOrchestrator:
        """一站式便捷工厂：从文档切片集合直接装配全套多通道检索编排器。"""
        use_summary = include_summary if enable_summary is None else bool(enable_summary)
        use_colbert = include_colbert if enable_colbert is None else bool(enable_colbert)
        use_qdrant = include_qdrant if enable_qdrant is None else bool(enable_qdrant)

        tw = term_weighter or RAGFlowTermWeighter()
        qt = QueryTransformer(model_client=model_client, term_weighter=tw, fast_model=fast_model)
        orch = cls(query_transformer=qt)

        orch.register_retriever(ExactIDRetriever(documents), weight=0.0)
        orch.register_retriever(BM25Retriever(documents, mode="ragflow", term_weighter=tw), weight=0.30)
        sparse = SparseLexicalRetriever(documents, term_weighter=tw)
        orch.register_retriever(sparse, weight=0.20)

        dense: DenseRetriever | None = None
        if embed_fn is not None or model_client is not None:
            dense = DenseRetriever(
                documents,
                model_client=model_client,
                embed_fn=embed_fn,
                dimensions=dimensions,
                cache_dir=cache_dir,
            )
            orch.register_retriever(dense, weight=0.50)

            if use_summary:
                summary = SummaryRetriever(
                    documents,
                    model_client=model_client,
                    embed_fn=embed_fn,
                    dimensions=dimensions,
                    cache_dir=cache_dir,
                )
                orch.register_retriever(summary, weight=0.0)

            if use_colbert:
                colbert = ColBERTLateInteractionRetriever(
                    documents,
                    model_client=model_client,
                    embed_fn=embed_fn,
                    dimensions=dimensions,
                    cache_dir=cache_dir,
                )
                orch.register_retriever(colbert, weight=0.0)

            if use_qdrant:
                qdrant_ret = QdrantNativeHybridRetriever(
                    documents,
                    dense_retriever=dense,
                    sparse_retriever=sparse,
                )
                orch.register_retriever(qdrant_ret, weight=0.0)

        return orch

    @property
    def retrievers(self) -> dict[str, BaseRetriever]:
        """返回已注册检索通道映射视图。"""
        return self._retrievers

    def register_retriever(
        self,
        retriever: BaseRetriever,
        *,
        name: str | None = None,
        weight: float | None = None,
    ) -> None:
        """热注册任意实现了 `BaseRetriever` 协议的检索通道（支持文本、摘要、Qdrant、视觉与图谱通道）。"""
        key = (name or getattr(retriever, "channel_name", "") or type(retriever).__name__).strip()
        if not key:
            raise ValueError("注册的检索器必须具有非空通道名称。")
        self._retrievers[key] = retriever
        if weight is not None:
            self._weights[key] = float(weight)
        elif key not in self._weights:
            self._weights[key] = 1.0

        # 自动吸纳 Dense 通道的单位向量表，便于后续 MMR 多样性重选无缝使用
        if not self.doc_embeddings:
            emb_map = getattr(retriever, "doc_embeddings", None)
            if isinstance(emb_map, dict) and emb_map:
                self.doc_embeddings = dict(emb_map)

    def unregister_retriever(self, name: str) -> None:
        """注销已注册的检索通道。"""
        self._retrievers.pop(name, None)
        self._weights.pop(name, None)

    def list_retrievers(self) -> list[str]:
        """返回当前已注册的全部检索通道名称。"""
        return list(self._retrievers.keys())

    def get_retriever(self, name: str) -> BaseRetriever | None:
        """按通道名获取已注册的检索器实例。"""
        return self._retrievers.get(name)

    def _find_by_type_or_prefix(
        self,
        cls_type: type[BaseRetriever] | None = None,
        prefixes: tuple[str, ...] = (),
    ) -> list[tuple[str, BaseRetriever]]:
        """按类型或通道名前缀查找已注册通道。"""
        found: list[tuple[str, BaseRetriever]] = []
        for name, ret in self._retrievers.items():
            if cls_type is not None and isinstance(ret, cls_type):
                found.append((name, ret))
            elif prefixes and any(name.lower().startswith(p) for p in prefixes):
                found.append((name, ret))
        return found

    def classify_intent(self, query: str) -> str:
        """基于确定性规则对用户查询做零延迟实时意图分类，驱动自适应通道编排。

        返回四类标准路由意图：
        - `"filtered_metadata"`：显式年份、旧版/废止/历史或指定部门过滤意图；
        - `"macro_summary"`：总体/概览/全景/架构汇总意图；
        - `"exact_code"`：含精确型号/故障码/服务号/API 路由编码；
        - `"general_hybrid"`：默认语义、一线黑话与跨段复杂查询。
        """
        q = query or ""
        if any(hint in q for hint in _META_FILTER_HINTS):
            return "filtered_metadata"
        if any(hint in q for hint in _MACRO_SUMMARY_HINTS):
            return "macro_summary"
        if EXACT_ID_PATTERN.search(q):
            return "exact_code"
        return "general_hybrid"

    def _resolve_active_channels(
        self,
        channel_weights: dict[str, float] | None,
    ) -> list[tuple[str, BaseRetriever, float]]:
        """筛选出本次检索实际参与执行的 `(通道名, 检索器, 权重)` 列表。"""
        if channel_weights is not None:
            active = [
                (name, self._retrievers[name], float(w))
                for name, w in channel_weights.items()
                if name in self._retrievers and float(w) > 0.0
            ]
            if active:
                return active

        # 默认使用所有权重大于 0 的已注册通道；若全部为 0 则等权启用除辅助通道外的全部通道
        default_active = [
            (name, ret, float(self._weights.get(name, 1.0)))
            for name, ret in self._retrievers.items()
            if float(self._weights.get(name, 1.0)) > 0.0
        ]
        if default_active:
            return default_active
        return [(name, ret, 1.0) for name, ret in self._retrievers.items()]

    def _run_channel(
        self,
        retriever: BaseRetriever,
        query: str,
        *,
        top_k: int,
        filters: dict[str, Any] | None,
        query_vec: np.ndarray | None = None,
    ) -> list[RetrievalHit]:
        """调用单个检索通道，并在通道支持 `query_vec` 时安全透传预编码向量避免重复 API 调用。"""
        kwargs: dict[str, Any] = {}
        if query_vec is not None and isinstance(
            retriever, (DenseRetriever, SummaryRetriever, QdrantNativeHybridRetriever)
        ):
            kwargs["query_vec"] = query_vec
        return retriever.retrieve(query, top_k=top_k, filters=filters, **kwargs)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        channel_weights: dict[str, float] | None = None,
        fusion: str | None = None,
        rrf_k: int = 60,
        prefetch_k: int | None = None,
        filters: dict[str, Any] | None = None,
        query_vec: np.ndarray | None = None,
        use_governance: bool = False,
        governance_kwargs: dict[str, Any] | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.65,
        max_per_doc: int | None = None,
        expand_parent: bool = False,
        max_parents: int | None = None,
    ) -> list[RetrievalHit]:
        """并发扇出执行多个注册通道 -> 融合校准（`rrf/dbsf/zscore/minmax`）-> 可选治理/MMR/父段回溯。"""
        if top_k <= 0 or not self._retrievers:
            return []

        active = self._resolve_active_channels(channel_weights)
        if not active:
            return []

        fusion_mode = (fusion or self.default_fusion).strip().lower()
        pf_k = int(prefetch_k or max(20, top_k * 4))

        channel_results: list[tuple[list[RetrievalHit], float]] = []
        if len(active) == 1:
            _, ret, w = active[0]
            hits = self._run_channel(ret, query, top_k=pf_k, filters=filters, query_vec=query_vec)
            channel_results.append((hits, w))
        else:
            workers = min(self.max_workers, len(active))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    (
                        pool.submit(
                            self._run_channel,
                            ret,
                            query,
                            top_k=pf_k,
                            filters=filters,
                            query_vec=query_vec,
                        ),
                        w,
                    )
                    for _, ret, w in active
                ]
                for fut, w in futs:
                    channel_results.append((fut.result(), w))

        # 融合所有活跃通道（保留较宽候选池供治理与 MMR 重排）
        wide_k = max(top_k * 3, 15) if (use_governance or use_mmr or expand_parent) else top_k
        merged = fuse_hit_lists(channel_results, method=fusion_mode, rrf_k=rrf_k, top_k=wide_k)

        if use_governance and merged:
            merged = apply_time_authority_governance(
                merged,
                query,
                **(governance_kwargs or {}),
            )

        if use_mmr and merged:
            merged = mmr_select(
                merged,
                self.doc_embeddings,
                top_k=top_k,
                lambda_mult=mmr_lambda,
                max_per_doc=max_per_doc,
            )
        else:
            merged = merged[:top_k]

        if expand_parent and merged:
            merged = expand_parent_context(merged, max_parents=max_parents or top_k)

        return merged

    def retrieve_multi_query_parallel(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 5,
        channel_weights: dict[str, float] | None = None,
        fusion: str | None = None,
        merge_rrf_k: int = 30,
        filters: dict[str, Any] | None = None,
        use_governance: bool = True,
        governance_kwargs: dict[str, Any] | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.65,
        max_per_doc: int | None = None,
        expand_parent: bool = False,
    ) -> list[RetrievalHit]:
        """生产级 Multi-Query / Decomposition 并发检索：1 次批编码全部子查询 + 线程池并发扇出 + 跨查询 RRF 融合。"""
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries or top_k <= 0 or not self._retrievers:
            return []

        if len(clean_queries) == 1:
            return self.retrieve(
                clean_queries[0],
                top_k=top_k,
                channel_weights=channel_weights,
                fusion=fusion,
                filters=filters,
                use_governance=use_governance,
                governance_kwargs=governance_kwargs,
                use_mmr=use_mmr,
                mmr_lambda=mmr_lambda,
                max_per_doc=max_per_doc,
                expand_parent=expand_parent,
            )

        # 批编码加速：若存在支持 batch encode_queries 的 DenseRetriever，1 次往返编码全部子查询
        q_vecs: list[np.ndarray | None] = [None] * len(clean_queries)
        dense_channels = self._find_by_type_or_prefix(DenseRetriever, prefixes=("dense",))
        if dense_channels:
            dense_ret = dense_channels[0][1]
            encode_batch = getattr(dense_ret, "encode_queries", None)
            if callable(encode_batch):
                mat = np.asarray(encode_batch(clean_queries), dtype=np.float32)
                if mat.ndim == 2 and mat.shape[0] == len(clean_queries):
                    q_vecs = [mat[i] for i in range(len(clean_queries))]

        sub_top_k = max(10, top_k * 2)
        workers = min(self.max_workers, len(clean_queries))
        ranked_lists: list[tuple[list[RetrievalHit], float]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    self.retrieve,
                    sq,
                    top_k=sub_top_k,
                    channel_weights=channel_weights,
                    fusion=fusion,
                    filters=filters,
                    query_vec=q_vecs[idx],
                    use_governance=use_governance,
                    governance_kwargs=governance_kwargs,
                    use_mmr=False,
                    expand_parent=False,
                )
                for idx, sq in enumerate(clean_queries)
            ]
            for fut in futs:
                ranked_lists.append((fut.result(), 1.0))

        merged = fuse_rrf(ranked_lists, k=merge_rrf_k)
        if use_mmr and merged:
            merged = mmr_select(
                merged,
                self.doc_embeddings,
                top_k=top_k,
                lambda_mult=mmr_lambda,
                max_per_doc=max_per_doc,
            )
        else:
            merged = merged[:top_k]

        if expand_parent and merged:
            merged = expand_parent_context(merged, max_parents=top_k)
        return merged

    @staticmethod
    def _rule_parse_self_query(
        query: str,
        *,
        max_access_level: str | None = None,
        enforced_filters: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """未注入 LLM 时的轻量确定性规则 Self-Query 兜底解析器（同样强注入安全 ACL）。"""
        filters: dict[str, Any] = {}
        yr_match = re.search(r"(?<!\d)(20\d{2})(?!\d)", query)
        if yr_match:
            filters["effective_year"] = int(yr_match.group(1))
        if any(k in query for k in ("旧版", "老版", "废止", "已废止")):
            filters["status"] = "deprecated"
        elif any(k in query for k in ("现行", "新版", "最新正式")):
            filters["status"] = "active"
        for kw, dept in _DEPARTMENT_RULE_MAP.items():
            if kw in query:
                filters["department"] = dept
                break

        if enforced_filters:
            for k, v in enforced_filters.items():
                if v is not None and v != "":
                    filters[k] = v
        if max_access_level:
            filters["max_access_level"] = str(max_access_level).strip().lower()
        return query, filters

    def retrieve_self_query(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_access_level: str | None = None,
        enforced_filters: dict[str, Any] | None = None,
        fusion: str = "dbsf",
        expand_parent: bool = False,
    ) -> tuple[list[RetrievalHit], dict[str, Any]]:
        """Self-Query 结构化过滤检索：强注入服务端 ACL，空召回时仅安全放宽非安全字段重试。"""
        if self.query_transformer is not None and self.query_transformer.model_client is not None:
            tr = self.query_transformer.parse_self_query(
                query,
                max_access_level=max_access_level,
                enforced_filters=enforced_filters,
            )
            clean_q = tr.queries[0] if tr.queries else query
            filters = dict(tr.filters)
        else:
            clean_q, filters = self._rule_parse_self_query(
                query,
                max_access_level=max_access_level,
                enforced_filters=enforced_filters,
            )

        # 强保护键集合：ACL 权限与调用方强制约束在任何回退层级中绝不可被放宽
        locked_keys = set(_SAFE_FILTER_KEYS)
        if enforced_filters:
            locked_keys.update(enforced_filters.keys())

        qdrant_channels = self._find_by_type_or_prefix(QdrantNativeHybridRetriever)

        def _exec(active_filters: dict[str, Any]) -> list[RetrievalHit]:
            if qdrant_channels:
                q_ret = qdrant_channels[0][1]
                q_mode: Literal["rrf", "dbsf"] = "rrf" if fusion.lower() == "rrf" else "dbsf"
                return q_ret.retrieve(
                    clean_q,
                    top_k=top_k,
                    filters=active_filters or None,
                    fusion_mode=q_mode,
                )
            return self.retrieve(
                clean_q,
                top_k=top_k,
                fusion=fusion,
                filters=active_filters or None,
                use_governance=False,
                use_mmr=False,
                expand_parent=False,
            )

        applied_filters = dict(filters)
        hits = _exec(applied_filters)

        # 分层安全放宽机制（Step 1：先放宽容易误判的 department 等非安全字段，保留 ACL 与时空约束）
        if not hits and applied_filters:
            step1 = {
                k: v
                for k, v in applied_filters.items()
                if k in locked_keys or k in ("effective_year", "status")
            }
            if step1 != applied_filters:
                hits = _exec(step1)
                if hits:
                    applied_filters = step1

        # Step 2：若仍为空，仅保留安全底线字段（ACL + enforced_filters）再重试，绝不放宽安全边界
        if not hits and applied_filters:
            step2 = {k: v for k, v in applied_filters.items() if k in locked_keys}
            if step2 != applied_filters:
                hits = _exec(step2)
                applied_filters = step2

        if expand_parent and hits:
            hits = expand_parent_context(hits, max_parents=top_k)

        return hits, applied_filters

    def retrieve_adaptive(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        max_access_level: str | None = None,
        use_mmr: bool = True,
        mmr_lambda: float = 0.68,
        max_per_doc: int | None = 1,
        expand_parent: bool = True,
        reference_date: str | None = None,
        return_route: bool = False,
    ) -> list[RetrievalHit] | tuple[list[RetrievalHit], str]:
        """ApeRAG 风格自适应意图路由总控：按查询意图零浪费调度最优通道组合 + 治理 + MMR + 父段回溯。

        默认返回 `list[RetrievalHit]`（并在每条 `hit.metadata["adaptive_route"]` 中写入路由标签）；
        设置 `return_route=True` 时返回 `(hits, route_tag)` 二元组以兼容显式路由诊断调用。
        """
        hits, route_tag = self._retrieve_adaptive_impl(
            query,
            top_k=top_k,
            filters=filters,
            max_access_level=max_access_level,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            max_per_doc=max_per_doc,
            expand_parent=expand_parent,
            reference_date=reference_date,
        )
        for h in hits:
            h.metadata["adaptive_route"] = route_tag
        if return_route:
            return hits, route_tag
        return hits

    def _retrieve_adaptive_impl(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        max_access_level: str | None = None,
        use_mmr: bool = True,
        mmr_lambda: float = 0.68,
        max_per_doc: int | None = 1,
        expand_parent: bool = True,
        reference_date: str | None = None,
    ) -> tuple[list[RetrievalHit], str]:
        """自适应路由内部实现，返回 `(hits, route_tag)`。"""
        if top_k <= 0 or not self._retrievers:
            return [], "route:empty"

        # 合并外部过滤与服务端硬 ACL 限制
        base_filters: dict[str, Any] = dict(filters or {})
        if max_access_level:
            base_filters["max_access_level"] = str(max_access_level).strip().lower()

        gov_kwargs = {"reference_date": reference_date} if reference_date is not None else {}
        intent = self.classify_intent(query)

        # 路由 1：显式时空/旧版/部门过滤 -> Self-Query 前置过滤 + 可选父段回溯
        if intent == "filtered_metadata":
            hits, applied = self.retrieve_self_query(
                query,
                top_k=top_k,
                max_access_level=max_access_level,
                enforced_filters=base_filters or None,
                fusion="dbsf",
                expand_parent=expand_parent,
            )
            return hits, f"route:self_query_dbsf({applied})" + ("+parent" if expand_parent else "")

        # 路由 2：宏观概览/全景汇总 -> 优先调度 ApeRAG 摘要索引通道 + 时效权威治理
        if intent == "macro_summary":
            sum_channels = self._find_by_type_or_prefix(SummaryRetriever, prefixes=("summary",))
            if sum_channels:
                sum_name, sum_ret = sum_channels[0]
                sum_hits = sum_ret.retrieve(
                    query,
                    top_k=max(10, top_k * 2),
                    filters=base_filters or None,
                )
                governed = apply_time_authority_governance(
                    sum_hits,
                    query,
                    decay_weight=0.15,
                    authority_weight=0.15,
                    deprecated_penalty=0.45,
                    **gov_kwargs,
                )
                return governed[:top_k], f"route:summary_index({sum_name})+authority"

        # 路由 3：含精确编码/故障码/API 路径 -> 精确直查(0.40) + BM25(0.35) + Dense(0.25) + 时效权威 + 父段
        if intent == "exact_code":
            exact_weights: dict[str, float] = {}
            for name, ret in self._retrievers.items():
                if isinstance(ret, ExactIDRetriever) or name.startswith("exact"):
                    exact_weights[name] = 0.40
                elif isinstance(ret, BM25Retriever) or name.startswith("bm25"):
                    exact_weights[name] = 0.35
                elif isinstance(ret, DenseRetriever) or name.startswith("dense"):
                    exact_weights[name] = 0.25
                elif isinstance(ret, SparseLexicalRetriever) or name.startswith("sparse"):
                    exact_weights[name] = 0.15

            hits = self.retrieve(
                query,
                top_k=top_k,
                channel_weights=exact_weights or None,
                fusion="minmax",
                filters=base_filters or None,
                use_governance=True,
                governance_kwargs=gov_kwargs,
                use_mmr=False,
                expand_parent=expand_parent,
            )
            return hits, "route:exact_id+lexical+dense+authority" + ("+parent" if expand_parent else "")

        # 路由 4（默认）：复杂语义/一线黑话/跨段提问 -> 多通道 DBSF 校准 + 时效权威 + WeKnora MMR + 父段回溯
        hits = self.retrieve(
            query,
            top_k=top_k,
            fusion="dbsf",
            filters=base_filters or None,
            use_governance=True,
            governance_kwargs=gov_kwargs,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            max_per_doc=max_per_doc,
            expand_parent=expand_parent,
        )
        suffix = ("+mmr" if use_mmr else "") + ("+parent" if expand_parent else "")
        return hits, f"route:time_authority_dbsf{suffix}"


__all__ = [
    "DEFAULT_QUERY_INSTRUCTION",
    "DenseRetriever",
    "SummaryRetriever",
    "ColBERTLateInteractionRetriever",
    "QdrantNativeHybridRetriever",
    "HybridRetrievalOrchestrator",
]
