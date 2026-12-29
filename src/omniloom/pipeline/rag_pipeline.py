"""OmniLoom 端到端全栈 RAG 编排管线（融合五大核心子 SDK）。

一键打通生产级全链路：
  原始异构文档（PDF/DOCX/PPTX/XLSX/HTML/XML/MD/CSV/TXT/Image 等 16+ 格式）
    → omniloom.governance 全格式知识治理（同构 Markdown + content_list.json + vision_index.json）
    → omniloom.chunking 三层多模态自动画像/切分 + 8 项质量门禁
    → omniloom.models 硅基流动 Embedding 向量化（支持 MRL 弹性降维）
    → omniloom.stores 七大异构向量库任选持久化入库（FAISS/Qdrant/Milvus/Chroma/LanceDB/Redis/NumPy）+ SQLiteDocStore
    → 统一标量预过滤检索 + 硅基流动 Reranker 交叉精排 + OpenAI 兼容 LLM 溯源问答
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omniloom.chunking.ingestion import IngestionPipeline
from omniloom.chunking.registry import DEFAULT_REGISTRY
from omniloom.chunking.schema import ChunkingRecipe, SearchHit
from omniloom.contracts import ChatResponse, ModelClientProtocol, VectorStoreProtocol
from omniloom.governance.models import GovernanceConfig, ParsedDocumentResult
from omniloom.governance.pipeline import KnowledgeGovernancePipeline


@dataclass
class PipelineIngestResult:
    """单次端到端“治理 → 切分 → 入库”综合统计结果。"""

    source_path: str
    governed_md_path: str | None = None
    governance_status: str = "ok"
    detected_format: str = ""
    chunk_strategy: str = ""
    total_chunks: int = 0
    indexed_vectors: int = 0
    parent_chunks: int = 0
    vision_assets: int = 0
    validation_passed: bool = True
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGAnswer:
    """带完整页码、章节与 PDF 坐标溯源的端到端 RAG 问答交付对象。"""

    question: str
    answer: str
    hits: list[SearchHit] = field(default_factory=list)
    model: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    reranked: bool = False
    crag_state: str | None = None
    refused: bool = False
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)


def _filter_strategy_kwargs(strategy: str, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    """仅保留目标切分策略 `__init__` 明确接受的参数，避免跨策略传参报 TypeError。"""
    if not candidate_kwargs:
        return {}
    try:
        cls = DEFAULT_REGISTRY.get(strategy)
    except Exception:
        return dict(candidate_kwargs)
    sig = inspect.signature(cls.__init__)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return dict(candidate_kwargs)
    allowed = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in candidate_kwargs.items() if k in allowed}


class OmniLoomPipeline:
    """OmniLoom 端到端全栈知识库门面：5 行代码打通治理、切分、多库入库、检索与问答。"""

    def __init__(
        self,
        workspace_dir: str | Path,
        *,
        vector_engine: str = "qdrant",
        collection_name: str = "omniloom_kb",
        metric: str = "cosine",
        env_file: str | Path | None = None,
        model_client: ModelClientProtocol | None = None,
        vector_store: VectorStoreProtocol | None = None,
        embed_fn: Callable[[list[str]], Any] | None = None,
        llm_fn: Callable[[str, str], str] | None = None,
        governance_config: GovernanceConfig | None = None,
        enable_cloud_pdf_first: bool = False,
        enable_vlm: bool = False,
        enable_llm_postprocess: bool = False,
        export_vision_index: bool = False,
        strict_validation: bool = False,
        store_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).expanduser().resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.governed_dir = self.workspace_dir / "governed_assets"
        self.kb_dir = self.workspace_dir / "kb_store"
        self.governed_dir.mkdir(parents=True, exist_ok=True)
        self.kb_dir.mkdir(parents=True, exist_ok=True)

        self.vector_engine = vector_engine
        self.collection_name = collection_name
        self.metric = metric
        self.env_file = env_file
        self._model_client = model_client
        self._embed_fn = embed_fn
        self._llm_fn = llm_fn
        self._strict_validation = strict_validation
        self._store_kwargs = dict(store_kwargs or {})

        # 1. 初始化知识治理引擎（离线场景零密钥可用；开启云端能力时复用统一 OmniModelClient）
        self.governance_config = governance_config or GovernanceConfig(
            output_dir=self.governed_dir,
            enable_cloud_pdf_first=enable_cloud_pdf_first,
            enable_vlm=enable_vlm,
            enable_llm_postprocess=enable_llm_postprocess,
            export_vision_index=export_vision_index,
            env_file=Path(env_file) if env_file else None,
        )
        self.governance_config.output_dir = self.governed_dir
        self._governance = KnowledgeGovernancePipeline(
            config=self.governance_config,
            model_client=model_client,
        )

        # 2. 初始化切分与多后端入库引擎（共享同一模型客户端与持久化向量库）
        self._ingestion = IngestionPipeline(
            backend=vector_engine,
            db_dir=self.kb_dir,
            collection_name=collection_name,
            vector_store=vector_store,
            model_client=model_client,
            embed_fn=embed_fn,
            llm_fn=llm_fn,
            env_file=env_file,
            **self._store_kwargs,
        )

    def _ensure_model_client(self) -> ModelClientProtocol:
        """懒加载统一 OmniModelClient（供精排与 RAG 问答使用）。"""
        if self._model_client is None:
            from omniloom.models import OmniModelClient

            self._model_client = OmniModelClient(env_file=self.env_file)
        return self._model_client

    def _resolve_governed_md(self, output_md_path: str | Path) -> Path:
        """将治理管线返回的相对或绝对 Markdown 路径统一解析为绝对路径。"""
        p = Path(output_md_path)
        return p if p.is_absolute() else (self.governed_dir / p).resolve()

    @property
    def governance(self) -> KnowledgeGovernancePipeline:
        """暴露底层知识治理管线实例以支持高级定制。"""
        return self._governance

    @property
    def ingestion(self) -> IngestionPipeline:
        """暴露底层切分与入库编排引擎实例。"""
        return self._ingestion

    def govern_file(self, file_path: str | Path, **kwargs: Any) -> ParsedDocumentResult:
        """仅执行单文件全格式知识治理，产出同构 Markdown 与 content_list.json。"""
        return self._governance.govern_file(file_path, output_dir=self.governed_dir, **kwargs)

    def _build_ingest_result(
        self,
        *,
        source_path: str,
        md_target: Path,
        gov_status: str,
        detected_fmt: str,
        default_strategy: str,
        ing_summary: dict[str, Any],
    ) -> PipelineIngestResult:
        val_obj = ing_summary.get("validation")
        if isinstance(val_obj, dict):
            val_passed = bool(val_obj.get("passed", True))
        else:
            val_passed = bool(ing_summary.get("validation_passed", True))
        vec_cnt = int(ing_summary.get("vector_chunks", 0))
        return PipelineIngestResult(
            source_path=source_path,
            governed_md_path=str(md_target),
            governance_status=gov_status,
            detected_format=detected_fmt,
            chunk_strategy=str(ing_summary.get("strategy", default_strategy)),
            total_chunks=vec_cnt,
            indexed_vectors=vec_cnt,
            parent_chunks=int(ing_summary.get("docstore_parents", 0)),
            vision_assets=int(ing_summary.get("vision_assets", 0)),
            validation_passed=val_passed,
            details=ing_summary,
        )

    def ingest_file(
        self,
        file_path: str | Path,
        *,
        strategy: str = "ir_rechunk",
        recipe: str | Path | ChunkingRecipe | None = None,
        auto_profile: bool = False,
        max_tokens: int = 380,
        reference_mode: str = "isolate",
        labels: dict[str, str] | None = None,
        skip_governance_if_md: bool = False,
        strategy_kwargs: dict[str, Any] | None = None,
        **govern_kwargs: Any,
    ) -> PipelineIngestResult:
        """端到端处理单个异构文件：知识治理 → 智能切分与 8 项门禁 → 向量化 → 持久化入库。"""
        src = Path(file_path).expanduser().resolve()
        if skip_governance_if_md and src.suffix.lower() in {".md", ".markdown"}:
            md_target = src
            gov_status = "skipped_markdown"
            detected_fmt = "md"
        else:
            gov_res = self._governance.govern_file(src, output_dir=self.governed_dir, **govern_kwargs)
            gov_status = gov_res.governance_status
            detected_fmt = gov_res.doc_type
            if gov_status != "ok" or not gov_res.output_md_path:
                return PipelineIngestResult(
                    source_path=str(src),
                    governed_md_path=None,
                    governance_status=gov_status,
                    detected_format=detected_fmt,
                    validation_passed=False,
                    details={"quality_issues": list(gov_res.quality_issues)},
                )
            md_target = self._resolve_governed_md(gov_res.output_md_path)

        merged_kw = {"max_tokens": max_tokens, "reference_mode": reference_mode}
        if strategy_kwargs:
            merged_kw.update(strategy_kwargs)
        eff_kw = _filter_strategy_kwargs(strategy, merged_kw) if (not auto_profile and recipe is None) else None

        ing_summary = self._ingestion.ingest_document(
            md_target,
            strategy=strategy,
            strategy_kwargs=eff_kw,
            labels=labels,
            strict_gate=self._strict_validation,
            recipe=recipe,
            auto_profile=auto_profile,
        )
        return self._build_ingest_result(
            source_path=str(src),
            md_target=md_target,
            gov_status=gov_status,
            detected_fmt=detected_fmt,
            default_strategy=strategy,
            ing_summary=ing_summary,
        )

    def ingest_directory(
        self,
        input_dir: str | Path,
        *,
        strategy: str = "ir_rechunk",
        recipe: str | Path | ChunkingRecipe | None = None,
        auto_profile: bool = True,
        max_tokens: int = 380,
        reference_mode: str = "isolate",
        labels: dict[str, str] | None = None,
        strategy_kwargs: dict[str, Any] | None = None,
        **govern_kwargs: Any,
    ) -> list[PipelineIngestResult]:
        """端到端批量治理并入库整个目录中的全部异构文档（含去重与质量门禁）。"""
        raw_root = Path(input_dir).expanduser().resolve()
        gov_summary = self._governance.govern_directory(
            raw_root,
            output_dir=self.governed_dir,
            **govern_kwargs,
        )
        merged_kw = {"max_tokens": max_tokens, "reference_mode": reference_mode}
        if strategy_kwargs:
            merged_kw.update(strategy_kwargs)
        eff_kw = _filter_strategy_kwargs(strategy, merged_kw) if (not auto_profile and recipe is None) else None

        outcomes: list[PipelineIngestResult] = []
        for rec in gov_summary.get("records", []):
            gov_status = str(rec.get("governance_status", "failed"))
            detected_fmt = str(rec.get("doc_type", ""))
            src_rel = str(rec.get("source_path", ""))
            src_full = str((raw_root / src_rel).resolve()) if src_rel else ""
            out_md_rel = str(rec.get("output_md_path", ""))

            if gov_status != "ok" or not out_md_rel:
                outcomes.append(
                    PipelineIngestResult(
                        source_path=src_full or src_rel,
                        governed_md_path=None,
                        governance_status=gov_status,
                        detected_format=detected_fmt,
                        validation_passed=gov_status in {"skipped_duplicate", "skipped_lock"},
                        details={"quality_issues": list(rec.get("quality_issues", []))},
                    )
                )
                continue

            md_target = self._resolve_governed_md(out_md_rel)
            ing_summary = self._ingestion.ingest_document(
                md_target,
                strategy=strategy,
                strategy_kwargs=eff_kw,
                labels=labels,
                strict_gate=self._strict_validation,
                recipe=recipe,
                auto_profile=auto_profile,
            )
            outcomes.append(
                self._build_ingest_result(
                    source_path=src_full or src_rel,
                    md_target=md_target,
                    gov_status=gov_status,
                    detected_fmt=detected_fmt,
                    default_strategy=strategy,
                    ing_summary=ing_summary,
                )
            )
        return outcomes

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, str] | None = None,
        doc_id: str | None = None,
        exclude_roles: Sequence[str] = ("reference", "toc"),
        rerank: bool = False,
        rerank_candidates: int = 15,
        rerank_instruction: str | None = None,
    ) -> list[SearchHit]:
        """语义检索 + 可选硅基流动指令感知 Reranker 交叉精排，自动回查父块并保留章节与页码溯源。"""
        fetch_k = max(top_k, rerank_candidates) if rerank else top_k
        hits = self._ingestion.search(
            query=query,
            top_k=fetch_k,
            exclude_roles=tuple(exclude_roles),
            labels_filter=filters,
            doc_id_filter=doc_id,
        )
        if not rerank or len(hits) <= 1:
            return hits[:top_k]

        client = self._ensure_model_client()
        docs = [h.generation_text or h.display_text for h in hits]
        ranked = client.rerank(
            query=query,
            documents=docs,
            top_n=min(top_k, len(docs)),
            return_documents=False,
            instruction=rerank_instruction,
        )
        reordered: list[SearchHit] = []
        for rank_idx, item in enumerate(ranked, start=1):
            hit = hits[int(item.index)]
            reordered.append(hit.model_copy(update={"rank": rank_idx, "score": float(item.score)}))
        return reordered

    def ask(
        self,
        question: str,
        *,
        top_k: int = 5,
        filters: dict[str, str] | None = None,
        doc_id: str | None = None,
        rerank: bool = False,
        rerank_instruction: str | None = None,
        use_crag_gate: bool = False,
        crag_high_threshold: float = 0.60,
        crag_low_threshold: float = 0.15,
        assemble_context: bool = False,
        max_context_tokens: int = 1200,
        mmr_lambda: float = 0.65,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
    ) -> RAGAnswer:
        """端到端检索增强问答：召回（可选指令精排 / CRAG 三态防幻觉门控 / ContextAssembler XML 组装）→ LLM 精准回答。"""
        hits = self.search(
            question,
            top_k=max(top_k, 10) if use_crag_gate else top_k,
            filters=filters,
            doc_id=doc_id,
            rerank=rerank and not use_crag_gate,
            rerank_instruction=rerank_instruction,
        )
        if not hits:
            return RAGAnswer(
                question=question,
                answer="知识库中未检索到与该问题相关的证据片段。",
                hits=[],
                reranked=rerank,
            )

        crag_state: str | None = None
        if use_crag_gate:
            from omniloom.retrieval.post_retrieval import CRAGConfidenceGate
            from omniloom.retrieval.schema import RetrievalDocument, RetrievalHit

            client = self._ensure_model_client()
            hit_map: dict[str, SearchHit] = {h.chunk_id: h for h in hits}
            ret_hits = [
                RetrievalHit(
                    document=RetrievalDocument(
                        chunk_id=h.chunk_id,
                        doc_id=h.doc_id or h.source_name,
                        text=h.generation_text or h.display_text,
                        clean_text=h.display_text,
                        section_path=h.section_path,
                    ),
                    score=float(h.score),
                    source="pipeline",
                    rank=idx,
                )
                for idx, h in enumerate(hits, 1)
            ]

            def _retry_search(rewritten_q: str, k: int) -> list[RetrievalHit]:
                new_hits = self.search(rewritten_q, top_k=k, filters=filters, doc_id=doc_id, rerank=False)
                out_list: list[RetrievalHit] = []
                for i, nh in enumerate(new_hits, 1):
                    hit_map[nh.chunk_id] = nh
                    out_list.append(
                        RetrievalHit(
                            document=RetrievalDocument(
                                chunk_id=nh.chunk_id,
                                doc_id=nh.doc_id or nh.source_name,
                                text=nh.generation_text or nh.display_text,
                                clean_text=nh.display_text,
                                section_path=nh.section_path,
                            ),
                            score=float(nh.score),
                            source="pipeline_retry",
                            rank=i,
                        )
                    )
                return out_list

            gate = CRAGConfidenceGate(client)
            decision = gate.evaluate(
                question,
                ret_hits,
                retriever_fn=_retry_search,
                high_threshold=crag_high_threshold,
                low_threshold=crag_low_threshold,
                top_k=top_k,
            )
            crag_state = decision.state
            if decision.refused:
                return RAGAnswer(
                    question=question,
                    answer="知识库中未检索到与该问题主体直接相关的可靠依据，已触发 CRAG 零幻觉安全拒答。",
                    hits=[],
                    reranked=True,
                    crag_state=decision.state,
                    refused=True,
                    latency_ms=decision.latency_ms,
                )
            hits = [
                hit_map[rh.chunk_id].model_copy(update={"rank": idx, "score": float(rh.score)})
                for idx, rh in enumerate(decision.hits[:top_k], 1)
                if rh.chunk_id in hit_map
            ]

        conflicts_detected: list[dict[str, Any]] = []
        if assemble_context:
            from omniloom.retrieval.post_retrieval import ContextAssembler
            from omniloom.retrieval.schema import RetrievalDocument, RetrievalHit

            ret_hits = [
                RetrievalHit(
                    document=RetrievalDocument(
                        chunk_id=h.chunk_id,
                        doc_id=h.source_name or h.doc_id,
                        text=h.generation_text or h.display_text,
                        clean_text=h.generation_text or h.display_text,
                        section_path=h.section_path,
                        department=str(h.labels.get("department", h.labels.get("dept", "general"))),
                        status=str(h.labels.get("status", "active")),
                        effective_date=str(h.labels.get("effective_date", "2025-07-01")),
                    ),
                    score=float(h.score),
                    source="pipeline",
                    rank=idx,
                )
                for idx, h in enumerate(hits, 1)
            ]
            asm = ContextAssembler(doc_embeddings=None, max_budget_tokens=max_context_tokens).assemble(
                ret_hits,
                min_score=0.0,
                mmr_lambda=mmr_lambda,
            )
            context_block = asm.context
            conflicts_detected = asm.conflicts_detected
            default_sys = (
                "你是一个严谨的企业知识库问答助手。请严格依据提供的 <evidence id=\"E#\"> XML 证据块回答问题，"
                "在关键结论后标注对应引用编号（如 [E1]）；若证据不足以回答，请明确说明，严禁编造。"
            )
        else:
            ctx_parts: list[str] = []
            for idx, h in enumerate(hits, start=1):
                page_tag = f" | Page {h.page_num}" if h.page_num else ""
                sec_tag = f" | {h.section_path}" if h.section_path else ""
                body = h.generation_text or h.display_text
                ctx_parts.append(f"[证据 {idx} · {h.source_name}{page_tag}{sec_tag}]\n{body}")
            context_block = "\n\n---\n\n".join(ctx_parts)
            default_sys = (
                "你是一个严谨的企业知识库问答助手。请严格依据提供的证据片段回答问题，"
                "在关键结论后标注证据编号（如 [证据 1]）；若证据不足以回答，请明确说明，严禁编造。"
            )

        sys_msg = system_prompt or default_sys
        user_msg = f"以下是检索到的参考证据：\n\n{context_block}\n\n请基于上述证据准确回答问题：{question}"

        if self._llm_fn is not None and self._model_client is None:
            text = self._llm_fn(sys_msg, user_msg)
            return RAGAnswer(
                question=question,
                answer=text,
                hits=hits,
                reranked=rerank or use_crag_gate,
                crag_state=crag_state,
                conflicts_detected=conflicts_detected,
            )

        client = self._ensure_model_client()
        resp: ChatResponse = client.chat(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        return RAGAnswer(
            question=question,
            answer=resp.content,
            hits=hits,
            model=resp.model,
            latency_ms=resp.latency_ms,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cache_hit_tokens=resp.cache_hit_tokens,
            reranked=rerank or use_crag_gate,
            crag_state=crag_state,
            conflicts_detected=conflicts_detected,
        )

    def vision_ask(
        self,
        question: str,
        *,
        vision_index_path: str | Path | None = None,
        top_k: int = 3,
        rerank: bool = True,
        use_gmm: bool = True,
    ) -> Any:
        """视觉原生多模态直连问答：自动发现治理导出的 `vision_index.json` → Qwen3-VL 检索/精排 → ViDoRAG GMM 选页 → VLM 跨页精读。"""
        from omniloom.retrieval.multimodal import AgenticVisualQA, VisualNativeRetriever, load_vision_index

        if vision_index_path is not None:
            index_files = [Path(vision_index_path).expanduser().resolve()]
        else:
            index_files = sorted(self.governed_dir.rglob("vision_index.json"))
        if not index_files:
            raise FileNotFoundError(
                f"未在工作空间 {self.governed_dir} 发现 vision_index.json；"
                "请在初始化 OmniLoomPipeline 时设置 export_vision_index=True 或显式传入 vision_index_path。"
            )

        pages = []
        for idx_file in index_files:
            pages.extend(load_vision_index(idx_file))

        client = self._ensure_model_client()
        v_retriever = VisualNativeRetriever(pages, model_client=client, cache_dir=self.kb_dir / "vision_cache")
        hits, gmm = v_retriever.search_pages(question, top_k=top_k, rerank=rerank, use_gmm=use_gmm)
        qa = AgenticVisualQA(client)
        res = qa.answer_pages(question, [h.page for h in hits])
        res.gmm_result = gmm
        return res

    def status(self) -> dict[str, Any]:
        """返回当前工作空间与向量库的综合状态台账。"""
        docs = self._ingestion.list_documents()
        total_vectors = 0
        try:
            if self._ingestion.vector_store.has_collection(self.collection_name):
                info = self._ingestion.vector_store.collection_info(self.collection_name)
                total_vectors = int(info.get("count", 0))
        except Exception:
            total_vectors = sum(int(d.get("vector_count", 0)) for d in docs)

        return {
            "workspace_dir": str(self.workspace_dir),
            "governed_dir": str(self.governed_dir),
            "kb_dir": str(self.kb_dir),
            "vector_engine": self.vector_engine,
            "collection_name": self.collection_name,
            "document_count": len(docs),
            "total_vectors": total_vectors,
            "documents": docs,
        }

    def close(self) -> None:
        """显式释放向量库与模型客户端连接池资源。"""
        self._ingestion.close()
        if self._model_client is not None and hasattr(self._model_client, "close"):
            self._model_client.close()

    def __enter__(self) -> OmniLoomPipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
