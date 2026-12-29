"""OmniLoom `omniloom.retrieval` 全栈高覆盖离线单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from omniloom.contracts import ChatResponse, RerankItem
from omniloom.retrieval import (
    AgenticVisualQA,
    BM25Retriever,
    ColBERTLateInteractionRetriever,
    ContextAssembler,
    ContextCompressor,
    CRAGConfidenceGate,
    DenseRetriever,
    GMMDynamicTopKSelector,
    HybridRetrievalOrchestrator,
    InstructionReranker,
    MuveraFDEEncoder,
    QdrantMultiVectorStore,
    QdrantNativeHybridRetriever,
    QueryTransformer,
    RAGFlowTermWeighter,
    ReasoningListwiseReranker,
    RetrievalDocument,
    RetrievalHit,
    SparseLexicalRetriever,
    SummaryRetriever,
    TokenPatchPooler,
    VisualNativeRetriever,
    VisualPageAsset,
    VisualPerceptionToolkit,
    apply_time_authority_governance,
    calc_qwen_vl_patch_tokens,
    colpali_maxsim_score,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_time_decay,
    expand_parent_context,
    fuse_rrf,
    fuse_score_dicts,
    long_context_reorder,
    matches_filters,
    merge_adjacent_chunks,
    mmr_select,
    normalize_dbsf,
    normalize_minmax,
    normalize_zscore_sigmoid,
    reciprocal_rank_fusion_ids,
    render_visual_grounding_heatmap,
    split_structure_aware_units,
)
from omniloom.retrieval.cli import main as retrieve_cli_main


def _deterministic_embed(texts: list[str], dim: int = 32) -> np.ndarray:
    """确定性轻量字符 n-gram 哈希向量（零外网离线测试专用）。"""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        s = txt.lower()
        for ch_idx in range(max(1, len(s))):
            gram = s[ch_idx : ch_idx + 2]
            slot = sum(ord(c) * (i + 17) for i, c in enumerate(gram)) % dim
            mat[row_idx, slot] += 1.0
        norm = float(np.linalg.norm(mat[row_idx]))
        if norm > 0:
            mat[row_idx] /= norm
    return mat


class _StubModelClient:
    """完整满足 `OmniModelClient` 接口的离线可控测试桩。"""

    def __init__(self) -> None:
        self.config = type("Cfg", (), {"llm_model": "mock-llm", "vlm_model": "mock-vlm"})()
        self.last_rerank_instruction: str | None = None
        self.chat_responses: list[str] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResponse:
        if self.chat_responses:
            content = self.chat_responses.pop(0)
        else:
            user_txt = str(messages[-1].get("content", ""))
            if "JSON" in user_txt or "json" in str(kwargs.get("response_format", "")):
                content = json.dumps({"ranking": [2, 1], "reason": "证据2符合现行条款"}, ensure_ascii=False)
            else:
                content = "改写查询1\n改写查询2"
        return ChatResponse(content=content, model="mock-vlm", latency_ms=12.0, prompt_tokens=64, completion_tokens=24)

    def chat_with_image(self, prompt: str, image: Any, **kwargs: Any) -> ChatResponse:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    def chat_with_images(self, prompt: str, images: Any, **kwargs: Any) -> ChatResponse:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        return _deterministic_embed(texts, dim=int(kwargs.get("dimensions") or 32))

    def embed_vl_texts(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        return _deterministic_embed(list(texts), dim=int(kwargs.get("dimensions") or 32))

    def embed_images(self, images: list[Any], **kwargs: Any) -> tuple[np.ndarray, list[int]]:
        dim = int(kwargs.get("dimensions") or 32)
        vecs = _deterministic_embed([str(im) for im in images], dim=dim)
        return vecs, [256 for _ in images]

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        instruction: str | None = None,
        **kwargs: Any,
    ) -> list[RerankItem]:
        self.last_rerank_instruction = instruction
        scored: list[RerankItem] = []
        for idx, doc in enumerate(documents):
            if "游艇" in query and "游艇" not in doc:
                sc = 0.01
            elif instruction and "2025" in instruction and "2025" in doc:
                sc = 0.99
            elif instruction and "2025" in instruction and "2024" in doc:
                sc = 0.01
            else:
                overlap = sum(1 for ch in set(query) if ch in doc and ch.strip())
                sc = min(0.98, overlap / max(len(set(query)), 1))
            scored.append(RerankItem(index=idx, score=sc, document=doc))
        scored.sort(key=lambda x: -x.score)
        return scored[:top_n]

    def rerank_images(self, query: str, images: list[Any], *, top_n: int | None = None, **kwargs: Any) -> list[RerankItem]:
        items = [RerankItem(index=i, score=max(0.05, 0.9 - 0.35 * i)) for i in range(len(images))]
        return items[: (top_n or len(items))]


def _sample_docs() -> list[RetrievalDocument]:
    return [
        RetrievalDocument(
            chunk_id="travel_2025__c01",
            doc_id="travel_2025",
            text="2025 现行差旅制度：一线城市普通员工住宿上限 720 元/晚，高铁严禁报销一等座，仅限二等座。",
            department="finance",
            effective_date="2025-07-01",
            effective_year=2025,
            status="active",
            access_level="public",
            authority_score=1.0,
            summary="2025 现行差旅住宿与高铁报销制度摘要。",
        ),
        RetrievalDocument(
            chunk_id="travel_2024__c01",
            doc_id="travel_2024",
            text="2024 已废止差旅制度：一线城市普通员工住宿上限 550 元/晚。",
            department="finance",
            effective_date="2024-01-01",
            effective_year=2024,
            status="deprecated",
            access_level="public",
            authority_score=0.72,
            summary="2024 历史差旅旧规摘要。",
        ),
        RetrievalDocument(
            chunk_id="thermal__c01",
            doc_id="thermal_manual",
            text="设备编号 ERR-4093 排障手册：机台温度超过 88℃ 触发降频保护，请先检查水冷回路压力。",
            parent_id="thermal_manual",
            parent_text="【完整排障手册】设备编号 ERR-4093 排障手册：机台温度超过 88℃ 触发降频保护，必须停机排查水冷泵并记录工单。",
            department="ops",
            effective_date="2025-09-15",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.92,
            summary="ERR-4093 机台温控降频保护排障指南。",
        ),
        RetrievalDocument(
            chunk_id="secret_salary__c01",
            doc_id="hr_secret",
            text="高管保密薪酬方案：年终奖池分配系数与核心研发股权激励。",
            department="hr",
            effective_date="2025-10-01",
            effective_year=2025,
            status="active",
            access_level="confidential",
            authority_score=0.95,
        ),
        RetrievalDocument(
            chunk_id="budget_dup1__c00",
            doc_id="budget_dup1",
            text="华东仓 Q3 物流加急费超支预警：年度预算 95 万元，Q3 实际支出 112 万元。",
            department="supply",
            effective_date="2025-10-10",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.80,
        ),
        RetrievalDocument(
            chunk_id="budget_dup2__c00",
            doc_id="budget_dup2",
            text="华东仓 Q3 物流加急费超支预警副本：年度预算 95 万元，Q3 实际支出 112 万元。",
            department="supply",
            effective_date="2025-10-11",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.80,
        ),
        RetrievalDocument(
            chunk_id="budget_rd2__c01",
            doc_id="budget_rd2",
            text="| 部门 | 项目 | 年度预算 | Q3实际支出 | 负责人 |\n| --- | --- | --- | --- | --- |\n| 研发二部 | GPU算力租赁 | 420万 | 388万 | 林致远 |",
            department="rd",
            effective_date="2025-10-12",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.90,
        ),
    ]


# ==============================================================================
# 混合检索单元测试：词权、融合抗尖峰、MMR、时效治理、QueryTransform、Qdrant & Orchestrator
# ==============================================================================
def test_ragflow_term_weighter_and_bm25_slang_recovery() -> None:
    docs = _sample_docs()
    tw = RAGFlowTermWeighter()
    bm25_rf = BM25Retriever(docs, mode="ragflow", term_weighter=tw)
    hits = bm25_rf.retrieve("机台掉频怎么处理", top_k=3)
    assert hits and hits[0].chunk_id == "thermal__c01"

    # ACL 硬过滤验证：public 用户严禁看到 confidential 文档
    pub_hits = bm25_rf.retrieve("高管保密薪酬", top_k=5, filters={"max_access_level": "public"})
    assert all(h.document.access_level == "public" for h in pub_hits)
    assert matches_filters(docs[0], {"max_access_level": "public", "effective_year": 2025})
    assert not matches_filters(docs[3], {"max_access_level": "public"})


def test_sparse_and_outlier_spike_fusion_immunity() -> None:
    docs = _sample_docs()
    sparse = SparseLexicalRetriever(docs)
    idxs, vals = sparse.encode_sparse_vector("ERR-4093 掉频 降频保护")
    assert len(idxs) == len(vals) and len(idxs) > 0 and all(v > 0 for v in vals)

    # 500.0 极端离群尖峰测试：背景散布在 [0.15, 0.55]，Min-Max 被脏片劫持，DBSF / Z-Score / RRF 全保住 norm
    bm25_scores = {"spam": 500.0, "norm": 10.0, **{f"bg_{i}": 1.0 for i in range(91)}}
    dense_scores = {"norm": 0.85, "spam": 0.25, **{f"bg_{i}": 0.15 + (i % 9) * 0.05 for i in range(91)}}

    mm_fused = fuse_score_dicts({"bm25": bm25_scores, "dense": dense_scores}, method="minmax")
    assert mm_fused["spam"] > mm_fused["norm"]  # 复现 Min-Max 被脏片劫持

    dbsf_fused = fuse_score_dicts({"bm25": bm25_scores, "dense": dense_scores}, method="dbsf")
    z_fused = fuse_score_dicts({"bm25": bm25_scores, "dense": dense_scores}, method="zscore")
    rrf_fused = fuse_score_dicts({"bm25": bm25_scores, "dense": dense_scores}, method="rrf")
    assert dbsf_fused["norm"] > dbsf_fused["spam"]
    assert z_fused["norm"] > z_fused["spam"]
    assert rrf_fused["norm"] > rrf_fused["spam"]

    # 直接验证单通道归一化工具函数
    assert normalize_minmax({"a": 10.0, "b": 0.0})["a"] == 1.0
    assert 0.0 <= normalize_dbsf(bm25_scores)["norm"] <= 1.0
    assert 0.0 < normalize_zscore_sigmoid(bm25_scores)["norm"] < 1.0


def test_mmr_time_authority_and_parent_expansion() -> None:
    docs = _sample_docs()
    embs = {d.chunk_id: _deterministic_embed([d.clean_text], dim=32)[0] for d in docs}
    dup_hits = [
        RetrievalHit(document=docs[4], score=0.96, source="hybrid"),
        RetrievalHit(document=docs[5], score=0.95, source="hybrid"),
        RetrievalHit(document=docs[6], score=0.78, source="hybrid"),
    ]
    selected = mmr_select(dup_hits, embs, top_k=2, lambda_mult=0.35)
    assert [h.chunk_id for h in selected] == ["budget_dup1__c00", "budget_rd2__c01"]

    # 时效+权威度治理：现行查询应让 2025 压倒 2024；历史追溯查询应保留 2024
    assert compute_time_decay("2025-11-15", reference_date="2025-11-15") == pytest.approx(1.0)
    ver_hits = [
        RetrievalHit(document=docs[1], score=0.95, source="hybrid"),  # 2024 old slightly higher raw rel
        RetrievalHit(document=docs[0], score=0.90, source="hybrid"),  # 2025 active
    ]
    cur_ranked = apply_time_authority_governance(ver_hits, "一线城市差旅住宿上限是多少", reference_date="2025-11-15")
    assert cur_ranked[0].chunk_id == "travel_2025__c01"
    hist_ranked = apply_time_authority_governance(ver_hits, "2024 旧版差旅住宿上限是多少", reference_date="2025-11-15")
    assert hist_ranked[0].chunk_id == "travel_2024__c01"

    # 父块回溯
    expanded = expand_parent_context([RetrievalHit(document=docs[2], score=0.9, source="bm25")])
    assert "完整排障手册" in expanded[0].document.text


def test_query_transformer_guards_and_orchestrator(tmp_path: Path) -> None:
    stub = _StubModelClient()
    qt = QueryTransformer(model_client=stub, term_weighter=RAGFlowTermWeighter())

    # 1. HyDE 遇到私域错误码自动触发防编造护栏
    hyde_res = qt.hyde("设备报错 ERR-4093 怎么排查？", guard_private_codes=True)
    assert hyde_res.guarded is True
    assert hyde_res.queries == ["设备报错 ERR-4093 怎么排查？"]

    # 2. Self-Query 自动踢掉模型可能吐出的提权字段，强制锁死服务端 ACL
    stub.chat_responses.append(json.dumps({"clean_query": "薪酬", "filters": {"access_level": "confidential", "department": "hr"}}))
    sq_res = qt.parse_self_query("查询高管薪酬", max_access_level="public")
    assert sq_res.filters["max_access_level"] == "public"
    assert "access_level" not in sq_res.filters or sq_res.filters["access_level"] == "public"

    # 3. HybridRetrievalOrchestrator（含 Dense SHA-256 缓存、Summary、ColBERT 与 Qdrant 原生混合）
    docs = _sample_docs()
    orch = HybridRetrievalOrchestrator.from_documents(
        docs,
        model_client=stub,
        embed_fn=lambda txts: _deterministic_embed(txts, dim=32),
        dimensions=32,
        enable_qdrant=True,
        enable_colbert=True,
        cache_dir=tmp_path / "emb_cache",
    )
    assert "dense" in orch.list_retrievers() and "qdrant_native" in orch.list_retrievers()
    hits = orch.retrieve_adaptive("ERR-4093 机台降频保护怎么处理", top_k=3)
    assert hits and hits[0].chunk_id == "thermal__c01"

    # 验证 Qdrant 原生 DBSF + ACL 硬过滤
    q_ret = orch.retrievers["qdrant_native"]
    assert isinstance(q_ret, QdrantNativeHybridRetriever)
    q_pub = q_ret.retrieve("高管保密薪酬", top_k=5, filters={"max_access_level": "public"}, fusion_mode="dbsf")
    assert all(h.document.access_level == "public" for h in q_pub)

    # 验证 RRF 函数与摘要/ColBERT 通道独立可用
    assert isinstance(orch.retrievers["summary"], SummaryRetriever)
    assert isinstance(orch.retrievers["colbert_maxsim"], ColBERTLateInteractionRetriever)
    assert isinstance(orch.retrievers["dense"], DenseRetriever)
    rrf_hits = fuse_rrf([(hits, 1.0), (hits, 0.5)])
    assert rrf_hits[0].chunk_id == hits[0].chunk_id


# ==============================================================================
# 后检索工程单元测试：指令精排、Listwise、CRAG、护表+否定守卫、Provence、ContextAssembler
# ==============================================================================
def test_post_retrieval_rerank_listwise_crag_and_metrics() -> None:
    docs = _sample_docs()
    stub = _StubModelClient()
    hits = [
        RetrievalHit(document=docs[1], score=0.9, source="hybrid"),  # 2024
        RetrievalHit(document=docs[0], score=0.8, source="hybrid"),  # 2025
    ]

    reranker = InstructionReranker(stub)
    ranked = reranker.rerank_hits("差旅住宿上限", hits, top_n=2, instruction="优先 2025 现行制度")
    assert ranked[0].chunk_id == "travel_2025__c01"
    assert stub.last_rerank_instruction == "优先 2025 现行制度"

    # Reasoning Listwise 正常重排 + 坏 JSON 自动安全回退
    lw = ReasoningListwiseReranker(stub)
    res_ok = lw.rerank("差旅标准", hits, top_n=2)
    assert not res_ok.fallback_used and res_ok.hits[0].chunk_id == "travel_2025__c01"
    stub.chat_responses.append("NOT_A_VALID_JSON!!!")
    res_fb = lw.rerank("差旅标准", hits, top_n=2)
    assert res_fb.fallback_used and [h.chunk_id for h in res_fb.hits] == ["travel_2024__c01", "travel_2025__c01"]

    # CRAG 域外无依据零幻觉拒答
    gate = CRAGConfidenceGate(stub)
    dec_ood = gate.evaluate("CEO 张三购买私人游艇的发票报销编号是多少？", hits)
    assert dec_ood.state == "incorrect" and dec_ood.refused is True

    # MRR / NDCG 精确核验
    assert compute_mrr_at_k(["b", "a", "c"], {"a"}, k=5) == pytest.approx(0.5)
    assert compute_ndcg_at_k(["a", "b"], {"a"}, k=5) == pytest.approx(1.0)
    assert long_context_reorder(["#1", "#2", "#3", "#4", "#5"]) == ["#1", "#3", "#5", "#4", "#2"]


def test_structure_protection_negation_guard_and_context_assembler() -> None:
    docs = _sample_docs()
    stub = _StubModelClient()

    # 1. Markdown 表格与围栏代码块原子保护
    mixed_md = (
        "前缀说明句一。\n"
        "| 部门 | 预算 |\n| --- | --- |\n| 研发二部 | 420万 |\n"
        "```python\nx = 1\ny = 2\n```\n"
        "末尾说明句二。"
    )
    units = split_structure_aware_units(mixed_md)
    atomic_blocks = [u for u, is_atomic in units if is_atomic]
    assert len(atomic_blocks) == 2
    assert "| 研发二部 | 420万 |" in atomic_blocks[0]
    assert "x = 1\ny = 2" in atomic_blocks[1]

    # 2. 否定守卫连带保留“未满 6 个月不适用”红线
    policy = (
        "公司高度重视自主知识产权与专利孵化。\n"
        "凡正式在编工程师获批国家核心发明专利可申领 6 万元专项奖金。\n"
        "但上述 6 万元专项奖金对入职未满 6 个月的新人一概不适用，严禁违规申领。\n"
        "人力资源部按季度归档奖励凭证并通报表扬。\n"
        "各部门应协助新人签署保密协议。"
    )
    comp = ContextCompressor(stub)
    safe_ctx = comp.extractive_compress(
        "刚入职两个月能否申领 6 万元专利奖金",
        [policy],
        keep_ratio=0.20,
        enable_negation_guard=True,
        protect_tables=False,
        embed_fn=lambda txts: _deterministic_embed(txts, dim=32),
    )
    assert "未满 6 个月" in safe_ctx
    merged = merge_adjacent_chunks([docs[0], docs[0]])
    assert len(merged) == 1

    # 3. ContextAssembler：先隔离 2024 废止旧规 -> 再 MMR 驱逐重复副本 -> XML 引用锚点封装
    embs = {d.chunk_id: _deterministic_embed([d.clean_text], dim=32)[0] for d in docs}
    pool = [
        RetrievalHit(document=docs[0], score=0.98, source="rerank"),  # travel_2025 active
        RetrievalHit(document=docs[1], score=0.92, source="rerank"),  # travel_2024 deprecated (conflict!)
        RetrievalHit(document=docs[4], score=0.88, source="rerank"),  # budget_dup1
        RetrievalHit(document=docs[5], score=0.87, source="rerank"),  # budget_dup2 (near dup!)
        RetrievalHit(document=docs[6], score=0.84, source="rerank"),  # budget_rd2
    ]
    asm = ContextAssembler(doc_embeddings=embs, max_budget_tokens=620).assemble(
        pool, min_score=0.20, mmr_lambda=0.45, mmr_top_k=3, drop_superseded_deprecated=True
    )
    assert "travel_2024__c01" not in asm.kept_ids
    assert len(asm.conflicts_detected) == 1
    assert "travel_2025__c01" in asm.kept_ids and "budget_rd2__c01" in asm.kept_ids
    assert '<evidence id="E1"' in asm.context and "conflict_guard" in asm.context


# ==============================================================================
# 视觉原生多模态单元测试：MUVERA、Token Merging、Qdrant MultiVector、GMM、VisualToolkit & CLI
# ==============================================================================
def test_multimodal_muvera_merging_gmm_and_visual_toolkit(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw

    assert calc_qwen_vl_patch_tokens(1425, 840) == 1530

    # 1. Light-ColPali 语义聚类 Token Merging vs 机械池化 + MUVERA FDE + Qdrant MultiVector
    rng = np.random.default_rng(7)
    base_bg = rng.standard_normal(64)
    base_bg /= np.linalg.norm(base_bg)
    unique_sig = rng.standard_normal(64)
    unique_sig -= (unique_sig @ base_bg) * base_bg
    unique_sig /= np.linalg.norm(unique_sig)

    patches = np.vstack([base_bg + 0.01 * rng.standard_normal(64) for _ in range(15)] + [unique_sig])
    merged = TokenPatchPooler.semantic_token_merge(patches, target_count=4)
    assert merged.shape == (4, 64)
    assert colpali_maxsim_score(unique_sig.reshape(1, -1), merged) > 0.95

    muvera = MuveraFDEEncoder(input_dim=64, num_repetitions=2, num_simhash_bits=3, proj_dim=128)
    fde_doc = muvera.encode_document(merged)
    fde_q = muvera.encode_query(unique_sig.reshape(1, -1))
    assert fde_doc.shape == (128,) and fde_q.shape == (128,)

    qmv = QdrantMultiVectorStore("test_mv", patch_dim=64, fde_dim=128, db_path=None, enable_bq=False)
    try:
        qmv.upsert_pages([{"point_id": 1, "fde_vec": fde_doc, "patch_vecs": merged, "payload": {"page_id": "p01"}}])
        res_mv = qmv.search_muvera_two_stage(fde_q, unique_sig.reshape(1, -1), prefetch_limit=5, top_k=1)
        assert res_mv and res_mv[0][0] == "p01"
    finally:
        qmv.close()

    # 2. ViDoRAG GMM 单页自动 K=1，跨页自动 K=2
    gmm = GMMDynamicTopKSelector(posterior_threshold=0.55, min_cluster_gap=0.08, min_k=1, max_k=3)
    res_single = gmm.select([("p1", 0.8119), ("p2", 0.0665), ("p3", 0.0638), ("p4", 0.0164), ("p5", 0.0044)])
    res_dual = gmm.select([("p1", 0.5800), ("p2", 0.4285), ("p3", 0.0401), ("p4", 0.0369), ("p5", 0.0011)])
    assert res_single.dynamic_k == 1 and res_dual.dynamic_k == 2

    # 3. 合成歪斜带水印测试图验证 VisualPerceptionToolkit + 热力图 + VisualNativeRetriever + AgenticVisualQA
    img = Image.new("RGB", (600, 360), (242, 242, 242))
    draw = ImageDraw.Draw(img)
    for y in range(60, 300, 48):
        draw.rectangle([60, y, 540, y + 12], fill=(35, 35, 35))
    skewed = img.rotate(12.0, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(242, 242, 242))
    img_path = tmp_path / "skewed_page.png"
    skewed.save(img_path)

    exec_res = VisualPerceptionToolkit.execute_plan(
        img_path, {"actions": ["deskew", "enhance_contrast"]}, out_dir=tmp_path / "twi_out", prefix="unit"
    )
    assert Path(exec_res["enhanced_path"]).is_file()
    assert abs(exec_res["applied_angle_deg"] + 12.0) <= 2.5

    tiles = TokenPatchPooler.slice_page_into_tiles(img_path, rows=2, cols=2)
    hm = render_visual_grounding_heatmap(img_path, tiles, np.array([0.2, 0.9, 0.3, 0.1]), tmp_path / "hm.png", query_label="test")
    assert Path(hm["heatmap_path"]).is_file() and hm["best_tile_id"] == "r0c1"

    # VisualNativeRetriever + BaseRetriever 注册进 HybridRetrievalOrchestrator + 双轨 RRF
    stub = _StubModelClient()
    pages = [
        VisualPageAsset(page_id="doc_p01", doc_id="doc", page_num=1, image_path=str(img_path), governed_text="营收柱状图"),
        VisualPageAsset(page_id="doc_p02", doc_id="doc", page_num=2, image_path=str(img_path), governed_text="排障流程图"),
    ]
    v_ret = VisualNativeRetriever(pages, model_client=stub, dimensions=32, cache_dir=tmp_path / "vcache")
    vhits, vgmm = v_ret.search_pages("营收柱状图", top_k=2, rerank=True, use_gmm=True)
    assert len(vhits) >= 1 and vgmm is not None
    assert len(v_ret.retrieve("营收柱状图", top_k=2)) == 2
    fused_ids = reciprocal_rank_fusion_ids([(["doc_p01", "doc_p02"], 0.6), (["doc_p02", "doc_p01"], 0.4)])
    assert fused_ids[0][0] == "doc_p01"

    qa = AgenticVisualQA(stub)
    stub.chat_responses.append("营收图表显示 Q4 增长 25%。")
    ans = qa.answer_pages("Q4 增长多少？", [pages[0]])
    assert "25%" in ans.answer


def test_retrieve_cli_offline_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_json = tmp_path / "corpus.json"
    corpus_json.write_text(
        json.dumps([{"chunk_id": d.chunk_id, "doc_id": d.doc_id, "text": d.text, "department": d.department, "status": d.status} for d in _sample_docs()], ensure_ascii=False),
        encoding="utf-8",
    )
    assert retrieve_cli_main(["transform", "机台掉频怎么处理", "--mode", "lexical", "--json"]) == 0
    tr_out = json.loads(capsys.readouterr().out)
    assert tr_out["strategy"] == "expand_lexical"

    assert retrieve_cli_main(["search", "机台掉频怎么处理", "--corpus", str(corpus_json), "--mode", "ragflow_bm25", "--json"]) == 0
    sr_out = json.loads(capsys.readouterr().out)
    assert sr_out and sr_out[0]["chunk_id"] == "thermal__c01"

    assert retrieve_cli_main(["assemble", "差旅住宿上限", "--docs", str(corpus_json), "--budget", "500", "--json"]) == 0
    as_out = json.loads(capsys.readouterr().out)
    assert "travel_2024__c01" not in as_out["kept_ids"]
    assert "<evidence id=" in as_out["context"]
