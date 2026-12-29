# ==============================================================================
# tests/integration/test_chunking_live.py
# OmniLoom 智能文档切片子 SDK 真实治理资产集成测试套件
# 基于 OmniLoom Governance 真实产出的同构治理资产（.md + .content_list.json）：
#   1. 验证真实学术论文（含公式/表格/图文/参考文献）与企业多格式文档（PDF/DOCX/PPTX/XLSX/MD）
#      在核心切片策略下的切分质量与 8 项自动化结构门禁 100% PASS；
#   2. 验证 Layer 1 HybridModalChunker、Layer 2 DocumentProfiler 与 Layer 3 Benchmarker 在真实资产上的三层选型；
#   3. 跨子包真实联调 omniloom.stores（numpy / qdrant / faiss + SQLiteDocStore）与 omniloom-chunk CLI 闭环。
# ==============================================================================

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from omniloom.chunking import (
    ChunkDocument,
    ChunkStrategyBenchmarker,
    DocSummaryChunker,
    DocumentProfiler,
    HybridModalChunker,
    IngestionPipeline,
    IRRechunker,
    MultiIndexChunkRouter,
    ParentChildChunker,
    create_chunker,
    evaluate_python_code_ast_ratio,
    validate_chunks,
)
from omniloom.chunking.cli import main as cli_main

DEFAULT_GOVERNED_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "governed_out"


def _get_governed_root() -> Path:
    """解析真实治理资产目录（支持 OMNILOOM_TEST_FIXTURES_DIR 环境变量覆盖）。"""
    env_dir = os.getenv("OMNILOOM_TEST_FIXTURES_DIR")
    root = Path(env_dir) if env_dir else DEFAULT_GOVERNED_ROOT
    if not root.is_dir():
        pytest.skip(f"真实治理资产目录尚未就绪：{root}")
    return root


def _deterministic_hash_embed(texts: list[str], dim: int = 32) -> np.ndarray:
    """确定性词袋哈希向量器：用于集成测试离线稳定验证真实向量库落盘、幂等覆盖与检索闭环。"""
    mat = np.full((len(texts), dim), 0.01, dtype=np.float32)
    for row_idx, text in enumerate(texts):
        cleaned = (text or "").lower()
        for ch_idx in range(len(cleaned)):
            gram = cleaned[ch_idx : ch_idx + 2]
            if gram.strip():
                bucket = (hash(gram) & 0x7FFFFFFF) % dim
                mat[row_idx, bucket] += 1.0
        norm = float(np.linalg.norm(mat[row_idx]))
        if norm > 1e-12:
            mat[row_idx] /= norm
    return mat


def test_real_paper_ir_and_hybrid_modal_8_gates() -> None:
    """基于真实学术论文治理产物（2006.11239v2.md + .content_list.json）验证双轨 IR 切片、参考文献隔离与 8 项门禁。"""
    root = _get_governed_root()
    paper_md = root / "pdf" / "2006.11239v2.md"
    if not paper_md.is_file():
        pytest.skip(f"缺少真实论文样本：{paper_md}")

    doc = ChunkDocument.from_file(paper_md)
    assert len(doc.content_list) >= 20, "应成功自动配对伴生 .content_list.json 完整 IR 块流"

    # 1. IRRechunker 零损耗轨道 A 切分与严格 8 项门禁
    ir = IRRechunker(max_tokens=280, overlap_tokens=30, reference_mode="isolate", prefix_style="aperag")
    ir_chunks = ir.chunk(doc)
    assert len(ir_chunks) >= 15
    ir_report = validate_chunks(
        ir_chunks,
        strict_table_header=True,
        strict_orphan_heading=True,
        strict_visual_binding=True,
    )
    assert ir_report.passed, f"真实论文 IRRechunker 8 项门禁未通过: {ir_report.issues[:8]}"
    assert ir_report.orphan_headings == 0
    assert ir_report.broken_visual_bindings == 0
    assert ir_report.leaked_rag_comments == 0
    assert any(c.metadata.chunk_role == "reference" for c in ir_chunks), "学术论文参考文献应被自动识别隔离"
    assert any(c.metadata.pdf_source_map for c in ir_chunks), "应完整保留 PDF bbox 物理坐标溯源"
    assert any(c.metadata.md_source_map for c in ir_chunks), "应完整保留 Markdown 行包络溯源"

    # 2. HybridModalChunker 全模态块级异构路由切分与严格 8 项门禁
    hybrid = HybridModalChunker(max_tokens=280, overlap_tokens=28)
    hy_chunks = hybrid.chunk(doc)
    hy_report = validate_chunks(
        hy_chunks,
        strict_table_header=True,
        strict_orphan_heading=True,
        strict_visual_binding=True,
    )
    assert hy_report.passed, f"真实论文 HybridModalChunker 8 项门禁未通过: {hy_report.issues[:8]}"
    ast_ratio, _, _ = evaluate_python_code_ast_ratio(hy_chunks)
    assert ast_ratio == 1.0

    # 3. 验证规则/结构/层次策略在真实论文上全线畅通
    for strat in ("fixed_token", "recursive_char", "sentence_window", "markdown_hierarchy"):
        c_inst = create_chunker(strat)
        out = c_inst.chunk(doc)
        assert len(out) >= 5, f"策略 {strat} 在真实论文上产出切片异常偏少"
        assert all("<!-- rag:" not in c.index_text for c in out)

    pc_res = ParentChildChunker(parent_max_tokens=420, child_max_tokens=120).chunk_with_parents(doc)
    assert len(pc_res.parents) >= 10 and len(pc_res.children) >= len(pc_res.parents)
    assert validate_chunks(pc_res.children, parent_chunks=pc_res.parents, strict_table_header=False).passed

    ds_res = DocSummaryChunker(allow_extractive_fallback=True).chunk_with_summary(doc)
    assert ds_res.doc_summary.metadata.chunk_role == "doc_summary"
    assert len(ds_res.section_chunks) >= 5


def test_real_multi_format_corpus_profiler_and_benchmark(tmp_path: Path) -> None:
    """在多格式真实治理资产（PDF / DOCX / PPTX / XLSX / MD）上验收 Layer 2 自动画像与 Layer 3 多配方选型。"""
    root = _get_governed_root()
    candidate_files = [
        root / "pdf" / "2006.11239v2.md",
        root / "docx" / "complex_rd_spec_v2.md",
        root / "pptx" / "complex_arch_deck.md",
        root / "xlsx" / "complex_budget_summary.md",
        root / "md" / "dirty_ops_runbook_v1.2.md",
    ]
    existing = [p for p in candidate_files if p.is_file()]
    if not existing:
        pytest.skip("未找到任何可用的多格式治理测试样本")

    # 1. 对全部真实多格式样本逐篇执行 Layer 2 画像与 HybridModal 8 项门禁巡检
    profiler = DocumentProfiler(default_max_tokens=260)
    profiles, corpus_recipe, candidate_recipes = profiler.profile_corpus(existing)
    assert len(profiles) == len(existing)
    assert len(candidate_recipes) >= 3

    for fp, prof in zip(existing, profiles, strict=True):
        assert prof.total_blocks >= 1
        assert len(prof.rationale) >= 1
        chunker = HybridModalChunker(recipe=prof.recommended_recipe)
        chunks = chunker.chunk(ChunkDocument.from_file(fp))
        rep = validate_chunks(
            chunks,
            strict_table_header=True,
            strict_orphan_heading=True,
            strict_visual_binding=True,
        )
        assert rep.passed, f"真实文档 {fp.name} 严格门禁未通过: {rep.issues[:6]}"

    # 2. 导出推荐 recipe.json 并对真实抽样资产运行 Layer 3 双层多配方基准选型
    recipe_out = tmp_path / "real_corpus_recipe.json"
    corpus_recipe.to_json_file(recipe_out)
    assert recipe_out.is_file()

    sample_subset = existing[:3]
    bench = ChunkStrategyBenchmarker(embed_fn=_deterministic_hash_embed, max_embed_tokens=512)
    report = bench.benchmark(
        docs_or_paths=sample_subset,
        candidate_recipes=["baseline_ir_atomic", "multimodal_hybrid", "table_heavy_spec"],
        max_queries_per_modality=1,
        synthesize_with_llm=False,
    )
    assert len(report.results) == 3
    assert report.dataset_summary["doc_count"] == len(sample_subset)
    assert report.winner_recipe.recipe_name in {"baseline_ir_atomic", "multimodal_hybrid", "table_heavy_spec"}
    assert all(r.structural_score >= 50.0 for r in report.results)

    # 3. 多索引四通道路由编排验证
    router = MultiIndexChunkRouter(vector_max_tokens=260, graph_max_tokens=1024, graph_overlap_tokens=128)
    views = router.route(existing[0])
    assert len(views.vector_bm25_chunks) >= 3
    assert len(views.graph_chunks) >= 1
    assert views.doc_summary_chunk is not None


@pytest.mark.parametrize("backend", ["numpy", "qdrant", "faiss"])
def test_real_omniloom_stores_end_to_end_ingestion_and_parent_resolve(tmp_path: Path, backend: str) -> None:
    """跨模块联调真实 omniloom.stores（numpy / qdrant / faiss + SQLiteDocStore）验证幂等入库、父块回查与 CLI。"""
    root = _get_governed_root()
    target_doc = root / "docx" / "complex_rd_spec_v2.md"
    if not target_doc.is_file():
        target_doc = root / "pdf" / "2006.11239v2.md"
    if not target_doc.is_file():
        pytest.skip("缺少真实治理样本文件")

    db_dir = tmp_path / f"real_kb_{backend}"
    pipe = IngestionPipeline(
        backend=backend,
        db_dir=db_dir,
        collection_name=f"live_test_{backend}",
        embed_fn=_deterministic_hash_embed,
    )
    try:
        # 1. 使用 auto_profile 自动画像驱动入库 + 严格门禁校验 + 幂等重复入库验证
        r1 = pipe.ingest_document(target_doc, auto_profile=True, labels={"env": "integration"}, strict_gate=True)
        cnt_first = pipe.vector_store.count(collection=pipe.collection_name)
        assert r1["vector_chunks"] == cnt_first and cnt_first >= 2
        assert r1["validation"]["passed"] is True

        r2 = pipe.ingest_document(target_doc, auto_profile=True, labels={"env": "integration"}, strict_gate=True)
        assert pipe.vector_store.count(collection=pipe.collection_name) == cnt_first
        assert r2["doc_id"] == r1["doc_id"]
        assert len(pipe.list_documents()) == 1

        # 2. 检索并验证过滤与来源信息完整
        hits = pipe.search("架构 规范 性能 指标", top_k=3, labels_filter={"env": "integration"})
        assert len(hits) >= 1
        assert all(h.chunk_role not in {"reference", "toc"} for h in hits)
        assert hits[0].labels.get("env") == "integration"

        # 3. 切换为 parent_child 覆盖同一文档，验证真实 SQLiteDocStore 父块 O(1) 回查闭环
        pc_r = pipe.ingest_document(
            target_doc,
            strategy="parent_child",
            strategy_kwargs={"parent_max_tokens": 220, "child_max_tokens": 80},
            labels={"env": "integration"},
        )
        assert pc_r["docstore_parents"] >= 2
        pc_hits = pipe.search("核心 模块 说明", top_k=3)
        assert len(pc_hits) >= 1 and pc_hits[0].resolved_from_docstore is True
    finally:
        pipe.close()

    # 4. 验证 omniloom-chunk status CLI 对刚写入的真实知识库台账读取成功
    assert (
        cli_main(
            [
                "status",
                "--backend",
                backend,
                "--db-path",
                str(db_dir),
                "--collection",
                f"live_test_{backend}",
            ]
        )
        == 0
    )
