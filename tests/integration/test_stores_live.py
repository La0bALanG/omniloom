"""真实多引擎向量库多簇流形压测与 Filtered-ANN 过滤坍塌治理集成测试。

覆盖内容：
1. 在真实已安装的五大主流本地向量库（FAISS / Qdrant / Milvus Lite / ChromaDB / LanceDB）与
   NumPy 精确基线上，使用 `VectorStoreBenchmark` 运行同集多簇流形写入与检索横向对比压测；
   验证写入吞吐、无过滤与过滤 Recall@10 均达到高召回标准且权限/标量过滤 0 越权泄露。
2. 复现 Filtered-ANN 在极低选择率（0.5%）下 Naive Post-Filter 空结果/条数不足问题，
   对比验证 `FaissVectorStore` 内置自适应代价路由器的 100.0% 召回治理效果。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from omniloom.stores import (
    FaissVectorStore,
    VectorStoreBenchmark,
    generate_clustered_dataset,
)
from omniloom.vectors import compute_similarity


def test_multi_engine_clustered_benchmark_live(tmp_path: Path) -> None:
    """五大主流本地向量引擎 + NumPy 精确基线在同集多簇流形上的真实端到端横向评测。"""
    engines = ["numpy", "faiss", "qdrant", "milvus", "chroma", "lancedb"]
    bench = VectorStoreBenchmark(
        n_docs=600,
        n_queries=25,
        dim=64,
        top_k=10,
        metric="cosine",
        seed=2026,
        batch_size=200,
        filter_spec={"dept": "rd", "effective_year": {"$gte": 2025}},
        work_dir=tmp_path / "live_bench",
        engine_kwargs={"faiss": {"index_type": "hnsw", "hnsw_m": 16, "hnsw_ef_search": 64}},
    )
    report = bench.run(engines, raise_on_error=True)
    assert len(report.results) == len(engines)

    md = report.to_markdown_table()
    assert "| Engine |" in md

    by_engine = {r.engine: r for r in report.results}
    for eng in engines:
        row = by_engine[eng]
        assert row.status == "ok", f"引擎 {eng} 执行失败: {row.error}"
        assert row.ingest_docs_per_s > 0.0
        assert row.filter_violations == 0, f"引擎 {eng} 发生标量过滤越权泄露！"
        assert row.unfiltered_recall_pct >= 85.0, f"引擎 {eng} 无过滤 Recall@10 过低: {row.unfiltered_recall_pct}%"
        assert row.filtered_recall_pct >= 85.0, f"引擎 {eng} 过滤 Recall@10 过低: {row.filtered_recall_pct}%"
        assert row.disk_mb > 0.0


def test_filtered_ann_collapse_and_adaptive_routing_live(tmp_path: Path) -> None:
    """在 4,000 条多簇 HNSW 图上于 0.5% 极低选择率下对比 Naive Post-Filter 与自适应代价路由治理。"""
    n_docs = 4000
    n_queries = 25
    dim = 64
    top_k = 10

    records, queries = generate_clustered_dataset(
        n_docs=n_docs,
        n_queries=n_queries,
        dim=dim,
        n_clusters=32,
        seed=202605,
    )
    # 注入精确 0.5% 选择率字段（4000 条中仅 20 条命中）
    for idx, rec in enumerate(records):
        rec.metadata["ultra_bucket"] = idx % 200

    doc_mat = np.vstack([np.asarray(r.vector, dtype=np.float32) for r in records])
    allowed_pos = [i for i, r in enumerate(records) if r.metadata["ultra_bucket"] == 7]
    assert len(allowed_pos) == 20  # 0.5% 选择率

    # 计算精确真值 Top-10
    sim_all = compute_similarity(queries, doc_mat, metric="cosine", assume_normalized=False)
    sub_sim = sim_all[:, allowed_pos]
    gt_sets = [
        {records[allowed_pos[int(lp)]].id for lp in np.argsort(sub_sim[qi])[::-1][:top_k]}
        for qi in range(n_queries)
    ]

    with FaissVectorStore(
        path=tmp_path / "collapse_lab",
        collection_name="hnsw_4k",
        dimension=dim,
        metric="cosine",
        index_type="hnsw",
        hnsw_m=12,
        hnsw_ef_construction=80,
        hnsw_ef_search=32,
        adaptive_routing=True,
        fallback_selectivity_threshold=0.05,
    ) as store:
        store.create_collection("hnsw_4k", dimension=dim, metric="cosine", recreate=True)
        store.upsert(records, batch_size=512)

        # 策略 A：模拟业务端 Naive Post-Filter（无过滤先查 Top-10 再过滤 -> 极低选择率几乎全空）
        naive_returned = 0
        naive_hits = 0
        for qi in range(n_queries):
            raw_top10 = store.search(queries[qi], top_k=top_k)
            post_filtered = [h for h in raw_top10 if h.metadata.get("ultra_bucket") == 7]
            naive_returned += len(post_filtered)
            naive_hits += len({h.id for h in post_filtered} & gt_sets[qi])

        # 策略 B：OmniLoom 自适应代价路由（0.5% < 5% 自动降级 Filtered Flat 精确子集扫描）
        adaptive_returned = 0
        adaptive_hits = 0
        for qi in range(n_queries):
            hits = store.search(queries[qi], top_k=top_k, filters={"ultra_bucket": 7})
            assert store.last_search_info["route"] == "adaptive_exact_fallback"
            assert all(h.metadata["ultra_bucket"] == 7 for h in hits)
            adaptive_returned += len(hits)
            adaptive_hits += len({h.id for h in hits} & gt_sets[qi])

        naive_recall = naive_hits / (n_queries * top_k)
        adaptive_recall = adaptive_hits / (n_queries * top_k)

        assert naive_returned / n_queries < 2.0  # Naive Post-Filter 严重条数坍塌/空结果
        assert naive_recall < 0.20
        assert adaptive_returned == n_queries * top_k  # 满额返回 10/10 条
        assert adaptive_recall == 1.0  # 精确子集兜底实现 100.0% Recall@10
