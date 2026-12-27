"""异构向量库一键横向压测框架（VectorStoreBenchmark）与多簇流形压测数据生成器。

功能：
1. `generate_clustered_dataset`：纯 NumPy 生成贴近真实语义聚类分布的多簇低秩流形向量集与
   精确可控的多选择率标量元数据（50% / 20% / 10% / 1% / 0.2%），100% 确定性可复现。
2. `VectorStoreBenchmark`：对指定的任意多个向量库引擎执行同集写入吞吐、无过滤/过滤 Recall@K、
   均延（ms）、P95 延迟（ms）、越权泄露审计与磁盘占用（MB）横向实测，并输出 Markdown 报表与 JSON。
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.contracts import VectorRecord
from omniloom.errors import OptionalDependencyError
from omniloom.stores.base import compute_dir_size_bytes
from omniloom.stores.filters import parse_filter
from omniloom.stores.registry import create_vector_store
from omniloom.vectors.metrics import compute_similarity, l2_normalize, normalize_metric


def generate_clustered_dataset(
    n_docs: int = 2000,
    n_queries: int = 50,
    dim: int = 128,
    *,
    n_clusters: int = 32,
    latent_dim: int = 24,
    seed: int = 2026,
) -> tuple[list[VectorRecord], np.ndarray]:
    """生成多簇低秩语义流形单位球面向量与多档选择率标量元数据（纯 NumPy，零外部依赖）。"""
    rng = np.random.default_rng(seed)
    eff_latent = min(int(latent_dim), int(dim))
    eff_clusters = max(2, min(int(n_clusters), max(2, n_docs // 4)))

    # 1. 在低秩语义流形上生成簇中心、文档与查询向量
    centers = l2_normalize(rng.standard_normal((eff_clusters, eff_latent)), dtype=np.float32)

    doc_cids = rng.integers(0, eff_clusters, size=n_docs)
    doc_sigma = np.float32(1.05 / np.sqrt(eff_latent))
    doc_low = l2_normalize(
        centers[doc_cids] + rng.standard_normal((n_docs, eff_latent)).astype(np.float32) * doc_sigma,
        dtype=np.float32,
    )

    q_cids = rng.integers(0, eff_clusters, size=n_queries)
    q_sigma = np.float32(1.15 / np.sqrt(eff_latent))
    q_low = l2_normalize(
        centers[q_cids] + rng.standard_normal((n_queries, eff_latent)).astype(np.float32) * q_sigma,
        dtype=np.float32,
    )

    # 2. Johnson-Lindenstrauss 随机投影到目标高维空间并叠加微弱高维尾部噪声
    proj = (rng.standard_normal((eff_latent, dim)) / np.sqrt(dim)).astype(np.float64)
    tail_sigma = np.float32(0.08 / np.sqrt(dim))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        docs_raw = (doc_low.astype(np.float64) @ proj).astype(np.float32) + (
            rng.standard_normal((n_docs, dim)).astype(np.float32) * tail_sigma
        )
        queries_raw = (q_low.astype(np.float64) @ proj).astype(np.float32) + (
            rng.standard_normal((n_queries, dim)).astype(np.float32) * tail_sigma
        )
    doc_vecs = l2_normalize(docs_raw, dtype=np.float32)
    query_vecs = l2_normalize(queries_raw, dtype=np.float32)

    # 3. 注入确定性多选择率标量元数据
    depts = ("rd", "finance", "hr_admin", "ops", "supply_chain")
    records: list[VectorRecord] = []
    for i in range(n_docs):
        r10 = i % 10
        acl = "public" if r10 < 5 else ("rd_staff" if r10 < 9 else "finance_exec")
        status = "deprecated" if (i % 10 == 9) else "active"
        records.append(
            VectorRecord(
                id=f"rec_{i:06d}",
                vector=doc_vecs[i],
                text=f"Enterprise knowledge chunk #{i} for dept={depts[i % 5]}",
                metadata={
                    "doc_id": f"doc_{i // 10:05d}",
                    "dept": depts[i % 5],  # 20% 选择率
                    "acl_role": acl,  # 50% / 40% / 10%
                    "tenant_id": i % 100,  # 1% 选择率
                    "micro_bucket": i % 500,  # 0.2% 选择率
                    "effective_year": 2023 + (i % 4),  # 2025~2026 占 50%
                    "status": status,  # active 90% / deprecated 10%
                },
            )
        )
    return records, query_vecs


@dataclass(slots=True)
class EngineBenchmarkResult:
    """单个向量库引擎的压测汇总结果。"""

    engine: str
    status: str
    n_docs: int
    dim: int
    metric: str
    top_k: int
    ingest_time_s: float = 0.0
    ingest_docs_per_s: float = 0.0
    unfiltered_recall_pct: float = 0.0
    unfiltered_avg_ms: float = 0.0
    unfiltered_p95_ms: float = 0.0
    filtered_recall_pct: float = 0.0
    filtered_avg_ms: float = 0.0
    filtered_p95_ms: float = 0.0
    filter_violations: int = 0
    disk_mb: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkReport:
    """多引擎横向压测完整报告。"""

    n_docs: int
    n_queries: int
    dim: int
    top_k: int
    metric: str
    filter_spec: dict[str, Any] | None
    results: list[EngineBenchmarkResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_docs": self.n_docs,
            "n_queries": self.n_queries,
            "dim": self.dim,
            "top_k": self.top_k,
            "metric": self.metric,
            "filter_spec": self.filter_spec,
            "results": [r.to_dict() for r in self.results],
        }

    def to_markdown_table(self) -> str:
        """渲染适合终端与文档直接嵌入的 Markdown 横向对比表。"""
        header = (
            "| Engine | Status | Ingest (docs/s) | Unfiltered Recall@K | Unfiltered Avg/P95 (ms) | "
            "Filtered Recall@K | Filtered Avg/P95 (ms) | Violations | Disk (MB) |"
        )
        sep = "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        lines = [header, sep]
        for r in self.results:
            if r.status != "ok":
                lines.append(f"| {r.engine} | {r.status} | - | - | - | - | - | - | - |")
                continue
            lines.append(
                f"| {r.engine} | {r.status} | {r.ingest_docs_per_s:,.1f} | "
                f"{r.unfiltered_recall_pct:.2f}% | {r.unfiltered_avg_ms:.2f} / {r.unfiltered_p95_ms:.2f} | "
                f"{r.filtered_recall_pct:.2f}% | {r.filtered_avg_ms:.2f} / {r.filtered_p95_ms:.2f} | "
                f"{r.filter_violations} | {r.disk_mb:.2f} |"
            )
        return "\n".join(lines)

    def save_json(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out


class VectorStoreBenchmark:
    """多异构向量库同集公平横向压测工具。"""

    def __init__(
        self,
        *,
        n_docs: int = 1000,
        n_queries: int = 30,
        dim: int = 128,
        top_k: int = 10,
        metric: str = "cosine",
        seed: int = 2026,
        batch_size: int = 256,
        filter_spec: Mapping[str, Any] | None = None,
        work_dir: str | Path | None = None,
        engine_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.n_docs = int(n_docs)
        self.n_queries = int(n_queries)
        self.dim = int(dim)
        self.top_k = int(top_k)
        self.metric = normalize_metric(metric)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.filter_spec: dict[str, Any] | None = (
            dict(filter_spec)
            if filter_spec is not None
            else {"dept": "rd", "effective_year": {"$gte": 2025}}
        )
        self.work_dir = Path(work_dir) if work_dir is not None else None
        self.engine_kwargs = {k.lower(): dict(v) for k, v in (engine_kwargs or {}).items()}

    def _compute_ground_truth(
        self,
        records: list[VectorRecord],
        queries: np.ndarray,
    ) -> tuple[list[set[str]], list[set[str]]]:
        """使用精确 float64 扫描计算无过滤与过滤场景的黄金真值 Top-K ID 集合。"""
        doc_mat = np.vstack([np.asarray(r.vector, dtype=np.float32) for r in records])
        ids = [r.id for r in records]
        sim_all = compute_similarity(queries, doc_mat, metric=self.metric, assume_normalized=False)

        gt_unfiltered: list[set[str]] = []
        k_all = min(self.top_k, len(records))
        for i in range(len(queries)):
            order = np.argsort(sim_all[i])[::-1][:k_all]
            gt_unfiltered.append({ids[int(pos)] for pos in order})

        flt = parse_filter(self.filter_spec)
        if flt is None:
            return gt_unfiltered, gt_unfiltered

        allowed_pos = [idx for idx, rec in enumerate(records) if flt.matches(rec.metadata)]
        gt_filtered: list[set[str]] = []
        if not allowed_pos:
            return gt_unfiltered, [set() for _ in range(len(queries))]

        sub_sim = sim_all[:, allowed_pos]
        k_flt = min(self.top_k, len(allowed_pos))
        for i in range(len(queries)):
            local_order = np.argsort(sub_sim[i])[::-1][:k_flt]
            gt_filtered.append({ids[allowed_pos[int(lp)]] for lp in local_order})
        return gt_unfiltered, gt_filtered

    def run(
        self,
        engines: Sequence[str],
        *,
        raise_on_error: bool = False,
    ) -> BenchmarkReport:
        """对指定引擎列表逐一执行完整写入、无过滤检索、过滤检索与磁盘占用评测。"""
        records, queries = generate_clustered_dataset(
            n_docs=self.n_docs,
            n_queries=self.n_queries,
            dim=self.dim,
            seed=self.seed,
        )
        gt_unfiltered, gt_filtered = self._compute_ground_truth(records, queries)
        parsed_flt = parse_filter(self.filter_spec)

        tmp_root: tempfile.TemporaryDirectory[str] | None = None
        if self.work_dir is not None:
            base_dir = self.work_dir
            base_dir.mkdir(parents=True, exist_ok=True)
        else:
            tmp_root = tempfile.TemporaryDirectory(prefix="omniloom_bench_")
            base_dir = Path(tmp_root.name)

        results: list[EngineBenchmarkResult] = []
        try:
            for eng in engines:
                eng_key = eng.strip().lower()
                eng_dir = base_dir / f"bench_{eng_key}"
                if eng_dir.exists():
                    shutil.rmtree(eng_dir, ignore_errors=True)
                eng_dir.mkdir(parents=True, exist_ok=True)

                extra = dict(self.engine_kwargs.get(eng_key, {}))
                store = None
                try:
                    store = create_vector_store(
                        eng_key,
                        path=eng_dir,
                        collection_name="bench_col",
                        dimension=self.dim,
                        metric=self.metric,
                        **extra,
                    )
                    store.create_collection("bench_col", dimension=self.dim, metric=self.metric, recreate=True)

                    t_ing0 = time.perf_counter()
                    store.upsert(records, batch_size=self.batch_size)
                    ingest_s = max(time.perf_counter() - t_ing0, 1e-6)

                    # 无过滤检索压测
                    un_lats: list[float] = []
                    un_hits = 0
                    un_denom = 0
                    for qi in range(len(queries)):
                        t0 = time.perf_counter()
                        hits = store.search(queries[qi], top_k=self.top_k)
                        un_lats.append((time.perf_counter() - t0) * 1000.0)
                        hit_ids = {h.id for h in hits}
                        un_hits += len(hit_ids & gt_unfiltered[qi])
                        un_denom += len(gt_unfiltered[qi])

                    # 过滤检索压测 + 越权泄露核验
                    flt_lats: list[float] = []
                    flt_hits = 0
                    flt_denom = 0
                    violations = 0
                    for qi in range(len(queries)):
                        t0 = time.perf_counter()
                        hits = store.search(queries[qi], top_k=self.top_k, filters=self.filter_spec)
                        flt_lats.append((time.perf_counter() - t0) * 1000.0)
                        if parsed_flt is not None:
                            for h in hits:
                                if not parsed_flt.matches(h.metadata):
                                    violations += 1
                        hit_ids = {h.id for h in hits}
                        flt_hits += len(hit_ids & gt_filtered[qi])
                        flt_denom += len(gt_filtered[qi])

                    disk_mb = compute_dir_size_bytes(eng_dir) / (1024.0 * 1024.0)
                    results.append(
                        EngineBenchmarkResult(
                            engine=eng_key,
                            status="ok",
                            n_docs=self.n_docs,
                            dim=self.dim,
                            metric=self.metric,
                            top_k=self.top_k,
                            ingest_time_s=round(ingest_s, 4),
                            ingest_docs_per_s=round(self.n_docs / ingest_s, 2),
                            unfiltered_recall_pct=round((un_hits / max(un_denom, 1)) * 100.0, 2),
                            unfiltered_avg_ms=round(float(np.mean(un_lats)), 3),
                            unfiltered_p95_ms=round(float(np.percentile(un_lats, 95)), 3),
                            filtered_recall_pct=round((flt_hits / max(flt_denom, 1)) * 100.0, 2),
                            filtered_avg_ms=round(float(np.mean(flt_lats)), 3),
                            filtered_p95_ms=round(float(np.percentile(flt_lats, 95)), 3),
                            filter_violations=violations,
                            disk_mb=round(disk_mb, 3),
                        )
                    )
                except OptionalDependencyError as exc:
                    if raise_on_error:
                        raise
                    results.append(
                        EngineBenchmarkResult(
                            engine=eng_key,
                            status="skipped",
                            n_docs=self.n_docs,
                            dim=self.dim,
                            metric=self.metric,
                            top_k=self.top_k,
                            error=str(exc),
                        )
                    )
                except Exception as exc:
                    if raise_on_error:
                        raise
                    results.append(
                        EngineBenchmarkResult(
                            engine=eng_key,
                            status="error",
                            n_docs=self.n_docs,
                            dim=self.dim,
                            metric=self.metric,
                            top_k=self.top_k,
                            error=str(exc),
                        )
                    )
                finally:
                    if store is not None:
                        try:
                            store.close()
                        except Exception:
                            pass
        finally:
            if tmp_root is not None:
                tmp_root.cleanup()

        return BenchmarkReport(
            n_docs=self.n_docs,
            n_queries=self.n_queries,
            dim=self.dim,
            top_k=self.top_k,
            metric=self.metric,
            filter_spec=self.filter_spec,
            results=results,
        )


__all__ = [
    "generate_clustered_dataset",
    "EngineBenchmarkResult",
    "BenchmarkReport",
    "VectorStoreBenchmark",
]
