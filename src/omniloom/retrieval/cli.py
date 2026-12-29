"""OmniLoom 检索、后检索与视觉多模态独立命令行工具（`omniloom-retrieve`）。

同时作为 `omniloom retrieve ...` 子命令入口，覆盖查询变换、多路检索、后检索工程与视觉多模态全套核心能力：
- `transform`    : 7+1 预检索查询变换（lexical / multi / decompose / step-back / cot / hyde / self-query）
- `search`       : 从 JSON 语料清单或 Markdown 目录执行 BM25 / RAGFlow / Sparse / Dense / Qdrant / Adaptive 多路检索
- `rerank`       : 指令感知 Qwen3-Reranker 精排、三阶段 Reasoning Listwise 与 CRAG 实体锚定三态门控
- `assemble`     : 5 大上下文压缩（含护表与 Provence 剪枝）+ 冲突隔离 + MMR 去重 + XML 锚点打包
- `vision-index` : PDF 高清渲染并导出标准 `vision_index.json`（含动态分辨率 28px 理论 Token 统计）
- `vision-search`: 基于 `vision_index.json` 执行 Qwen3-VL 原生像素检索 + 可选视觉精排 + ViDoRAG GMM 选页 + VLM 问答
- `vision-tool`  : Thinking-with-Images 轻量视觉预处理（自动测角纠偏 deskew、去水印增强 enhance、归一化裁剪 crop）
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omniloom.retrieval.schema import RetrievalDocument, RetrievalHit


def _load_documents(source: str | Path) -> list[RetrievalDocument]:
    """从 JSON 语料文件或 Markdown/文本目录加载标准 `list[RetrievalDocument]`。"""
    path = Path(source).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"语料路径不存在：{path}")

    docs: list[RetrievalDocument] = []
    if path.is_file() and path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("documents", raw.get("chunks", []))
        for idx, item in enumerate(items):
            if isinstance(item, str):
                docs.append(RetrievalDocument(chunk_id=f"doc_{idx:03d}", doc_id=f"doc_{idx:03d}", text=item))
            elif isinstance(item, dict):
                cid = str(item.get("chunk_id") or item.get("id") or f"doc_{idx:03d}")
                did = str(item.get("doc_id") or cid.split("__")[0])
                text = str(item.get("text") or item.get("content") or "")
                docs.append(
                    RetrievalDocument(
                        chunk_id=cid,
                        doc_id=did,
                        text=text,
                        clean_text=str(item.get("clean_text") or text),
                        parent_id=str(item.get("parent_id") or did),
                        parent_text=str(item.get("parent_text") or item.get("clean_text") or text),
                        section_path=str(item.get("section_path") or ""),
                        department=str(item.get("department") or "general"),
                        effective_date=str(item.get("effective_date") or "2025-07-01"),
                        effective_year=int(item.get("effective_year") or 2025),
                        status=str(item.get("status") or "active"),
                        access_level=str(item.get("access_level") or "internal"),
                        authority_score=float(item.get("authority_score") or 0.85),
                        summary=str(item.get("summary") or ""),
                        metadata=dict(item.get("metadata") or {}),
                    )
                )
        return docs

    files = [path] if path.is_file() else sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt"} and not p.name.startswith("._")
    )
    for fidx, fp in enumerate(files):
        text = fp.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        did = fp.stem
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 12]
        if not paragraphs:
            paragraphs = [text]
        for pidx, para in enumerate(paragraphs):
            docs.append(
                RetrievalDocument(
                    chunk_id=f"{did}__c{pidx:02d}",
                    doc_id=did,
                    text=para,
                    clean_text=para,
                    parent_id=did,
                    parent_text=text[:4000],
                    section_path=fp.name,
                    metadata={"source_file": str(fp), "file_index": fidx},
                )
            )
    return docs


def _cmd_transform(args: argparse.Namespace) -> int:
    from omniloom.retrieval.lexical import RAGFlowTermWeighter
    from omniloom.retrieval.query_transform import QueryTransformer

    client = None
    if args.mode != "lexical":
        from omniloom.models import OmniModelClient

        client = OmniModelClient(env_file=args.env_file)

    try:
        qt = QueryTransformer(model_client=client, term_weighter=RAGFlowTermWeighter())
        if args.mode == "lexical":
            res = qt.expand_lexical(args.query)
        elif args.mode == "multi":
            res = qt.generate_multi_queries(args.query, num_queries=args.num)
        elif args.mode == "decompose":
            res = qt.decompose(args.query, max_sub_queries=args.num)
        elif args.mode == "step-back":
            res = qt.step_back(args.query, include_original=True)
        elif args.mode == "cot":
            res = qt.cot_expand(args.query)
        elif args.mode == "hyde":
            res = qt.hyde(args.query, guard_private_codes=not args.no_guard)
        elif args.mode == "self-query":
            res = qt.parse_self_query(args.query, max_access_level=args.max_access)
        else:
            raise ValueError(f"不支持的变换模式：{args.mode}")
    finally:
        if client is not None:
            client.close()

    payload = {
        "original_query": res.original_query,
        "strategy": res.strategy,
        "queries": res.queries,
        "filters": res.filters,
        "guarded": res.guarded,
        "latency_ms": round(res.latency_ms, 2),
        "notes": res.notes,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[{res.strategy}] latency={res.latency_ms:.1f}ms | guarded={res.guarded}")
        for idx, q in enumerate(res.queries, 1):
            print(f"  {idx}. {q}")
        if res.filters:
            print(f"  filters={json.dumps(res.filters, ensure_ascii=False)}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from omniloom.retrieval.hybrid import HybridRetrievalOrchestrator
    from omniloom.retrieval.lexical import BM25Retriever, RAGFlowTermWeighter, SparseLexicalRetriever

    docs = _load_documents(args.corpus)
    filters = json.loads(args.filter) if args.filter else None
    if args.max_access:
        filters = dict(filters or {})
        filters["max_access_level"] = args.max_access

    need_client = args.mode in {"dense", "hybrid", "qdrant", "adaptive"}
    client = None
    if need_client:
        from omniloom.models import OmniModelClient

        client = OmniModelClient(env_file=args.env_file)

    try:
        if args.mode == "bm25":
            hits = BM25Retriever(docs, mode="standard").retrieve(args.query, top_k=args.top_k, filters=filters)
        elif args.mode == "ragflow_bm25":
            hits = BM25Retriever(docs, mode="ragflow", term_weighter=RAGFlowTermWeighter()).retrieve(
                args.query, top_k=args.top_k, filters=filters
            )
        elif args.mode == "sparse":
            hits = SparseLexicalRetriever(docs).retrieve(args.query, top_k=args.top_k, filters=filters)
        else:
            orch = HybridRetrievalOrchestrator.from_documents(
                docs,
                model_client=client,
                enable_qdrant=(args.mode in {"qdrant", "adaptive"}),
                enable_colbert=False,
                cache_dir=args.cache_dir,
            )
            if args.mode == "dense":
                hits = orch.retrievers["dense"].retrieve(args.query, top_k=args.top_k, filters=filters)
            elif args.mode == "qdrant":
                hits = orch.retrievers["qdrant_native"].retrieve(
                    args.query, top_k=args.top_k, filters=filters, fusion_mode=args.fusion
                )
            elif args.mode == "hybrid":
                hits = orch.retrieve(
                    args.query,
                    top_k=args.top_k,
                    channel_weights={"dense": 0.50, "bm25_ragflow": 0.30, "sparse_lexical": 0.20},
                    fusion=args.fusion,
                    filters=filters,
                    use_governance=args.time_authority,
                    use_mmr=args.mmr,
                )
            else:
                hits = orch.retrieve_adaptive(args.query, top_k=args.top_k, filters=filters)
    finally:
        if client is not None:
            client.close()

    rows = [
        {
            "rank": idx,
            "chunk_id": h.chunk_id,
            "doc_id": h.doc_id,
            "score": round(float(h.score), 4),
            "source": h.source,
            "department": h.document.department,
            "status": h.document.status,
            "text": h.document.clean_text[:240],
        }
        for idx, h in enumerate(hits, 1)
    ]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for r in rows:
            print(f"[{r['rank']}] score={r['score']:.4f} | {r['chunk_id']} ({r['source']}, {r['status']})")
            print(f"    {r['text'].replace(chr(10), ' ')}")
    return 0


def _cmd_rerank(args: argparse.Namespace) -> int:
    from omniloom.models import OmniModelClient
    from omniloom.retrieval.post_retrieval import (
        CRAGConfidenceGate,
        InstructionReranker,
        ReasoningListwiseReranker,
    )

    docs = _load_documents(args.docs)
    initial_hits = [RetrievalHit(document=d, score=1.0 / (i + 1), source="input", rank=i + 1) for i, d in enumerate(docs)]

    with OmniModelClient(env_file=args.env_file) as client:
        if args.crag:
            gate = CRAGConfidenceGate(client)
            dec = gate.evaluate(
                args.query,
                initial_hits,
                high_threshold=args.high_threshold,
                low_threshold=args.low_threshold,
                top_k=args.top_k,
            )
            payload: dict[str, Any] = {
                "state": dec.state,
                "action": dec.action,
                "refused": dec.refused,
                "initial_score": round(dec.initial_score, 4),
                "top_score": round(dec.top_score, 4),
                "latency_ms": round(dec.latency_ms, 1),
                "hits": [{"chunk_id": h.chunk_id, "score": round(h.score, 4), "text": h.document.clean_text[:200]} for h in dec.hits],
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"[CRAG] state={dec.state.upper()} | top_score={dec.top_score:.4f} | action={dec.action}")
                for i, h in enumerate(dec.hits, 1):
                    print(f"  [{i}] {h.chunk_id} (score={h.score:.4f}) {h.document.clean_text[:120]}")
            return 0

        reranker = InstructionReranker(client)
        ranked = reranker.rerank_hits(args.query, initial_hits, top_n=args.top_k, instruction=args.instruction)
        reason = ""
        if args.listwise and ranked:
            lw = ReasoningListwiseReranker(client).rerank(args.query, ranked, top_n=args.top_k)
            ranked = lw.hits
            reason = lw.reason

    rows = [
        {"rank": i, "chunk_id": h.chunk_id, "score": round(float(h.score), 4), "source": h.source, "text": h.document.clean_text[:220]}
        for i, h in enumerate(ranked, 1)
    ]
    if args.json:
        print(json.dumps({"reason": reason, "hits": rows}, ensure_ascii=False, indent=2))
    else:
        if reason:
            print(f"[Listwise Reason] {reason}")
        for r in rows:
            print(f"[{r['rank']}] score={r['score']:.4f} | {r['chunk_id']} ({r['source']})")
            print(f"    {r['text'].replace(chr(10), ' ')}")
    return 0


def _cmd_assemble(args: argparse.Namespace) -> int:
    from omniloom.retrieval.post_retrieval import ContextAssembler, ContextCompressor

    docs = _load_documents(args.docs)
    hits = [
        RetrievalHit(document=d, score=float(d.metadata.get("score", 1.0 - i * 0.05)), source="rerank", rank=i + 1)
        for i, d in enumerate(docs)
    ]

    need_client = args.compress in {"extractive", "provence", "llm"} or args.use_embeddings
    client = None
    if need_client:
        from omniloom.models import OmniModelClient

        client = OmniModelClient(env_file=args.env_file)

    try:
        if args.compress != "none":
            comp = ContextCompressor(model_client=client)
            texts = [h.document.clean_text for h in hits]
            if args.compress == "merge":
                ctx, _ = comp.threshold_merge(args.query, hits, score_threshold=args.min_score)
            elif args.compress == "extractive":
                ctx = comp.extractive_compress(args.query, texts, keep_ratio=args.keep_ratio)
            elif args.compress == "provence":
                ctx, _ = comp.provence_prune(args.query, texts, prune_threshold=args.prune_threshold)
            elif args.compress == "llm":
                ctx = comp.llm_selective_compress(args.query, "\n\n".join(texts))
            else:
                ctx = comp.passthrough(texts)
            out = {"mode": args.compress, "tokens": comp.count_tokens(ctx), "context": ctx}
        else:
            doc_embs = {}
            if client is not None and args.use_embeddings:
                vecs = client.embed_texts([d.clean_text for d in docs], dimensions=512, normalize=True)
                doc_embs = {d.chunk_id: vecs[i] for i, d in enumerate(docs)}
            assembler = ContextAssembler(doc_embeddings=doc_embs, max_budget_tokens=args.budget)
            res = assembler.assemble(
                hits,
                min_score=args.min_score,
                mmr_lambda=args.mmr_lambda,
                drop_superseded_deprecated=not args.keep_deprecated,
            )
            out = {
                "mode": "context_assembler",
                "input_count": res.input_count,
                "kept_count": res.kept_count,
                "used_tokens": res.used_tokens,
                "kept_ids": res.kept_ids,
                "conflicts_detected": res.conflicts_detected,
                "context": res.context,
            }
    finally:
        if client is not None:
            client.close()

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"[assemble:{out['mode']}] tokens={out.get('used_tokens', out.get('tokens'))}")
        if out.get("conflicts_detected"):
            print(f"  conflicts={out['conflicts_detected']}")
        print(out["context"])
    return 0


def _cmd_vision_index(args: argparse.Namespace) -> int:
    from omniloom.retrieval.multimodal import render_pdf_pages

    selected = [int(x) for x in args.pages.split(",") if x.strip()] if args.pages else None
    assets = render_pdf_pages(args.pdf, args.out, dpi=args.dpi, doc_id=args.doc_id, pages=selected)
    payload = [
        {
            "page_id": a.page_id,
            "page_num": a.page_num,
            "size": f"{a.width}x{a.height}",
            "patch_tokens_28x28": a.patch_tokens_28x28,
            "image_path": a.image_path,
        }
        for a in assets
    ]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"已渲染 {len(assets)} 页至 {Path(args.out).resolve()}（DPI={args.dpi}）：")
        for row in payload:
            print(f"  • {row['page_id']} | {row['size']} | 28px_tok={row['patch_tokens_28x28']} | {row['image_path']}")
    return 0


def _cmd_vision_search(args: argparse.Namespace) -> int:
    from omniloom.models import OmniModelClient
    from omniloom.retrieval.multimodal import AgenticVisualQA, VisualNativeRetriever, load_vision_index

    pages = load_vision_index(args.index)
    with OmniModelClient(env_file=args.env_file) as client:
        retriever = VisualNativeRetriever(pages, model_client=client, cache_dir=args.cache_dir)
        hits, gmm = retriever.search_pages(
            args.query,
            top_k=args.top_k,
            rerank=args.rerank,
            rerank_candidates=max(args.top_k, 5),
            use_gmm=args.gmm,
        )
        ans_text = ""
        if args.ask and hits:
            qa = AgenticVisualQA(client)
            qa_res = qa.answer_pages(args.query, [h.page for h in hits])
            ans_text = qa_res.answer

    payload = {
        "query": args.query,
        "gmm": (
            {"dynamic_k": gmm.dynamic_k, "separation": gmm.separation, "decision_mode": gmm.decision_mode}
            if gmm
            else None
        ),
        "hits": [
            {"rank": i, "page_id": h.page.page_id, "page_num": h.page.page_num, "score": round(h.score, 4), "image_path": h.page.image_path}
            for i, h in enumerate(hits, 1)
        ],
        "answer": ans_text,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        if gmm:
            print(f"[ViDoRAG GMM] dynamic_k={gmm.dynamic_k} | sep={gmm.separation:.4f} ({gmm.decision_mode})")
        for r in payload["hits"]:
            print(f"  [{r['rank']}] {r['page_id']} (p.{r['page_num']}, score={r['score']:.4f}) -> {r['image_path']}")
        if ans_text:
            print(f"\n[VLM 视觉精读回答]\n{ans_text}")
    return 0


def _cmd_vision_tool(args: argparse.Namespace) -> int:
    from omniloom.retrieval.multimodal import VisualPerceptionToolkit

    actions: list[str] = []
    if args.deskew:
        actions.append("deskew")
    if args.enhance:
        actions.append("enhance_contrast")
    plan: dict[str, Any] = {"actions": actions}
    if args.crop:
        coords = [float(x.strip()) for x in args.crop.split(",")]
        if len(coords) != 4:
            raise ValueError("--crop 必须为 4 个归一化坐标：x1,y1,x2,y2")
        actions.append("crop_zoom")
        plan["bbox"] = coords

    res = VisualPerceptionToolkit.execute_plan(args.image, plan, Path(args.out), prefix=args.prefix)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"视觉工具链执行完成 -> {res['enhanced_path']} (angle={res['applied_angle_deg']}°, size={res['final_size']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omniloom-retrieve",
        description="OmniLoom 混合检索、后检索优化与视觉原生多模态检索命令行工具",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. transform
    p_tr = sub.add_parser("transform", help="执行 7+1 预检索查询变换（词法同义/多查询/分解/Step-Back/BRIGHT CoT/HyDE/Self-Query）")
    p_tr.add_argument("query", help="原始用户查询")
    p_tr.add_argument("--mode", choices=["lexical", "multi", "decompose", "step-back", "cot", "hyde", "self-query"], default="lexical")
    p_tr.add_argument("--num", type=int, default=3, help="多查询/分解子问题数")
    p_tr.add_argument("--no-guard", action="store_true", help="关闭 HyDE 私域编号防编造护栏")
    p_tr.add_argument("--max-access", default=None, help="Self-Query 服务端硬注入权限上限（public/internal/confidential）")
    p_tr.add_argument("--env-file", default=None)
    p_tr.add_argument("--json", action="store_true")

    # 2. search
    p_sr = sub.add_parser("search", help="在 JSON 语料清单或 Markdown 目录上执行多路检索")
    p_sr.add_argument("query", help="查询问句")
    p_sr.add_argument("--corpus", required=True, help="JSON 语料文件或 Markdown 目录路径")
    p_sr.add_argument("--mode", choices=["bm25", "ragflow_bm25", "sparse", "dense", "hybrid", "qdrant", "adaptive"], default="ragflow_bm25")
    p_sr.add_argument("--fusion", choices=["rrf", "dbsf", "zscore", "minmax"], default="dbsf")
    p_sr.add_argument("--top-k", type=int, default=5)
    p_sr.add_argument("--filter", default=None, help='过滤条件 JSON（如 \'{"department":"finance"}\'）')
    p_sr.add_argument("--max-access", default=None, help="ACL 最高访问权限")
    p_sr.add_argument("--time-authority", action="store_true", help="叠加指数时间衰减与文档权威度治理")
    p_sr.add_argument("--mmr", action="store_true", help="叠加 WeKnora MMR 多样性去重")
    p_sr.add_argument("--cache-dir", default=None, help="Dense 向量磁盘 SHA-256 缓存目录")
    p_sr.add_argument("--env-file", default=None)
    p_sr.add_argument("--json", action="store_true")

    # 3. rerank
    p_rr = sub.add_parser("rerank", help="执行指令感知精排、三阶段 Reasoning Listwise 或 CRAG 三态置信度门控")
    p_rr.add_argument("query", help="查询问句")
    p_rr.add_argument("--docs", required=True, help="候选文档 JSON 文件或 Markdown 目录")
    p_rr.add_argument("--instruction", default=None, help="Qwen3-Reranker 业务规则指令")
    p_rr.add_argument("--listwise", action="store_true", help="叠加三阶段 Reasoning Listwise 列表推理重排")
    p_rr.add_argument("--crag", action="store_true", help="启用 CRAG 实体锚定三态置信度门控")
    p_rr.add_argument("--high-threshold", type=float, default=0.60)
    p_rr.add_argument("--low-threshold", type=float, default=0.15)
    p_rr.add_argument("--top-k", type=int, default=5)
    p_rr.add_argument("--env-file", default=None)
    p_rr.add_argument("--json", action="store_true")

    # 4. assemble
    p_as = sub.add_parser("assemble", help="执行 5 大上下文压缩或 ContextAssembler（冲突隔离 + MMR + 预算打包 + XML 锚点）")
    p_as.add_argument("query", help="查询问句")
    p_as.add_argument("--docs", required=True, help="候选文档 JSON 文件或 Markdown 目录")
    p_as.add_argument("--compress", choices=["none", "passthrough", "merge", "extractive", "provence", "llm"], default="none")
    p_as.add_argument("--budget", type=int, default=620, help="ContextAssembler 最大 Token 预算")
    p_as.add_argument("--min-score", type=float, default=0.20)
    p_as.add_argument("--mmr-lambda", type=float, default=0.65)
    p_as.add_argument("--keep-ratio", type=float, default=0.45)
    p_as.add_argument("--prune-threshold", type=float, default=0.12)
    p_as.add_argument("--keep-deprecated", action="store_true", help="保留冲突旧版并注入冲突警示（默认自动隔离）")
    p_as.add_argument("--use-embeddings", action="store_true", help="调用 Embedding 执行语义 MMR（默认离线字符去重）")
    p_as.add_argument("--env-file", default=None)
    p_as.add_argument("--json", action="store_true")

    # 5. vision-index
    p_vi = sub.add_parser("vision-index", help="将 PDF 页面渲染为高清 PNG 并导出标准 vision_index.json")
    p_vi.add_argument("pdf", help="源 PDF 文件路径")
    p_vi.add_argument("-o", "--out", required=True, help="输出目录")
    p_vi.add_argument("--dpi", type=int, default=150)
    p_vi.add_argument("--doc-id", default=None)
    p_vi.add_argument("--pages", default=None, help="逗号分隔的 1-based 页码（如 1,3,5）")
    p_vi.add_argument("--json", action="store_true")

    # 6. vision-search
    p_vs = sub.add_parser("vision-search", help="基于 vision_index.json 执行 Qwen3-VL 原生像素检索、GMM 选页与 VLM 问答")
    p_vs.add_argument("query", help="自然语言视觉提问")
    p_vs.add_argument("--index", required=True, help="vision_index.json 路径")
    p_vs.add_argument("--top-k", type=int, default=3)
    p_vs.add_argument("--rerank", action="store_true", help="启用 Qwen3-VL-Reranker 原生视觉交叉精排")
    p_vs.add_argument("--gmm", action="store_true", help="启用 ViDoRAG 双分量 GMM 动态选页")
    p_vs.add_argument("--ask", action="store_true", help="直接将选中页图送入 VLM 生成答案")
    p_vs.add_argument("--cache-dir", default=None, help="页图向量磁盘缓存目录")
    p_vs.add_argument("--env-file", default=None)
    p_vs.add_argument("--json", action="store_true")

    # 7. vision-tool
    p_vt = sub.add_parser("vision-tool", help="Thinking-with-Images 视觉工具箱（自动纠偏 deskew / 水印增强 enhance / 局部裁剪 crop）")
    p_vt.add_argument("image", help="源图像路径")
    p_vt.add_argument("-o", "--out", required=True, help="输出目录")
    p_vt.add_argument("--deskew", action="store_true", help="水平投影方差自动测角纠偏")
    p_vt.add_argument("--enhance", action="store_true", help="消彩噪+保笔画伽马拉伸水印漂白")
    p_vt.add_argument("--crop", default=None, help="归一化裁剪框 x1,y1,x2,y2")
    p_vt.add_argument("--prefix", default="twi")
    p_vt.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "transform":
        return _cmd_transform(args)
    if args.command == "search":
        return _cmd_search(args)
    if args.command == "rerank":
        return _cmd_rerank(args)
    if args.command == "assemble":
        return _cmd_assemble(args)
    if args.command == "vision-index":
        return _cmd_vision_index(args)
    if args.command == "vision-search":
        return _cmd_vision_search(args)
    if args.command == "vision-tool":
        return _cmd_vision_tool(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
