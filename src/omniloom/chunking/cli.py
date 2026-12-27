# ==============================================================================
# omniloom/chunking/cli.py
# OmniLoom 智能文档切片、多模态画像、离线双层选型与端到端入库命令行工具（omniloom-chunk）
# 支持全部 7 个子命令：
#   - omniloom-chunk list      : 列出全部 16 种已注册切片策略与 7 套内置配方
#   - omniloom-chunk profile   : Layer 2 文档多模态结构画像与白盒配方推荐（支持导出 recipe.json）
#   - omniloom-chunk benchmark : Layer 3 离线多配方双层基准选型（结构门禁 + 跨模态检索对比 -> 导出最优 recipe.json）
#   - omniloom-chunk chunk     : 支持全部 16 种策略、--recipe 配方或 --auto-profile 切分单文件并过 8 项门禁
#   - omniloom-chunk ingest    : 一键按指定策略、固化 recipe.json 或 --auto-profile 向量化幂等持久化入库
#   - omniloom-chunk search    : 对持久化知识库执行语义检索，自动屏蔽参考文献噪音、回查父块并输出 PDF bbox 溯源
#   - omniloom-chunk status    : 查看当前知识库已入库文档台账与总向量数
# ==============================================================================

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from omniloom.chunking.base import load_default_model_client
from omniloom.chunking.benchmark import ChunkStrategyBenchmarker
from omniloom.chunking.ingestion import SUPPORTED_BACKENDS, IngestionPipeline
from omniloom.chunking.profiler import DocumentProfiler, list_builtin_recipes
from omniloom.chunking.registry import list_chunkers
from omniloom.chunking.schema import SyntheticEvalQuery
from omniloom.config import OmniLoomConfig


def _parse_label_pairs(raw_labels: list[str] | None) -> dict[str, str]:
    """将 ['dept=RD', 'version=V6.4'] 解析为标准业务标签字典。"""
    labels: dict[str, str] = {}
    for item in raw_labels or []:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        if k.strip() and v.strip():
            labels[k.strip()] = v.strip()
    return labels


def _cmd_list() -> int:
    """打印当前 SDK 注册中心内的全部可用切片策略与 Layer 2 内置配方目录。"""
    strategies = list_chunkers()
    print(f"omniloom.chunking 已注册策略总数：{len(strategies)}")
    print(f"{'策略注册名':<24} {'所属家族':<18} {'实现类名':<28} 简介")
    print("-" * 112)
    for item in strategies:
        print(f"{item['name']:<24} {item['family']:<18} {item['class_name']:<28} {item['description']}")

    recipes = list_builtin_recipes()
    print(f"\n内置多模态切片配方总数：{len(recipes)}（可通过 --recipe <配方名|recipe.json> 直接调用）")
    print(f"{'配方名':<22} {'主策略':<14} {'代码策略':<14} {'表格策略':<16} {'公式策略':<16} {'增强层'}")
    print("-" * 102)
    for r in recipes:
        print(
            f"{r['recipe_name']:<22} {r['base_strategy']:<14} {r['code_strategy']:<14} "
            f"{r['table_strategy']:<16} {r['formula_strategy']:<16} {r['enhancement_mode']}"
        )
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    """对单文件或目录运行 Layer 2 文档画像分析，打印白盒推荐依据并可选导出最优 recipe.json。"""
    target = Path(args.input)
    if not target.exists():
        print(f"[错误] 输入路径不存在：{target}", file=sys.stderr)
        return 1

    model_client = None
    if args.use_llm:
        try:
            model_client = load_default_model_client(env_file=args.env_file)
        except Exception as exc:
            print(f"[错误] 启用 --use-llm 需要有效 LLM 配置：{exc}", file=sys.stderr)
            return 1

    profiler = DocumentProfiler(default_max_tokens=args.max_tokens, model_client=model_client, env_file=args.env_file)
    try:
        if target.is_dir():
            files = sorted(
                p
                for p in target.rglob("*.md")
                if p.is_file() and not p.name.startswith("._") and p.name.lower() != "readme.md"
            )
            profiles, rec_recipe, _ = profiler.profile_corpus(files, use_llm=args.use_llm)
        else:
            p_single = profiler.profile(target, use_llm=args.use_llm)
            profiles, rec_recipe = [p_single], p_single.recommended_recipe
    except Exception as exc:
        print(f"[错误] 文档画像失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"[画像完成] 文档数={len(profiles)} | 主推荐配方={rec_recipe.recipe_name} "
        f"(主策略={rec_recipe.base_strategy}, 增强={rec_recipe.enhancement_mode})"
    )
    for p in profiles:
        print(
            f"\n- {p.source_name} | 轨道={p.input_track} | 原型={p.detected_archetype} ({p.diagnosis_source}) | "
            f"总Token={p.total_tokens} | 块数={p.total_blocks} | 标题密度={p.heading_density_per_1k_tokens}/1k"
        )
        print(
            f"  模态分布={p.block_counts} | 超长代码={p.oversized_code_blocks}(max={p.max_code_tokens}, langs={p.code_languages}) | "
            f"表格(简/复)={p.simple_md_tables}/{p.complex_html_tables} | "
            f"公式(超长)={p.block_counts.get('formula', 0)}({p.oversized_formula_blocks}) | 视觉={p.visual_blocks}"
        )
        bp = p.recommended_recipe.block_policy
        print(
            f"  推荐块路由: text={bp.text_strategy}, code={bp.code_strategy}, table={bp.table_strategy}, "
            f"formula={bp.formula_strategy}, visual={bp.visual_strategy}, enhance={p.recommended_recipe.enhancement_mode}"
        )
        for reason in p.rationale:
            print(f"    * {reason}")

    if args.output:
        out_path = rec_recipe.to_json_file(args.output)
        print(f"\n[导出] 推荐切片配方已固化保存至：{out_path}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """对样本知识资产运行离线双层多配方基准选型（结构门禁 + 跨模态检索对比），导出最优 recipe.json。"""
    target = Path(args.input)
    if not target.exists():
        print(f"[错误] 输入样本路径不存在：{target}", file=sys.stderr)
        return 1

    embed_fn = None
    llm_fn = None
    llm_chat_fn = None
    if not args.structural_only or args.synthesize_llm:
        try:
            client = load_default_model_client(env_file=args.env_file)
            if not args.structural_only:
                embed_fn = client.embed_texts
            cfg = OmniLoomConfig.from_env(args.env_file)
            if args.synthesize_llm or cfg.llm_api_key:
                llm_fn = client.llm_text
                llm_chat_fn = client.llm_cached_chat
        except Exception as exc:
            print(
                f"[错误] 加载模型配置失败（若仅需零 API 第一轮结构快筛可加 --structural-only）：{exc}",
                file=sys.stderr,
            )
            return 1

    custom_queries: list[SyntheticEvalQuery] | None = None
    if args.queries:
        q_raw = json.loads(Path(args.queries).read_text(encoding="utf-8"))
        custom_queries = [SyntheticEvalQuery.model_validate(item) for item in q_raw]

    cand_recipes = [r.strip() for r in args.recipes.split(",") if r.strip()] if args.recipes else None
    bench = ChunkStrategyBenchmarker(
        embed_fn=embed_fn,
        llm_fn=llm_fn,
        llm_chat_fn=llm_chat_fn,
        max_embed_tokens=args.max_embed_tokens,
    )
    try:
        report = bench.benchmark(
            docs_or_paths=target,
            candidate_recipes=cand_recipes,
            queries=custom_queries,
            max_queries_per_modality=args.queries_per_modality,
            synthesize_with_llm=args.synthesize_llm,
        )
    except Exception as exc:
        print(f"[错误] 基准选型执行失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"[基准选型完成] 样本={report.dataset_summary['doc_count']} 篇 | 参评配方={len(report.results)} 套 | "
        f"评测题={len(report.queries)} 道 ({report.query_source}) | "
        f"Embedding缓存命中={report.dataset_summary['embed_cache_hits']}/{report.dataset_summary['embed_cache_requests']}"
    )
    print(
        f"\n{'配方名':<22} {'综合总分':>8} {'结构分':>7} {'门禁':<6} {'R@1':>7} {'R@3':>7} "
        f"{'MRR@5':>7} {'AST合法':>8} {'超512率':>8} {'片数':>5} {'LLM':>4}"
    )
    print("-" * 108)
    for row in report.results:
        print(
            f"{row.recipe_name:<22} {row.composite_score:>8.2f} {row.structural_score:>7.1f} "
            f"{('PASS' if row.gate_passed else 'FAIL'):<6} {row.recall_at_1:>6.1%} {row.recall_at_3:>6.1%} "
            f"{row.mrr_at_5:>7.4f} {row.ast_valid_code_ratio:>7.1%} {row.oversized_chunk_ratio:>7.1%} "
            f"{row.total_chunks:>5d} {row.llm_calls:>4d}"
        )
    print(f"\n[胜出推荐] {report.winner_reason}")

    if args.output:
        out_r = report.winner_recipe.to_json_file(args.output)
        print(f"[导出配方] 最优切片配方已固化保存至：{out_r}")
    if args.report:
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"[导出报告] 完整双层对比报告已保存至：{rep_path}")
    return 0


def _cmd_chunk(args: argparse.Namespace) -> int:
    """读取本地文档（.md 或 .content_list.json），执行指定策略/固化配方/自动画像切分并输出 8 项自动化质检报告。"""
    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"[错误] 输入文件不存在：{input_path}", file=sys.stderr)
        return 1

    labels = _parse_label_pairs(args.label)
    # IngestionPipeline 懒初始化向量库与 DocStore，调用 prepare_bundle 零磁盘副作用
    pipe = IngestionPipeline(env_file=args.env_file)
    try:
        doc, chunker, bundle = pipe.prepare_bundle(
            doc_or_path=input_path,
            strategy=args.strategy,
            strategy_kwargs={"max_tokens": args.max_tokens},
            labels=labels or None,
            strict_gate=False,
            recipe=args.recipe,
            auto_profile=args.auto_profile,
        )
    except Exception as exc:
        print(f"[错误] 策略 '{args.strategy}' 执行失败：{exc}", file=sys.stderr)
        return 1
    finally:
        pipe.close()

    report = bundle.validation
    pdf_cnt = sum(1 for c in bundle.vector_chunks if c.metadata.pdf_source_map)
    md_cnt = sum(1 for c in bundle.vector_chunks if c.metadata.md_source_map)
    routing_decisions = dict(getattr(chunker, "last_stats", {}).get("routing_decisions", {}))
    print(
        f"[完成] 文档={doc.source_name} (doc_id={doc.doc_id}) | 策略={bundle.strategy} | "
        f"向量切片={len(bundle.vector_chunks)} | 父块={len(bundle.docstore_parents)}"
    )
    print(
        f"[溯源] IR块数={len(doc.content_list)} | 带MD行号片={md_cnt} | 带PDF坐标片={pdf_cnt} | "
        f"滤除噪声块={bundle.skipped_noise_blocks} | 隔离参考文献/目录片={bundle.isolated_aux_chunks} | 视觉资产={len(bundle.vision_assets)}"
    )
    if routing_decisions:
        print(f"[模态路由账本] {routing_decisions}")
    print(
        f"[质检] passed={report.passed} | P50={report.p50_tokens} tok | P90={report.p90_tokens} tok | "
        f"Max={report.max_tokens} tok | 围栏损={report.unbalanced_code_fences} | 残表={report.broken_table_headers} | "
        f"孤儿标题={report.orphan_headings} | 图文分离={report.broken_visual_bindings} | 注释漏={report.leaked_rag_comments}"
    )
    if report.issues:
        for issue in report.issues[:8]:
            print(f"  - {issue}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        print(f"[导出] 已保存完整切片与质检结果至：{out_path}")

    return 0 if report.passed else 2


def _cmd_ingest(args: argparse.Namespace) -> int:
    """将单份治理文档或目录按指定策略、固化 recipe.json 或自动画像切分、向量化并幂等持久化写入向量库与 DocStore。"""
    target = Path(args.input)
    if not target.exists():
        print(f"[错误] 输入路径不存在：{target}", file=sys.stderr)
        return 1

    labels = _parse_label_pairs(args.label)
    pipe = IngestionPipeline(
        backend=args.backend,
        db_dir=args.db_path,
        collection_name=args.collection,
        env_file=args.env_file,
    )
    try:
        strat_kwargs = {"max_tokens": args.max_tokens}
        if target.is_dir():
            receipts = pipe.ingest_directory(
                dir_path=target,
                strategy=args.strategy,
                strategy_kwargs=strat_kwargs,
                labels=labels or None,
                strict_gate=args.strict_gate,
                recipe=args.recipe,
                auto_profile=args.auto_profile,
            )
        else:
            receipts = [
                pipe.ingest_document(
                    doc_or_path=target,
                    strategy=args.strategy,
                    strategy_kwargs=strat_kwargs,
                    labels=labels or None,
                    strict_gate=args.strict_gate,
                    recipe=args.recipe,
                    auto_profile=args.auto_profile,
                )
            ]
    except Exception as exc:
        print(f"[错误] 入库失败：{exc}", file=sys.stderr)
        return 1
    finally:
        pipe.close()

    print(f"[入库完成] 后端={args.backend} | 存储目录={args.db_path} | 集合={args.collection} | 文档数={len(receipts)}")
    for r in receipts:
        v_ok = (
            r.get("validation", {}).get("passed", True)
            if isinstance(r.get("validation"), dict)
            else r.get("validation_passed", True)
        )
        print(
            f"  - {r['source_name']} (doc_id={r['doc_id']}) | 策略={r['strategy']} | 向量片={r['vector_chunks']} | "
            f"父块={r['docstore_parents']} | PDF坐标片={r.get('pdf_bbox_chunks', 0)} | "
            f"隔离辅助片={r.get('isolated_aux_chunks', 0)} | 质检={v_ok} | 库总向量={r.get('total_vectors_in_store', '-')}"
        )
        if r.get("routing_decisions"):
            print(f"    模态路由={r['routing_decisions']}")
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipts, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[导出] 入库回执已保存至：{out_path}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    """对已持久化知识库执行语义检索，展示排名、相似度、双向溯源坐标及自动回查后的完整生成上下文。"""
    labels_filter = _parse_label_pairs(args.label)
    exclude_roles = () if args.include_aux else ("reference", "toc")
    pipe = IngestionPipeline(
        backend=args.backend,
        db_dir=args.db_path,
        collection_name=args.collection,
        env_file=args.env_file,
    )
    try:
        hits = pipe.search(
            query=args.query,
            top_k=args.top_k,
            exclude_roles=exclude_roles,
            labels_filter=labels_filter or None,
            doc_id_filter=args.doc_id,
            resolve_parent=not args.no_parent_resolve,
        )
    except Exception as exc:
        print(f"[错误] 检索失败：{exc}", file=sys.stderr)
        return 1
    finally:
        pipe.close()

    print(f"[检索完成] 查询='{args.query}' | 后端={args.backend} | 命中={len(hits)} 条 | 排除角色={list(exclude_roles)}")
    for h in hits:
        preview = h.generation_text.replace("\n", " ")[:180]
        print(
            f"\n#{h.rank} [score={h.score:.4f}] {h.source_name} | 策略={h.strategy} | 角色={h.chunk_role} | "
            f"父块回查={'是' if h.resolved_from_docstore else '否'}"
        )
        print(
            f"   路径={h.section_path or '-'} | 页码={h.page_nums or h.page_num or '-'} | "
            f"MD行={h.md_source_map or '-'} | PDF高亮框={len(h.pdf_source_map)} 个 | 视觉资产={len(h.asset_uris)} 个"
        )
        if h.labels:
            print(f"   标签={h.labels}")
        print(f"   上下文预览: {preview}...")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps([h.model_dump() for h in hits], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[导出] 检索结果已保存至：{out_path}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    """输出当前持久化知识库的向量总数与全部已入库文档清单。"""
    pipe = IngestionPipeline(
        backend=args.backend,
        db_dir=args.db_path,
        collection_name=args.collection,
        env_file=args.env_file,
    )
    try:
        total_vecs = pipe._safe_vector_count()
        docs = pipe.list_documents()
    except Exception as exc:
        print(f"[错误] 读取知识库状态失败：{exc}", file=sys.stderr)
        return 1
    finally:
        pipe.close()

    print(
        f"[知识库状态] 后端={args.backend} | 目录={args.db_path} | 集合={args.collection} | "
        f"文档数={len(docs)} | 总向量数={total_vecs}"
    )
    for d in docs:
        print(
            f"  - {d['source_name']} (doc_id={d['doc_id']}) | 策略={d['strategy']} | 向量={d['vector_count']} | "
            f"父块={d['parent_count']} | 视觉={d['vision_asset_count']} | 标签={d['labels']} | 更新={d['updated_at']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """omniloom-chunk CLI 主入口函数（支持单元测试传入自定义 argv）。"""
    parser = argparse.ArgumentParser(
        prog="omniloom-chunk",
        description="OmniLoom 智能文档切片 SDK：16 种多模态切片策略、三层自动画像选型与 7 后端持久化入库 CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 子命令 1：列出所有 16 种已注册切片策略与 7 套内置配方
    subparsers.add_parser("list", help="列出 SDK 中所有 16 种已注册的切片策略与 7 套内置多模态配方")

    # 子命令 2（Layer 2）：文档多模态静态画像与推荐配方导出
    p_prof = subparsers.add_parser("profile", help="Layer 2 文档多模态结构画像与白盒配方推荐（支持导出 recipe.json）")
    p_prof.add_argument("--input", "-i", required=True, help="待画像的 .md/.content_list.json 文件或目录路径")
    p_prof.add_argument("--max-tokens", type=int, default=260, help="判定超长代码块与超长公式块的参照预算")
    p_prof.add_argument("--use-llm", action="store_true", help="可选：在确定性画像上叠加 1 次文档级 LLM 体裁复核")
    p_prof.add_argument("--env-file", default=None, help="可选：显式指定 .env 配置文件路径")
    p_prof.add_argument("--output", "-o", default=None, help="可选：将推荐配方固化保存为 recipe.json")

    # 子命令 3（Layer 3）：离线多配方双层自动基准选型
    p_bench = subparsers.add_parser(
        "benchmark",
        help="Layer 3 离线多配方双层基准选型（结构门禁 + 跨模态检索对比 -> 导出最优 recipe.json）",
    )
    p_bench.add_argument("--input", "-i", required=True, help="抽样评估的样本 .md 文件或目录路径")
    p_bench.add_argument("--recipes", default=None, help="可选：逗号分隔的候选内置配方名（为空时由 Layer 2 画像自动派生）")
    p_bench.add_argument("--queries", default=None, help="可选：人工标注跨模态评测题 JSON 文件路径")
    p_bench.add_argument("--queries-per-modality", type=int, default=2, help="自动合成评测题时每类模态最多生成的题数")
    p_bench.add_argument("--synthesize-llm", action="store_true", help="使用 LLM 从样本各模态块自动合成跨模态评测题")
    p_bench.add_argument("--structural-only", action="store_true", help="仅运行零 API 的第一轮结构质量门禁快筛")
    p_bench.add_argument("--max-embed-tokens", type=int, default=512, help="下游 Embedding 模型安全上限（用于计算越界惩罚）")
    p_bench.add_argument("--env-file", default=None, help="可选：显式指定 .env 配置文件路径")
    p_bench.add_argument("--output", "-o", default=None, help="可选：将综合胜出最优配方固化导出为 best_recipe.json")
    p_bench.add_argument("--report", default=None, help="可选：导出完整双层对比报告 JSON 路径")

    # 子命令 4：执行切分并运行 8 项自动化质量门禁（支持全 16 种策略、--recipe 与 --auto-profile）
    p_chunk = subparsers.add_parser("chunk", help="对本地文档（.md 或 .content_list.json）执行任意策略/配方切分并质检")
    p_chunk.add_argument("--strategy", "-s", default="hybrid_modal", help="策略注册名（默认 hybrid_modal）")
    p_chunk.add_argument("--recipe", "-r", default=None, help="可选：固化 recipe.json 路径或内置配方名（覆盖 --strategy）")
    p_chunk.add_argument("--auto-profile", action="store_true", help="开启 Layer 2 自动文档画像选配方切分")
    p_chunk.add_argument("--input", "-i", required=True, help="待切分的本地文件路径（自动配对伴生 .content_list.json）")
    p_chunk.add_argument("--output", "-o", default=None, help="可选：导出完整切片与质检包 JSON 路径")
    p_chunk.add_argument("--max-tokens", type=int, default=260, help="单片最大 Token 预算（自动映射各策略形参）")
    p_chunk.add_argument("--label", action="append", default=[], help="附加业务标签（格式 key=value，可多次指定）")
    p_chunk.add_argument("--env-file", default=None, help="可选：显式指定 .env 配置文件路径")

    # 子命令 5：端到端一键切分、质检、向量化并持久化入库（支持 --recipe / --auto-profile）
    p_ingest = subparsers.add_parser(
        "ingest",
        help="一键对单文件或目录按策略/固化 recipe.json/自动画像切分、向量化并幂等持久化入库",
    )
    p_ingest.add_argument("--input", "-i", required=True, help="待入库的 .md/.content_list.json 文件或治理目录路径")
    p_ingest.add_argument("--strategy", "-s", default="ir_rechunk", help="切片策略注册名（支持全部 16 种策略）")
    p_ingest.add_argument("--recipe", "-r", default=None, help="可选：固化 recipe.json 路径或内置配方名（优先级高于 --strategy）")
    p_ingest.add_argument("--auto-profile", action="store_true", help="开启 Layer 2 自动文档画像，按每篇文档特征动态选配方入库")
    p_ingest.add_argument("--backend", "-b", default="qdrant", choices=list(SUPPORTED_BACKENDS), help="向量库后端引擎")
    p_ingest.add_argument("--db-path", default="./omniloom_kb", help="本地持久化知识库根目录")
    p_ingest.add_argument("--collection", "-c", default="omniloom_kb", help="向量库集合/表名称")
    p_ingest.add_argument("--max-tokens", type=int, default=260, help="单片最大 Token 预算")
    p_ingest.add_argument("--label", action="append", default=[], help="附加业务标签（格式 key=value，可多次指定）")
    p_ingest.add_argument("--strict-gate", action="store_true", help="开启严格结构质检门禁，发现破损阻断入库")
    p_ingest.add_argument("--env-file", default=None, help="可选：显式指定 .env 配置文件路径")
    p_ingest.add_argument("--output", "-o", default=None, help="可选：导出入库回执 JSON 路径")

    # 子命令 6：对持久化知识库执行检索与父块回查
    p_search = subparsers.add_parser(
        "search",
        help="对持久化知识库执行检索（自动过滤参考文献噪音 + 父块回查 + PDF bbox 溯源）",
    )
    p_search.add_argument("--query", "-q", required=True, help="自然语言查询问题")
    p_search.add_argument("--backend", "-b", default="qdrant", choices=list(SUPPORTED_BACKENDS), help="向量库后端引擎")
    p_search.add_argument("--db-path", default="./omniloom_kb", help="本地持久化知识库根目录")
    p_search.add_argument("--collection", "-c", default="omniloom_kb", help="向量库集合/表名称")
    p_search.add_argument("--top-k", "-k", type=int, default=5, help="返回 Top-K 命中结果")
    p_search.add_argument("--doc-id", default=None, help="可选：限定检索指定 doc_id 文档")
    p_search.add_argument("--label", action="append", default=[], help="业务标签过滤条件（格式 key=value，可多次指定）")
    p_search.add_argument("--include-aux", action="store_true", help="是否放行被隔离的 reference/toc 辅助切片参与召回")
    p_search.add_argument("--no-parent-resolve", action="store_true", help="关闭 DocStore 父块自动回查")
    p_search.add_argument("--env-file", default=None, help="可选：显式指定 .env 配置文件路径")
    p_search.add_argument("--output", "-o", default=None, help="可选：导出结构化检索结果 JSON 路径")

    # 子命令 7：查看知识库已入库文档台账
    p_status = subparsers.add_parser("status", help="查看当前持久化知识库的向量总数与已入库文档台账")
    p_status.add_argument("--backend", "-b", default="qdrant", choices=list(SUPPORTED_BACKENDS), help="向量库后端引擎")
    p_status.add_argument("--db-path", default="./omniloom_kb", help="本地持久化知识库根目录")
    p_status.add_argument("--collection", "-c", default="omniloom_kb", help="向量库集合/表名称")
    p_status.add_argument("--env-file", default=None, help="可选：显式指定 .env 配置文件路径")

    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list()
    if args.command == "profile":
        return _cmd_profile(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "chunk":
        return _cmd_chunk(args)
    if args.command == "ingest":
        return _cmd_ingest(args)
    if args.command == "search":
        return _cmd_search(args)
    if args.command == "status":
        return _cmd_status(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
