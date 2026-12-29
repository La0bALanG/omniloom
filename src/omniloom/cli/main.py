"""OmniLoom 统一总命令行入口（`omniloom`）。

设计说明：
1. 提供全局诊断（`doctor`）、环境变量模板生成（`init-env`）、版本查看（`--version`）与全栈端到端流水线命令（`ingest` / `search` / `ask`）；
2. 同时支持作为五大子 SDK CLI 的统一调度门面（`omniloom llm|vdb|govern|chunk|retrieve ...`），
   并与五个独立子命令（`omniloom-llm` / `omniloom-vdb` / `omniloom-govern` / `omniloom-chunk` / `omniloom-retrieve`）保持完全一致的调用体验。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omniloom.config import ENV_TEMPLATE, OmniLoomConfig
from omniloom.version import __version__


def _cmd_doctor(args: argparse.Namespace) -> int:
    """全面诊断当前环境：Python、.env 配置、7 大向量库驱动、16+ 文档解析引擎及 LibreOffice。"""
    cfg = OmniLoomConfig.from_env(env_file=args.env_file)
    from omniloom.governance.office_parsers import find_soffice_bin
    from omniloom.stores.registry import list_vector_stores

    stores_info = list_vector_stores()
    report: dict[str, Any] = {
        "omniloom_version": __version__,
        "python_version": sys.version.split()[0],
        "config": cfg.safe_summary(),
        "libreoffice": find_soffice_bin(),
        "vector_stores": [
            {
                "engine": str(s["name"]),
                "available": bool(s["available"]),
                "extra": str(s.get("extra", "")),
                "package": str(s.get("package", "")),
            }
            for s in stores_info
        ],
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print(f"OmniLoom v{__version__} 环境诊断报告（Python {report['python_version']}）")
    print("=" * 72)
    env_p = report["config"]["loaded_env_path"] or "未检测到（运行 `omniloom init-env` 生成模板）"
    print(f"• .env 配置文件 : {env_p}")
    print(
        f"• LLM 模型端点  : {report['config']['llm']['model']} @ "
        f"{report['config']['llm']['base_url']} (key={report['config']['llm']['api_key']})"
    )
    print(
        f"• VLM 视觉端点  : {report['config']['vlm']['model']} @ "
        f"{report['config']['vlm']['base_url']} (key={report['config']['vlm']['api_key']})"
    )
    print(
        f"• SiliconFlow   : emb={report['config']['siliconflow']['embedding_model']} | "
        f"rrk={report['config']['siliconflow']['reranker_model']} "
        f"(key={report['config']['siliconflow']['api_key']})"
    )
    print(
        f"• PaddleOCR API : {report['config']['paddle_ocr']['vl_model']} "
        f"(token={report['config']['paddle_ocr']['token']})"
    )
    print(f"• LibreOffice   : {report['libreoffice'] or '未安装（仅影响 .doc/.ppt/.xls 旧格式与 PPTX 路线 B）'}")
    print("\n向量库驱动就绪状态：")
    for s in report["vector_stores"]:
        tag = "READY" if s["available"] else f'MISSING -> pip install "omniloom[{s["extra"]}]"'
        print(f"  - {s['engine']:<10} : {tag}")
    print("\n独立子 SDK 命令行入口：omniloom-llm | omniloom-vdb | omniloom-govern | omniloom-chunk | omniloom-retrieve")
    return 0


def _cmd_init_env(args: argparse.Namespace) -> int:
    """在当前或指定目录生成 `.env` 配置模板（默认不覆盖已有文件）。"""
    out_path = Path(args.output).expanduser().resolve()
    if out_path.exists() and not args.force:
        print(f"[跳过] 文件已存在：{out_path}（如需覆盖请追加 --force）")
        return 0
    out_path.write_text(ENV_TEMPLATE, encoding="utf-8")
    print(f"[成功] 已生成 OmniLoom 环境变量模板：{out_path}")
    print("请编辑该文件填入你的 OpenAI 兼容模型、硅基流动及百度 PaddleOCR 凭据（切勿提交至 Git）。")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    """端到端一键完成 异构文档治理 → 智能切分 → 向量化 → 多向量库持久化入库。"""
    from omniloom.pipeline import OmniLoomPipeline

    target = Path(args.input).expanduser().resolve()
    if not target.exists():
        print(f"[错误] 输入路径不存在：{target}", file=sys.stderr)
        return 1

    with OmniLoomPipeline(
        workspace_dir=args.workspace,
        vector_engine=args.engine,
        collection_name=args.collection,
        env_file=args.env_file,
        enable_cloud_pdf_first=args.cloud_pdf,
        enable_vlm=args.vlm,
        enable_llm_postprocess=args.llm_postprocess,
        export_vision_index=args.vision_index,
    ) as pipe:
        if target.is_dir():
            results = pipe.ingest_directory(
                target,
                strategy=args.strategy,
                auto_profile=args.auto_profile,
                max_tokens=args.max_tokens,
            )
        else:
            results = [
                pipe.ingest_file(
                    target,
                    strategy=args.strategy,
                    auto_profile=args.auto_profile,
                    max_tokens=args.max_tokens,
                )
            ]

    payload = [
        {
            "source": r.source_path,
            "format": r.detected_format,
            "gov_status": r.governance_status,
            "strategy": r.chunk_strategy,
            "chunks": r.total_chunks,
            "vectors": r.indexed_vectors,
            "validation_passed": r.validation_passed,
        }
        for r in results
    ]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for row in payload:
            print(
                f"✓ {Path(row['source']).name} [{row['format']}] | gov={row['gov_status']} | "
                f"strategy={row['strategy']} | chunks={row['chunks']} | vectors={row['vectors']} | "
                f"gate={'PASS' if row['validation_passed'] else 'WARN'}"
            )
    return 0


def _cmd_search_or_ask(args: argparse.Namespace, *, do_ask: bool) -> int:
    """在已构建的知识库工作空间执行检索或端到端 RAG 溯源问答。"""
    from omniloom.pipeline import OmniLoomPipeline

    filters = json.loads(args.filter) if getattr(args, "filter", None) else None
    with OmniLoomPipeline(
        workspace_dir=args.workspace,
        vector_engine=args.engine,
        collection_name=args.collection,
        env_file=args.env_file,
    ) as pipe:
        if do_ask:
            res = pipe.ask(args.query, top_k=args.top_k, filters=filters, rerank=args.rerank)
            if args.json:
                print(
                    json.dumps(
                        {
                            "question": res.question,
                            "answer": res.answer,
                            "model": res.model,
                            "latency_ms": round(res.latency_ms, 1),
                            "hits": [
                                {
                                    "source": h.source_name,
                                    "page": h.page_num,
                                    "score": round(h.score, 4),
                                    "section": h.section_path,
                                }
                                for h in res.hits
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(f"回答（{res.model or 'custom'}, {res.latency_ms:.0f}ms）：\n{res.answer}\n")
                print("引用证据：")
                for idx, h in enumerate(res.hits, start=1):
                    print(f"  [{idx}] {h.source_name} (p.{h.page_num or '-'}, score={h.score:.4f}) {h.section_path}")
        else:
            hits = pipe.search(args.query, top_k=args.top_k, filters=filters, rerank=args.rerank)
            if args.json:
                print(
                    json.dumps(
                        [
                            {
                                "chunk_id": h.chunk_id,
                                "source": h.source_name,
                                "page": h.page_num,
                                "score": round(h.score, 4),
                                "section": h.section_path,
                                "text": h.display_text[:300],
                            }
                            for h in hits
                        ],
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                for idx, h in enumerate(hits, start=1):
                    print(f"[{idx}] score={h.score:.4f} | {h.source_name} (p.{h.page_num or '-'}) | {h.section_path}")
                    print(f"    {h.display_text[:200].replace(chr(10), ' ')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omniloom",
        description="OmniLoom 全栈 RAG & Agent 基础设施统一命令行工具（同时支持子命令 llm / vdb / govern / chunk）",
    )
    parser.add_argument("--version", action="version", version=f"omniloom {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_doc = sub.add_parser("doctor", help="检查当前环境、.env 配置与全部向量库/解析引擎就绪状态")
    p_doc.add_argument("--env-file", default=None, help="指定 .env 文件路径")
    p_doc.add_argument("--json", action="store_true", help="以 JSON 格式输出诊断报告")

    p_init = sub.add_parser("init-env", help="在当前工程目录生成 .env 配置模板")
    p_init.add_argument("-o", "--output", default=".env", help="输出路径（默认当前目录 .env）")
    p_init.add_argument("--force", action="store_true", help="覆盖已存在的 .env 文件")

    p_ing = sub.add_parser("ingest", help="端到端一键执行 知识治理 → 智能切分 → 向量化 → 多库入库")
    p_ing.add_argument("input", help="输入单文件或目录路径")
    p_ing.add_argument("-w", "--workspace", default="./omniloom_workspace", help="持久化工作空间目录")
    p_ing.add_argument("--engine", default="qdrant", help="向量库引擎（qdrant/milvus/chroma/lancedb/faiss/redis/numpy）")
    p_ing.add_argument("--collection", default="omniloom_kb", help="集合名称")
    p_ing.add_argument("--strategy", default="ir_rechunk", help="切分策略名称（默认 ir_rechunk）")
    p_ing.add_argument("--auto-profile", action="store_true", help="启用 Layer 2 自动文档画像与多模态配方路由")
    p_ing.add_argument("--max-tokens", type=int, default=380, help="单切片最大 Token 预算")
    p_ing.add_argument("--cloud-pdf", action="store_true", help="开启 PaddleOCR-VL 云端版面优先")
    p_ing.add_argument("--vlm", action="store_true", help="开启图表 VLM 视觉理解增强")
    p_ing.add_argument("--llm-postprocess", action="store_true", help="开启 LLM 跨页合表/正文净化")
    p_ing.add_argument("--vision-index", action="store_true", help="同步导出全页视觉索引图")
    p_ing.add_argument("--env-file", default=None, help="指定 .env 文件路径")
    p_ing.add_argument("--json", action="store_true", help="JSON 输出")

    for cmd_name, desc in (
        ("search", "在工作空间知识库中执行语义检索"),
        ("ask", "在工作空间知识库中执行端到端 RAG 溯源问答"),
    ):
        p_q = sub.add_parser(cmd_name, help=desc)
        p_q.add_argument("query", help="自然语言查询或问题")
        p_q.add_argument("-w", "--workspace", default="./omniloom_workspace", help="工作空间目录")
        p_q.add_argument("--engine", default="qdrant", help="向量库引擎")
        p_q.add_argument("--collection", default="omniloom_kb", help="集合名称")
        p_q.add_argument("--top-k", type=int, default=5, help="返回条数")
        p_q.add_argument("--filter", default=None, help='业务标签过滤 JSON（如 \'{"dept":"rd"}\'）')
        p_q.add_argument("--rerank", action="store_true", help="开启硅基流动 Reranker 交叉精排")
        p_q.add_argument("--env-file", default=None, help="指定 .env 文件路径")
        p_q.add_argument("--json", action="store_true", help="JSON 输出")

    # 仅在帮助里展示 5 个子 SDK 路由入口
    sub.add_parser("llm", help="转发至大模型高可用客户端子 CLI（等价 `omniloom-llm`）")
    sub.add_parser("vdb", help="转发至异构向量库子 CLI（等价 `omniloom-vdb`）")
    sub.add_parser("govern", help="转发至文档资产知识治理子 CLI（等价 `omniloom-govern`）")
    sub.add_parser("chunk", help="转发至智能文档切片子 CLI（等价 `omniloom-chunk`）")
    sub.add_parser("retrieve", help="转发至多路检索/后检索精排/视觉多模态子 CLI（等价 `omniloom-retrieve`）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    # 若首参数直接命中五大子 SDK 路由，透传全部剩余参数至对应独立子 CLI
    if args_list:
        first, rest = args_list[0], args_list[1:]
        if first == "llm":
            from omniloom.models.cli import main as sub_main

            return int(sub_main(rest))
        if first == "vdb":
            from omniloom.stores.cli import main as sub_main

            return int(sub_main(rest))
        if first == "govern":
            from omniloom.governance.cli import main as sub_main

            return int(sub_main(rest))
        if first == "chunk":
            from omniloom.chunking.cli import main as sub_main

            return int(sub_main(rest))
        if first == "retrieve":
            from omniloom.retrieval.cli import main as sub_main

            return int(sub_main(rest))

    parser = build_parser()
    parsed = parser.parse_args(args_list)
    if parsed.command == "doctor":
        return _cmd_doctor(parsed)
    if parsed.command == "init-env":
        return _cmd_init_env(parsed)
    if parsed.command == "ingest":
        return _cmd_ingest(parsed)
    if parsed.command == "search":
        return _cmd_search_or_ask(parsed, do_ask=False)
    if parsed.command == "ask":
        return _cmd_search_or_ask(parsed, do_ask=True)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
