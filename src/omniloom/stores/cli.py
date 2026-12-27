"""OmniLoom 异构向量库独立命令行工具（`omniloom-vdb`）。

支持子命令：
- `engines`：列出全部 7 种已注册向量库引擎及当前环境可用状态
- `create`：创建或重建指定引擎的集合/表/索引
- `upsert`：从 JSONL 文件批量导入向量记录
- `search`：执行向量检索（支持 `--filter` JSON 声明式预过滤）
- `delete`：按 `--ids` / `--doc-id` / `--filter` 删除记录
- `stats`：查看集合统计、维度、度量与磁盘占用
- `bench`：一键多引擎同台快速压测并输出 Markdown 表格或 JSON 报告
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from omniloom.contracts import VectorRecord
from omniloom.errors import OmniLoomError
from omniloom.stores.benchmark import VectorStoreBenchmark
from omniloom.stores.registry import create_vector_store, list_vector_stores


def _load_jsonl_records(file_path: str | Path) -> list[VectorRecord]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"输入 JSONL 文件不存在：{path}")
    records: list[VectorRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict) or "id" not in item or "vector" not in item:
                raise ValueError(f"JSONL 第 {line_no} 行格式非法：必须包含 'id' 与 'vector' 字段")
            records.append(
                VectorRecord(
                    id=str(item["id"]),
                    vector=item["vector"],
                    text=str(item.get("text", "")),
                    metadata=dict(item.get("metadata") or {}),
                )
            )
    return records


def _parse_json_arg(raw: str | None, *, name: str) -> Any:
    if raw is None or not raw.strip():
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"参数 {name} 不是合法 JSON：{exc}") from exc


def _cmd_engines(args: argparse.Namespace) -> int:
    rows = list_vector_stores()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print(f"{'引擎':<10} | {'可用':<6} | {'别名':<22} | {'Extra':<10} | 说明")
    print("-" * 96)
    for row in rows:
        avail = "YES" if row["available"] else "NO"
        aliases = ", ".join(row["aliases"]) or "-"
        print(f"{row['name']:<10} | {avail:<6} | {aliases:<22} | {row['extra']:<10} | {row['description']}")
    return 0


def _open_store(args: argparse.Namespace) -> Any:
    extra: dict[str, Any] = {}
    if getattr(args, "url", None):
        extra["url"] = args.url
    if getattr(args, "index_type", None) and args.engine.strip().lower() in ("faiss", "faiss_cpu"):
        extra["index_type"] = args.index_type
    return create_vector_store(
        args.engine,
        path=getattr(args, "path", None),
        collection_name=args.collection,
        dimension=getattr(args, "dim", None),
        metric=getattr(args, "metric", "cosine"),
        **extra,
    )


def _cmd_create(args: argparse.Namespace) -> int:
    with _open_store(args) as store:
        store.create_collection(
            args.collection,
            dimension=args.dim,
            metric=args.metric,
            recreate=args.recreate,
        )
        info = store.stats(args.collection)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_upsert(args: argparse.Namespace) -> int:
    records = _load_jsonl_records(args.input)
    with _open_store(args) as store:
        written = store.upsert(records, collection=args.collection, batch_size=args.batch_size)
        total = store.count(collection=args.collection)
    payload = {
        "engine": args.engine,
        "collection": args.collection,
        "upserted": written,
        "total_count": total,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    q_vec = _parse_json_arg(args.vector, name="--vector")
    if not isinstance(q_vec, list):
        raise ValueError("--vector 必须为 JSON 浮点数组，如 '[0.1, 0.2, 0.3]'")
    flt = _parse_json_arg(args.filter, name="--filter")

    with _open_store(args) as store:
        hits = store.search(q_vec, top_k=args.top_k, filters=flt, collection=args.collection)

    out = [
        {"id": h.id, "score": round(float(h.score), 6), "text": h.text, "metadata": h.metadata}
        for h in hits
    ]
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if not out:
        print("未命中任何符合条件的向量记录。")
        return 0
    for rank, item in enumerate(out, start=1):
        print(f"Top{rank} | id={item['id']} | score={item['score']:.4f} | meta={item['metadata']} | text={item['text'][:80]}")
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    ids = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
    flt = _parse_json_arg(args.filter, name="--filter")
    with _open_store(args) as store:
        deleted = store.delete(ids=ids, filters=flt, doc_id=args.doc_id, collection=args.collection)
        remaining = store.count(collection=args.collection)
    payload = {
        "engine": args.engine,
        "collection": args.collection,
        "deleted": deleted,
        "remaining": remaining,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with _open_store(args) as store:
        info = store.stats(args.collection)
        info["health"] = store.health_check()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    flt = _parse_json_arg(args.filter, name="--filter")
    bench = VectorStoreBenchmark(
        n_docs=args.n_docs,
        n_queries=args.n_queries,
        dim=args.dim,
        top_k=args.top_k,
        metric=args.metric,
        filter_spec=flt,
    )
    report = bench.run(engines)
    if args.output:
        report.save_json(args.output)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.to_markdown_table())
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构建 `omniloom-vdb` 命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="omniloom-vdb",
        description="OmniLoom 异构向量库统一管理与横向压测 CLI（支持 Qdrant / Milvus / Chroma / LanceDB / FAISS / Redis / NumPy）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. engines
    p_eng = sub.add_parser("engines", help="列出全部已注册向量库引擎及当前环境可用状态")
    p_eng.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    p_eng.set_defaults(func=_cmd_engines)

    def _add_common_store_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--engine", "-e", required=True, help="向量库引擎名（numpy/faiss/qdrant/milvus/chroma/lancedb/redis）")
        p.add_argument("--path", "-p", default=None, help="本地持久化目录路径")
        p.add_argument("--url", default=None, help="远端服务 URL（Qdrant/Redis 等）")
        p.add_argument("--collection", "-c", default="default", help="集合/表/索引名称（默认 default）")
        p.add_argument("--metric", default="cosine", choices=["cosine", "ip", "l2"], help="相似度度量（默认 cosine）")

    # 2. create
    p_create = sub.add_parser("create", help="创建或重建向量集合")
    _add_common_store_args(p_create)
    p_create.add_argument("--dim", "-d", type=int, required=True, help="向量维度")
    p_create.add_argument("--recreate", action="store_true", help="若已存在则删除重建")
    p_create.add_argument("--index-type", default="flat", help="FAISS 索引类型（flat/hnsw/ivf_flat/ivf_pq）")
    p_create.set_defaults(func=_cmd_create)

    # 3. upsert
    p_upsert = sub.add_parser("upsert", help="从 JSONL 文件批量导入向量记录")
    _add_common_store_args(p_upsert)
    p_upsert.add_argument("--input", "-i", required=True, help="输入 JSONL 文件路径（每行含 id/vector/text/metadata）")
    p_upsert.add_argument("--batch-size", type=int, default=256, help="分片写入批大小（默认 256）")
    p_upsert.set_defaults(func=_cmd_upsert)

    # 4. search
    p_search = sub.add_parser("search", help="执行向量语义检索与标量预过滤")
    _add_common_store_args(p_search)
    p_search.add_argument("--vector", "-v", required=True, help="JSON 格式查询向量，如 '[0.1, 0.2, ...]'")
    p_search.add_argument("--top-k", "-k", type=int, default=5, help="返回最相似条数（默认 5）")
    p_search.add_argument("--filter", "-f", default=None, help="JSON 格式声明式过滤条件，如 '{\"dept\": \"rd\"}'")
    p_search.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    p_search.set_defaults(func=_cmd_search)

    # 5. delete
    p_del = sub.add_parser("delete", help="按 ID、doc_id 或过滤条件删除记录")
    _add_common_store_args(p_del)
    p_del.add_argument("--ids", default=None, help="逗号分隔的业务主键列表")
    p_del.add_argument("--doc-id", default=None, help="按源文档 doc_id 幂等删除全部切片")
    p_del.add_argument("--filter", "-f", default=None, help="JSON 格式标量过滤条件")
    p_del.set_defaults(func=_cmd_delete)

    # 6. stats
    p_stats = sub.add_parser("stats", help="查看集合统计信息与健康检查状态")
    _add_common_store_args(p_stats)
    p_stats.add_argument("--json", action="store_true", help="以 JSON 格式输出（默认即为 JSON）")
    p_stats.set_defaults(func=_cmd_stats)

    # 7. bench
    p_bench = sub.add_parser("bench", help="对多个向量库引擎执行同集快速横向压测")
    p_bench.add_argument("--engines", default="numpy,faiss,qdrant", help="逗号分隔的待压测引擎列表")
    p_bench.add_argument("--n-docs", type=int, default=500, help="合成文档条数（默认 500）")
    p_bench.add_argument("--n-queries", type=int, default=20, help="合成查询条数（默认 20）")
    p_bench.add_argument("--dim", type=int, default=64, help="向量维度（默认 64）")
    p_bench.add_argument("--top-k", type=int, default=10, help="Recall@K 的 K 值（默认 10）")
    p_bench.add_argument("--metric", default="cosine", choices=["cosine", "ip", "l2"], help="相似度度量")
    p_bench.add_argument("--filter", default=None, help="JSON 格式过滤条件（默认 dept=rd & effective_year>=2025）")
    p_bench.add_argument("--output", "-o", default=None, help="可选压测报告 JSON 落盘路径")
    p_bench.add_argument("--json", action="store_true", help="终端直接输出 JSON 报告")
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    """`omniloom-vdb` 命令行主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OmniLoomError, ValueError, FileNotFoundError) as exc:
        print(f"[omniloom-vdb ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
