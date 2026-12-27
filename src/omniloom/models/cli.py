"""OmniLoom 大模型 SDK 独立命令行入口（``omniloom-llm``）。

支持子命令：
- ``init-env``：在当前工程目录生成 `.env` 配置模板（默认不覆盖已有文件）；
- ``doctor``：脱敏诊断 `.env` 加载状态、四类服务端点配置，并支持 ``--ping`` 真实连通性探针；
- ``chat``：调用 OpenAI 兼容大语言模型（支持 ``--stream`` 流式、``--thinking`` 深度思考、``--json``）；
- ``vlm``：调用 OpenAI 兼容多模态视觉模型解读单张或多张图片；
- ``embed``：调用硅基流动文本向量化，输出维度、L2 范数与余弦相似度矩阵；
- ``rerank``：调用硅基流动交叉精排模型对候选文档按相关性排序；
- ``ocr``：调用百度 PaddleOCR 官方异步接口解析 PDF/图片并导出 Markdown。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.config import ENV_TEMPLATE, OmniLoomConfig
from omniloom.errors import OmniLoomError
from omniloom.models.client import OmniModelClient
from omniloom.models.siliconflow import cosine_similarity


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omniloom-llm",
        description="OmniLoom 大模型通用 API 高可用调用 CLI（OpenAI 兼容 LLM/VLM + 硅基流动 + 百度 PaddleOCR）",
    )
    parser.add_argument("--debug", action="store_true", help="发生异常时打印完整 Python 调用栈")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. init-env
    p_init = sub.add_parser("init-env", help="在当前目录（或指定路径）生成 .env 环境变量模板，默认不覆盖已有文件")
    p_init.add_argument("-o", "--output", default=".env", help="输出文件路径（默认当前目录下 .env）")
    p_init.add_argument("--force", action="store_true", help="强制覆盖已存在的 .env 文件")

    # 2. doctor
    p_doc = sub.add_parser("doctor", help="脱敏诊断当前环境变量配置与可选真实连通性检查")
    p_doc.add_argument("--env-file", default=None, help="显式指定 .env 文件路径")
    p_doc.add_argument("--ping", action="store_true", help="向当前配置的 LLM 端点发起一次最小连通性测试")
    p_doc.add_argument("--json", dest="as_json", action="store_true", help="以 JSON 格式输出诊断报告")

    # 3. chat
    p_chat = sub.add_parser("chat", help="调用 OpenAI 兼容大语言模型进行对话")
    p_chat.add_argument("prompt", nargs="?", default=None, help="用户提问文本（也可通过 --prompt 传入）")
    p_chat.add_argument("--prompt", dest="prompt_opt", default=None, help="用户提问文本")
    p_chat.add_argument("--system", default=None, help="可选系统提示词")
    p_chat.add_argument("--model", default=None, help="指定模型名称（覆盖环境变量默认值）")
    p_chat.add_argument("--temperature", type=float, default=0.0, help="采样温度（默认 0.0）")
    p_chat.add_argument("--max-tokens", type=int, default=1024, help="最大生成 Token 数（默认 1024）")
    p_chat.add_argument("--stream", action="store_true", help="开启流式增量输出")
    p_chat.add_argument("--thinking", action="store_true", help="开启深度思考思维链模式")
    p_chat.add_argument("--json", dest="as_json", action="store_true", help="以结构化 JSON 输出响应与用量")
    p_chat.add_argument("--env-file", default=None, help="显式指定 .env 文件路径")

    # 4. vlm
    p_vlm = sub.add_parser("vlm", help="调用 OpenAI 兼容多模态视觉模型识别本地图片或公网图 URL")
    p_vlm.add_argument("prompt", help="针对图片的提问或提取指令")
    p_vlm.add_argument("-i", "--image", action="append", required=True, help="图片路径或 URL（可重复传多张图）")
    p_vlm.add_argument("--system", default=None, help="可选系统提示词")
    p_vlm.add_argument("--model", default=None, help="指定视觉模型名称")
    p_vlm.add_argument("--temperature", type=float, default=0.0, help="采样温度（默认 0.0）")
    p_vlm.add_argument("--max-tokens", type=int, default=1024, help="最大生成 Token 数")
    p_vlm.add_argument("--thinking", action="store_true", help="开启深度思考模式")
    p_vlm.add_argument("--json", dest="as_json", action="store_true", help="以结构化 JSON 输出")
    p_vlm.add_argument("--env-file", default=None, help="显式指定 .env 文件路径")

    # 5. embed
    p_emb = sub.add_parser("embed", help="调用硅基流动文本向量化，输出维度、L2 范数与余弦相似度")
    p_emb.add_argument("texts", nargs="+", help="待向量化的一条或多条文本")
    p_emb.add_argument("--model", default=None, help="指定 Embedding 模型名")
    p_emb.add_argument("--dimensions", type=int, default=None, help="MRL 目标降维维度（如 512 / 1024）")
    p_emb.add_argument("--instruction", default=None, help="可选查询指令前缀（适配 Qwen3-Embedding）")
    p_emb.add_argument("--no-normalize", action="store_true", help="禁用 L2 单位归一化")
    p_emb.add_argument("--json", dest="as_json", action="store_true", help="以结构化 JSON 输出")
    p_emb.add_argument("--env-file", default=None, help="显式指定 .env 文件路径")

    # 6. rerank
    p_rrk = sub.add_parser("rerank", help="调用硅基流动 Reranker 对候选文档执行交叉精排")
    p_rrk.add_argument("-q", "--query", required=True, help="检索查询词")
    p_rrk.add_argument("-d", "--doc", dest="docs", action="append", default=[], help="候选文档（可重复传入多条）")
    p_rrk.add_argument("extra_docs", nargs="*", help="位置参数形式的候选文档")
    p_rrk.add_argument("--top-n", type=int, default=5, help="返回精排前 N 条结果（默认 5）")
    p_rrk.add_argument("--model", default=None, help="指定 Reranker 模型名")
    p_rrk.add_argument("--json", dest="as_json", action="store_true", help="以结构化 JSON 输出")
    p_rrk.add_argument("--env-file", default=None, help="显式指定 .env 文件路径")

    # 7. ocr
    p_ocr = sub.add_parser("ocr", help="调用百度 PaddleOCR 官方异步 API 解析 PDF/图片并导出 Markdown")
    p_ocr.add_argument("source", help="本地 PDF/图片路径或公网 URL")
    p_ocr.add_argument("--model", default=None, help="主解析模型（默认 PaddleOCR-VL-1.8）")
    p_ocr.add_argument("--fallback-model", default=None, help="队列拥堵时自动降级模型（默认 PP-StructureV3）")
    p_ocr.add_argument("--output-dir", default=None, help="逐页 Markdown 导出目录")
    p_ocr.add_argument("-o", "--output", default=None, help="合并后的整篇 Markdown 输出文件路径")
    p_ocr.add_argument("--poll-interval", type=float, default=3.0, help="状态轮询间隔（秒）")
    p_ocr.add_argument("--pending-fallback", type=float, default=25.0, help="排队超过该秒数自动降级（秒）")
    p_ocr.add_argument("--max-wait", type=float, default=180.0, help="单作业最大等待时长（秒）")
    p_ocr.add_argument("--json", dest="as_json", action="store_true", help="以结构化 JSON 输出解析摘要")
    p_ocr.add_argument("--env-file", default=None, help="显式指定 .env 文件路径")

    return parser


def _cmd_init_env(args: argparse.Namespace) -> int:
    target = Path(args.output).expanduser()
    if target.exists() and not args.force:
        print(
            f"[提示] 目标文件已存在且未指定 --force，已跳过写入以保护现有密钥：{target.resolve()}",
            file=sys.stderr,
        )
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ENV_TEMPLATE, encoding="utf-8")
    print(f"[成功] 已生成 OmniLoom 配置模板：{target.resolve()}")
    print("请编辑该文件填写真实 API Key，并确保 `.env` 已加入 `.gitignore`。")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = OmniLoomConfig.from_env(env_file=args.env_file)
    report: dict[str, Any] = {
        "config": cfg.safe_summary(),
        "ready": {
            "llm": bool(cfg.llm_api_key),
            "vlm": bool(cfg.vlm_api_key),
            "siliconflow": bool(cfg.siliconflow_api_key),
            "paddle_ocr": bool(cfg.paddle_ocr_token),
        },
    }

    if args.ping:
        with OmniModelClient(config=cfg) as client:
            resp = client.chat(
                [{"role": "user", "content": "请回复 OK"}],
                max_tokens=16,
                temperature=0.0,
                use_cache=False,
            )
            report["ping"] = {
                "ok": True,
                "model": resp.model,
                "latency_ms": resp.latency_ms,
                "reply_preview": resp.content.strip()[:60],
            }

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        summary = report["config"]
        ready = report["ready"]
        print("=== OmniLoom 模型配置诊断（全字段脱敏） ===")
        print(f"已加载 .env   : {summary['loaded_env_path'] or '（未检测到 .env，仅读取系统环境变量）'}")
        print(
            f"1. LLM        : {'READY' if ready['llm'] else 'MISSING'} | "
            f"model={summary['llm']['model']} | base_url={summary['llm']['base_url']} | "
            f"key={summary['llm']['api_key']} | fallbacks={summary['llm']['fallbacks']}"
        )
        print(
            f"2. VLM        : {'READY' if ready['vlm'] else 'MISSING'} | "
            f"model={summary['vlm']['model']} | base_url={summary['vlm']['base_url']} | "
            f"key={summary['vlm']['api_key']}"
        )
        print(
            f"3. SiliconFlow: {'READY' if ready['siliconflow'] else 'MISSING'} | "
            f"emb={summary['siliconflow']['embedding_model']} | "
            f"rerank={summary['siliconflow']['reranker_model']} | "
            f"key={summary['siliconflow']['api_key']}"
        )
        print(
            f"4. PaddleOCR  : {'READY' if ready['paddle_ocr'] else 'MISSING'} | "
            f"vl={summary['paddle_ocr']['vl_model']} | struct={summary['paddle_ocr']['structure_model']} | "
            f"token={summary['paddle_ocr']['token']}"
        )
        if "ping" in report:
            p = report["ping"]
            print(f"5. LLM Ping   : OK | model={p['model']} | {p['latency_ms']:.1f}ms | 回复={p['reply_preview']!r}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    prompt = args.prompt_opt or args.prompt
    if not prompt:
        print("[错误] 请提供提问内容，例如：omniloom-llm chat \"什么是 RAG？\"", file=sys.stderr)
        return 2

    messages: list[dict[str, Any]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})

    with OmniModelClient(env_file=args.env_file) as client:
        if args.stream:
            with client.stream_chat(
                messages,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                enable_thinking=args.thinking,
            ) as stream:
                for chunk in stream:
                    if not args.as_json:
                        if args.thinking and chunk.reasoning_content:
                            print(chunk.reasoning_content, end="", flush=True)
                        if chunk.content:
                            print(chunk.content, end="", flush=True)
                if not args.as_json:
                    print()
            out = stream.outcome
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "content": out.content,
                            "reasoning_content": out.reasoning_content,
                            "model": out.model,
                            "latency_ms": round(out.latency_ms, 2),
                            "ttft_ms": round(out.ttft_ms, 2) if out.ttft_ms is not None else None,
                            "prompt_tokens": out.prompt_tokens,
                            "completion_tokens": out.completion_tokens,
                            "cost_usd": out.cost_usd,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            return 0

        resp = client.chat(
            messages,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            enable_thinking=args.thinking,
        )
        if args.as_json:
            print(
                json.dumps(
                    {
                        "content": resp.content,
                        "reasoning_content": resp.reasoning_content,
                        "model": resp.model,
                        "latency_ms": resp.latency_ms,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "cache_hit_tokens": resp.cache_hit_tokens,
                        "cost_usd": resp.cost_usd,
                        "cached": resp.cached,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            if args.thinking and resp.reasoning_content:
                print(f"[思考过程]\n{resp.reasoning_content}\n")
            print(resp.content)
    return 0


def _cmd_vlm(args: argparse.Namespace) -> int:
    with OmniModelClient(env_file=args.env_file) as client:
        resp = client.chat_with_images(
            prompt=args.prompt,
            images=args.image,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            enable_thinking=args.thinking,
            system_prompt=args.system,
        )
        if args.as_json:
            print(
                json.dumps(
                    {
                        "content": resp.content,
                        "model": resp.model,
                        "latency_ms": resp.latency_ms,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "cost_usd": resp.cost_usd,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(resp.content)
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    with OmniModelClient(env_file=args.env_file) as client:
        mat = client.embed_texts(
            args.texts,
            dimensions=args.dimensions,
            normalize=not args.no_normalize,
            model=args.model,
            instruction=args.instruction,
        )
        norms = [round(float(np.linalg.norm(row.astype(np.float64))), 6) for row in mat]
        sim_first: list[float] | None = None
        if len(args.texts) >= 2 and not args.no_normalize:
            sim_first = [round(float(x), 4) for x in cosine_similarity(mat[0], mat).tolist()]

        report = {
            "model": args.model or client.config.embedding_model,
            "count": int(mat.shape[0]),
            "dimension": int(mat.shape[1]) if mat.ndim == 2 else 0,
            "dtype": str(mat.dtype),
            "normalized": not args.no_normalize,
            "norms": norms,
            "similarity_to_first": sim_first,
        }
        if args.as_json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(
                f"[Embedding OK] model={report['model']} | shape=({report['count']}, {report['dimension']}) "
                f"| dtype={report['dtype']} | norms={norms}"
            )
            if sim_first is not None:
                print(f"与首条文本的余弦相似度：{sim_first}")
    return 0


def _cmd_rerank(args: argparse.Namespace) -> int:
    docs = [*args.docs, *args.extra_docs]
    if not docs:
        print("[错误] 请至少传入一条候选文档（通过 --doc 或位置参数）。", file=sys.stderr)
        return 2

    with OmniModelClient(env_file=args.env_file) as client:
        items = client.rerank(
            query=args.query,
            documents=docs,
            top_n=args.top_n,
            model=args.model,
            return_documents=True,
        )
        if args.as_json:
            print(
                json.dumps(
                    [{"index": it.index, "score": round(it.score, 6), "document": it.document} for it in items],
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"[Rerank OK] query={args.query!r} | top_n={len(items)}")
            for rank, it in enumerate(items, start=1):
                print(f"  #{rank} [idx={it.index}] score={it.score:.4f} | {it.document}")
    return 0


def _cmd_ocr(args: argparse.Namespace) -> int:
    with OmniModelClient(env_file=args.env_file) as client:
        res = client.parse_with_paddle_ocr(
            args.source,
            model=args.model,
            fallback_model=args.fallback_model,
            output_dir=args.output_dir,
            poll_interval_s=args.poll_interval,
            pending_fallback_s=args.pending_fallback,
            max_wait_s=args.max_wait,
        )
        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(res.full_markdown, encoding="utf-8")

        if args.as_json:
            print(
                json.dumps(
                    {
                        "job_id": res.job_id,
                        "model": res.model,
                        "fallback_triggered": res.fallback_triggered,
                        "page_count": len(res.pages),
                        "elapsed_ms": res.elapsed_ms,
                        "markdown_length": len(res.full_markdown),
                        "output_file": str(Path(args.output).resolve()) if args.output else None,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            fb_note = "（已自动降级）" if res.fallback_triggered else ""
            print(
                f"[PaddleOCR OK] model={res.model}{fb_note} | job_id={res.job_id} "
                f"| pages={len(res.pages)} | {res.elapsed_ms:.1f}ms"
            )
            if args.output:
                print(f"已导出合并 Markdown 至：{Path(args.output).resolve()}")
            else:
                print("\n" + res.full_markdown)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """``omniloom-llm`` 命令行主入口函数。"""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    handlers = {
        "init-env": _cmd_init_env,
        "doctor": _cmd_doctor,
        "chat": _cmd_chat,
        "vlm": _cmd_vlm,
        "embed": _cmd_embed,
        "rerank": _cmd_rerank,
        "ocr": _cmd_ocr,
    }
    handler = handlers[args.command]
    try:
        return handler(args)
    except OmniLoomError as exc:
        if args.debug:
            raise
        print(f"[OmniLoom 错误 · {exc.code}] {exc.message}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        if args.debug:
            raise
        print(f"[文件不存在] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[已中断] 用户手动取消操作。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
