"""OmniLoom 文档资产知识治理独立命令行工具（`omniloom-govern`）。

提供五大核心子命令：
1. `omniloom-govern file <path> -o <out_dir>`：单文件端到端治理（支持 `--cloud-pdf`、`--vlm`、`--llm-postprocess`、`--vision-index`、`--env-file`、`--max-pages`、`--json`）；
2. `omniloom-govern dir <input_dir> -o <out_dir>`：目录批量六阶段治理（自动锁文件拦截、魔数识真、SHA-256 去重、SimHash 近重复与审计清单）；
3. `omniloom-govern detect <path>`：二进制魔数 + ZIP 容器真实格式探测与伪造后缀识破；
4. `omniloom-govern audit <governed_dir>`：对已治理资产目录执行全面质量门禁审计（Frontmatter、围栏、图片断链、`content_list.json`）；
5. `omniloom-govern formats`：列出全部支持的 16+ 异构格式、多引擎回退链及当前运行环境可选依赖 / LibreOffice 就绪状态。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from omniloom.errors import OmniLoomError

from .file_detector import SUPPORTED_FORMAT_REGISTRY, detect_file_info
from .models import GovernanceConfig
from .office_parsers import find_soffice_bin
from .pipeline import KnowledgeGovernancePipeline


def _add_common_governance_flags(parser: argparse.ArgumentParser) -> None:
    """为 `file` 与 `dir` 子命令挂载统一的治理配置开关。"""
    parser.add_argument(
        "-o",
        "--out-dir",
        type=str,
        default="governed_out",
        help="治理产物统一输出目录（默认：./governed_out）",
    )
    parser.add_argument(
        "--cloud-pdf",
        action="store_true",
        help="启用百度 PaddleOCR-VL 云端版面大模型优先路由（PDF/PPTX/高难 DOCX）",
    )
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="启用多模态 VLM 视觉模型为图表与独立图片生成高密度检索摘要",
    )
    parser.add_argument(
        "--llm-postprocess",
        action="store_true",
        help="启用鲁棒 LLM 结构化后处理（跨页表格续行合并 + HTML 零幻觉正文净化）",
    )
    parser.add_argument(
        "--vision-index",
        action="store_true",
        help="为 PDF / PPTX 同步导出全页视觉 PNG 与 vision_index.json（对接多模态视觉检索）",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="显式指定 .env 环境变量配置文件路径（纯离线模式无需提供）",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="限制单文档最大解析页数/幻灯片数（保护超大文档内存与耗时）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="单文档 ExecutionLease 超时预算秒数（默认：180.0）",
    )
    parser.add_argument(
        "--fetch-remote-images",
        action="store_true",
        help="允许 HTML 解析器启用带 SSRF 防护的正文外链图片抓取（默认离线关闭）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以机器可读 JSON 格式输出完整执行报告",
    )


def _check_formats_readiness() -> dict[str, Any]:
    """检测全部 16+ 支持格式及当前运行环境可选依赖与 LibreOffice 的就绪状态。"""
    soffice_bin = find_soffice_bin()
    items: list[dict[str, Any]] = []
    for entry in SUPPORTED_FORMAT_REGISTRY:
        missing_deps = [
            mod for mod in entry["optional_deps"] if importlib.util.find_spec(mod) is None
        ]
        soffice_ok = (not entry["needs_soffice"]) or bool(soffice_bin)
        ready = (len(missing_deps) == 0) and soffice_ok
        items.append(
            {
                "format": entry["format"],
                "extensions": entry["extensions"],
                "category": entry["category"],
                "parsers": entry["parsers"],
                "ready": ready,
                "missing_deps": missing_deps,
                "needs_soffice": entry["needs_soffice"],
                "soffice_available": bool(soffice_bin),
            }
        )
    return {
        "total_formats": len(items),
        "ready_formats": sum(1 for x in items if x["ready"]),
        "soffice_path": soffice_bin or None,
        "formats": items,
    }


def _cmd_file(args: argparse.Namespace) -> int:
    """执行 `omniloom-govern file` 单文件端到端治理子命令。"""
    target = Path(args.path).expanduser()
    if not target.exists():
        msg = f"目标文件不存在：{target}"
        if args.as_json:
            print(json.dumps({"error": msg}, ensure_ascii=False, indent=2))
        else:
            print(f"[错误] {msg}", file=sys.stderr)
        return 1

    cfg = GovernanceConfig(
        output_dir=Path(args.out_dir),
        enable_cloud_pdf_first=bool(args.cloud_pdf),
        enable_vlm=bool(args.vlm),
        enable_llm_postprocess=bool(args.llm_postprocess),
        export_vision_index=bool(args.vision_index),
        lease_timeout_s=float(args.timeout),
        max_pages=args.max_pages,
        fetch_remote_images=bool(args.fetch_remote_images),
        env_file=args.env_file,
    )
    pipeline = KnowledgeGovernancePipeline(config=cfg)
    res = pipeline.govern_file(target, output_dir=cfg.output_dir)
    summary = res.to_summary_dict()

    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("=" * 88)
        print(f"OmniLoom 单文件知识治理 | 文件：{target.name}")
        print(f"真实格式 ：{res.doc_type} | 状态：{res.governance_status} | 耗时：{res.elapsed_seconds:.3f}s")
        print(f"引擎轨迹 ：{' -> '.join(res.parser_chain_trace)}")
        if res.output_md_path:
            print(f"同构 MD  ：{cfg.output_dir / res.output_md_path}")
        if res.content_list_path:
            print(f"结构清单 ：{cfg.output_dir / res.content_list_path}（共 {res.total_blocks} 块）")
        if res.vision_index_manifest:
            print(f"视觉索引 ：{cfg.output_dir / res.vision_index_manifest}")
        if res.assets_dir:
            print(f"视觉资产 ：{cfg.output_dir / res.assets_dir}（MD5 去重节省 {res.asset_dedup_saved} 次）")
        print(f"质量门禁 ：{'[PASS] 零告警' if not res.quality_issues else res.quality_issues}")
        print("=" * 88)
    return 0 if res.governance_status in {"ok", "skipped_empty", "skipped_lock", "skipped_duplicate"} else 1


def _cmd_dir(args: argparse.Namespace) -> int:
    """执行 `omniloom-govern dir` 目录批量治理子命令。"""
    src_dir = Path(args.input_dir).expanduser()
    if not src_dir.exists() or not src_dir.is_dir():
        msg = f"目标目录不存在或不是目录：{src_dir}"
        if args.as_json:
            print(json.dumps({"error": msg}, ensure_ascii=False, indent=2))
        else:
            print(f"[错误] {msg}", file=sys.stderr)
        return 1

    cfg = GovernanceConfig(
        output_dir=Path(args.out_dir),
        enable_cloud_pdf_first=bool(args.cloud_pdf),
        enable_vlm=bool(args.vlm),
        enable_llm_postprocess=bool(args.llm_postprocess),
        export_vision_index=bool(args.vision_index),
        lease_timeout_s=float(args.timeout),
        max_pages=args.max_pages,
        simhash_threshold=int(args.simhash_threshold),
        fetch_remote_images=bool(args.fetch_remote_images),
        env_file=args.env_file,
    )
    pipeline = KnowledgeGovernancePipeline(config=cfg)
    summary = pipeline.govern_directory(src_dir, output_dir=cfg.output_dir)

    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("=" * 88)
        print(f"OmniLoom 批量知识治理完成 | 输入目录：{src_dir} -> 输出目录：{cfg.output_dir}")
        print(
            f"扫描总计：{summary['total_scanned']} | 成功：{summary['succeeded']} | "
            f"重复拦截：{summary['skipped_duplicate']} | 锁文件拦截：{summary['skipped_lock']} | "
            f"空文件拦截：{summary['skipped_empty']} | 失败：{summary['failed']}"
        )
        print(
            f"魔数纠偏：{summary['spoofed_extensions_caught']} | 资产去重节省：{summary['total_asset_dedup_saved']} | "
            f"覆盖格式：{', '.join(summary['formats_covered']) or '-'}"
        )
        print(f"审计清单：{Path(args.out_dir) / 'governance_manifest.json'}")
        print("=" * 88)
    return 0 if summary["failed"] == 0 else 1


def _cmd_detect(args: argparse.Namespace) -> int:
    """执行 `omniloom-govern detect` 魔数探测与安全安检子命令。"""
    info = detect_file_info(args.path)
    if args.as_json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        if not info["exists"]:
            print(f"[错误] 文件不存在：{info['path']}", file=sys.stderr)
            return 1
        spoof_str = "是（已识破伪造后缀！）" if info["is_spoofed"] else "否"
        print(f"文件名称 ：{info['file_name']} ({info['size_bytes']} bytes)")
        print(f"声明后缀 ：{info['extension']}")
        print(f"真实格式 ：{info['detected_type']} ({info['detect_detail']})")
        print(f"后缀伪造 ：{spoof_str}")
        print(f"Office锁 ：{'是' if info['is_office_lock'] else '否'}")
        print(f"安全文件名：{'通过' if info['filename_safe'] else info['filename_issue']}")
    return 0 if info["exists"] else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    """执行 `omniloom-govern audit` 已治理目录质量门禁审计子命令。"""
    target_dir = Path(args.governed_dir).expanduser()
    if not target_dir.exists() or not target_dir.is_dir():
        msg = f"待审计目录不存在：{target_dir}"
        if args.as_json:
            print(json.dumps({"error": msg}, ensure_ascii=False, indent=2))
        else:
            print(f"[错误] {msg}", file=sys.stderr)
        return 1

    report = KnowledgeGovernancePipeline.audit_directory(target_dir)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=" * 88)
        print(f"OmniLoom 治理资产质量门禁审计 | 目录：{report['governed_dir']}")
        print(
            f"审计文档：{report['total_docs']} 份 | 通过：{report['passed_docs']} 份 | "
            f"告警：{report['failed_docs']} 份 | 通过率：{report['pass_rate']:.2f}%"
        )
        for item in report["files"]:
            tag = "[PASS]" if item["passed"] else "[WARN]"
            extra = "" if item["passed"] else f" -> {item['issues']}"
            print(f"  {tag} {item['md_path']} (blocks={item['block_count']}, imgs={item['local_image_links']}){extra}")
        print("=" * 88)
    return 0 if report["failed_docs"] == 0 else 1


def _cmd_formats(args: argparse.Namespace) -> int:
    """执行 `omniloom-govern formats` 支持格式矩阵与环境就绪自检子命令。"""
    info = _check_formats_readiness()
    if args.as_json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print("=" * 96)
        print(
            f"OmniLoom 知识治理支持格式矩阵（共 {info['total_formats']} 类，"
            f"当前环境就绪 {info['ready_formats']}/{info['total_formats']}）"
        )
        print(f"LibreOffice (soffice)：{info['soffice_path'] or '未检测到（旧版 .doc/.ppt/.xls 与视觉路线 B 将自动降级）'}")
        print("-" * 96)
        for item in info["formats"]:
            status = "[READY]" if item["ready"] else "[DEGRADED]"
            exts = "/".join(item["extensions"])
            miss = f" (缺少: {','.join(item['missing_deps'])})" if item["missing_deps"] else ""
            print(f"  {status:<10} {item['format']:<6} {exts:<24} | {item['category']:<10} | {item['parsers'][0]}{miss}")
        print("=" * 96)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构建 `omniloom-govern` 命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="omniloom-govern",
        description="OmniLoom 企业级全格式文档资产知识治理命令行工具（支持 16+ 异构格式收敛为同构 Markdown + content_list.json）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_file = sub.add_parser("file", help="对单个本地文件执行端到端知识治理")
    p_file.add_argument("path", type=str, help="待治理源文件路径")
    _add_common_governance_flags(p_file)
    p_file.set_defaults(handler=_cmd_file)

    p_dir = sub.add_parser("dir", help="对整个目录执行六阶段批量治理与去重审计")
    p_dir.add_argument("input_dir", type=str, help="待治理原始文档根目录")
    _add_common_governance_flags(p_dir)
    p_dir.add_argument(
        "--simhash-threshold",
        type=int,
        default=3,
        help="64-bit SimHash 近重复检测汉明距离阈值（默认：3）",
    )
    p_dir.set_defaults(handler=_cmd_dir)

    p_detect = sub.add_parser("detect", help="执行二进制魔数真实格式探测与伪造后缀检测")
    p_detect.add_argument("path", type=str, help="待探测文件路径")
    p_detect.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 格式输出探测结果")
    p_detect.set_defaults(handler=_cmd_detect)

    p_audit = sub.add_parser("audit", help="对已治理目录执行自动化质量门禁审计")
    p_audit.add_argument("governed_dir", type=str, help="已治理输出目录路径")
    p_audit.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 格式输出审计报告")
    p_audit.set_defaults(handler=_cmd_audit)

    p_formats = sub.add_parser("formats", help="列出全部支持的 16+ 异构格式及当前环境解析器就绪状态")
    p_formats.add_argument("--json", action="store_true", dest="as_json", help="以 JSON 格式输出格式矩阵")
    p_formats.set_defaults(handler=_cmd_formats)

    return parser


def main(argv: list[str] | None = None) -> int:
    """`omniloom-govern` CLI 主入口函数。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except OmniLoomError as exc:
        if getattr(args, "as_json", False):
            print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"[OmniLoom 错误 · {exc.code}] {exc.message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[中断] 用户取消操作。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
