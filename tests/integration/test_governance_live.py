"""OmniLoom 文档资产知识治理真实复杂文档集成测试与可选云端 Live 联调测试。

测试覆盖：
1. `test_real_docs_and_synthetic_full_offline_governance`（`@pytest.mark.slow`）：
   - 面向 `tests/fixtures/real_docs/` 中的全部真实复杂文档（3 篇顶会/教学长 PDF、图文混排 DOCX、课程大纲 XLSX、480MB 超大 PPTX）
     以及 `build_complex_fixtures` 生成的全套多格式合成复杂样张，执行离线端到端治理；
   - 同步为 PDF 导出全页视觉索引 `vision_index.json`，并将全部治理资产输出至 `/root/nas/omniloom_test_fixtures/governed_out/`
     （无共享盘时自动退回 pytest `tmp_path`），供下游文档切分 SDK 直接消费；
   - 验证针对 480MB 嵌入视频 PPTX 的内存安全保护与 `max_pages` 截断生效，并确保全部治理资产质量门禁 100% PASS。
2. `test_real_pdf_cloud_live_governance`（`@pytest.mark.slow` + `@pytest.mark.live`）：
   - 当配置了 `.env`（或环境变量 `OMNILOOM_LIVE_ENV_FILE`）且 `omniloom.models.OmniModelClient` 可用时，
     截取真实 PDF 样本页执行云端 PaddleOCR-VL + VLM 端到端联调验收。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from omniloom.governance import (
    GovernanceConfig,
    GovernanceEngine,
    KnowledgeGovernancePipeline,
)

# 动态加载复杂合成夹具脚本
_FIXTURE_SCRIPT = Path(__file__).resolve().parents[1] / "fixtures" / "build_complex_fixtures.py"
_SPEC = importlib.util.spec_from_file_location("build_complex_fixtures_live", _FIXTURE_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_FIXTURE_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["build_complex_fixtures_live"] = _FIXTURE_MOD
_SPEC.loader.exec_module(_FIXTURE_MOD)
build_complex_fixtures = _FIXTURE_MOD.build_complex_fixtures

REAL_DOCS_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "real_docs"
DEFAULT_GOVERNED_OUT = Path("/root/nas/omniloom_test_fixtures/governed_out")


def _resolve_governed_out_dir(tmp_path: Path) -> Path:
    """优先写入共享测试产物目录供下游切分 SDK 消费；若当前宿主机无该挂载目录则退回 tmp_path。"""
    env_override = os.getenv("OMNILOOM_GOVERNED_OUT_DIR")
    if env_override:
        target = Path(env_override).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target
    if DEFAULT_GOVERNED_OUT.parent.exists() and os.access(DEFAULT_GOVERNED_OUT.parent, os.W_OK):
        DEFAULT_GOVERNED_OUT.mkdir(parents=True, exist_ok=True)
        return DEFAULT_GOVERNED_OUT
    target = tmp_path / "governed_out"
    target.mkdir(parents=True, exist_ok=True)
    return target


@pytest.mark.slow
def test_real_docs_and_synthetic_full_offline_governance(tmp_path: Path) -> None:
    """对全部真实复杂文档（含 480MB PPTX 与 3 篇长 PDF）+ 合成多格式样张跑通完整离线治理并落盘。"""
    if not REAL_DOCS_DIR.exists():
        pytest.skip(f"未检测到真实复杂文档目录：{REAL_DOCS_DIR}")

    out_dir = _resolve_governed_out_dir(tmp_path)

    # 1. 针对 6 份真实复杂文档分别按安全参数执行离线治理
    real_files = sorted(p for p in REAL_DOCS_DIR.iterdir() if p.is_file() and not p.name.startswith("._"))
    assert len(real_files) >= 6, f"真实文档数不足，当前：{real_files}"

    base_engine = GovernanceEngine(
        config=GovernanceConfig(
            output_dir=out_dir,
            enable_cloud_pdf_first=False,
            enable_vlm=False,
            enable_llm_postprocess=False,
            export_vision_index=True,
            vision_index_dpi=110,
            vision_index_max_pages=6,
            lease_timeout_s=180.0,
            pptx_strip_av_media=True,
            pptx_max_image_pixels=2048,
        )
    )

    real_results = []
    for fpath in real_files:
        # 480MB 大 PPTX 限制 max_pages=20 防止单测耗时过长，同时验证音视频剥离内存保护
        page_cap = 20 if fpath.suffix.lower() == ".pptx" else None
        res = base_engine.govern_file(fpath, output_dir=out_dir, raw_root=REAL_DOCS_DIR, max_pages=page_cap)
        assert res.governance_status == "ok", f"真实文档治理失败：{fpath.name} -> {res.quality_issues}"
        assert res.output_md_path != ""
        assert res.content_list_path != ""
        assert res.total_blocks > 0
        assert (out_dir / res.output_md_path).exists()
        assert (out_dir / res.content_list_path).exists()
        if res.doc_type == "pdf":
            assert res.vision_index_manifest != ""
            assert (out_dir / res.vision_index_manifest).exists()
        if fpath.suffix.lower() == ".pptx":
            assert res.stats.get("av_media_stripped_count", 0) >= 1
            assert res.stats.get("slides_scanned", 0) <= 20
        real_results.append(res)

    # 2. 同步生成并治理全部复杂合成多格式样张（补全 HTML/XML/MD/CSV/TSV/TXT/PNG/EPUB/RTF/伪造后缀）
    synth_raw = tmp_path / "synthetic_raw"
    build_complex_fixtures(synth_raw)
    synth_engine = GovernanceEngine(
        config=GovernanceConfig(
            output_dir=out_dir,
            enable_cloud_pdf_first=False,
            enable_vlm=False,
            enable_llm_postprocess=False,
            export_vision_index=False,
        )
    )
    synth_summary = synth_engine.govern_directory(synth_raw, output_dir=out_dir)
    assert synth_summary["failed"] == 0
    assert synth_summary["succeeded"] >= 11
    assert synth_summary["spoofed_extensions_caught"] >= 1

    # 3. 对最终合并输出目录执行全量质量门禁审计（100% PASS 供下游切片 SDK 直接消费）
    audit_report = KnowledgeGovernancePipeline.audit_directory(out_dir)
    assert audit_report["total_docs"] >= 17
    assert audit_report["failed_docs"] == 0, f"门禁告警明细：{[f for f in audit_report['files'] if not f['passed']]}"
    assert audit_report["pass_rate"] == 100.0

    # 写出汇总索引供下游模块快速查阅
    summary_file = out_dir / "real_and_synthetic_summary.json"
    summary_payload = {
        "real_docs_governed": [r.to_summary_dict() for r in real_results],
        "synthetic_summary": {k: v for k, v in synth_summary.items() if k != "records"},
        "audit_summary": {
            "total_docs": audit_report["total_docs"],
            "passed_docs": audit_report["passed_docs"],
            "failed_docs": audit_report["failed_docs"],
            "pass_rate": audit_report["pass_rate"],
            "total_blocks": sum(f["block_count"] for f in audit_report["files"]),
        },
    }
    summary_file.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@pytest.mark.slow
@pytest.mark.live
def test_real_pdf_cloud_live_governance(tmp_path: Path) -> None:
    """真实云端 PaddleOCR-VL + VLM 端到端联调测试（仅在显式提供 env 且 omniloom.models 就绪时运行）。"""
    try:
        from omniloom.models import OmniModelClient  # type: ignore[import-not-found]
    except ImportError:
        pytest.skip("omniloom.models.OmniModelClient 尚未就绪，跳过 live 云端联调。")

    env_file = os.getenv("OMNILOOM_LIVE_ENV_FILE")
    if env_file and not Path(env_file).is_file():
        pytest.skip(f"OMNILOOM_LIVE_ENV_FILE 指向的文件不存在：{env_file}")

    try:
        client = OmniModelClient(env_file=env_file)
    except Exception as exc:
        pytest.skip(f"无法初始化 OmniModelClient（缺少 .env 凭据）：{exc}")

    if not getattr(client.config, "paddle_ocr_token", None):
        pytest.skip("未配置 PADDLE_OCR_TOKEN，跳过真实云端 PaddleOCR 联调。")

    # 从真实双栏 PDF 截取前 2 页执行快速云端验证（控制作业耗时与费用）
    src_pdf = REAL_DOCS_DIR / "2006.11239v2.pdf"
    if not src_pdf.exists():
        pytest.skip(f"未找到真实测试 PDF：{src_pdf}")

    import pymupdf

    mini_pdf = tmp_path / "ddpm_first2pages.pdf"
    with pymupdf.open(str(src_pdf)) as doc:
        sub = pymupdf.open()
        sub.insert_pdf(doc, from_page=0, to_page=min(1, len(doc) - 1))
        sub.save(str(mini_pdf))
        sub.close()

    engine = GovernanceEngine(
        config=GovernanceConfig(
            output_dir=tmp_path / "live_out",
            enable_cloud_pdf_first=True,
            enable_vlm=bool(getattr(client.config, "vlm_api_key", None)),
            enable_llm_postprocess=False,
            export_vision_index=True,
            lease_timeout_s=300.0,
        ),
        model_client=client,
    )
    res = engine.govern_file(mini_pdf)
    assert res.governance_status == "ok"
    assert res.total_blocks > 0
    assert (tmp_path / "live_out" / res.output_md_path).exists()
    assert (tmp_path / "live_out" / res.content_list_path).exists()
