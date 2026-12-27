"""OmniLoom 文档资产知识治理子 SDK 全面离线单元测试（零 API 密钥、确定性快速执行）。"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from omniloom.contracts import ChatResponse, ModelClientProtocol, OCRResult, RerankItem
from omniloom.errors import LeaseExpiredError, SecurityViolationError
from omniloom.governance import (
    ContentAddressedAssetPool,
    ExecutionLease,
    GovernanceConfig,
    GovernanceEngine,
    KnowledgeGovernancePipeline,
    ParsedDocumentResult,
    ParserChainRouter,
    ResilientLLMPostprocessor,
    atomic_output_path,
    clean_text,
    compute_file_sha256,
    compute_text_simhash,
    detect_file_info,
    detect_unicode_corruption,
    govern_directory,
    govern_file,
    guess_file_type,
    is_office_temp_lock_file,
    join_cell_lines,
    llm_merge_cross_page_table_cells,
    llm_reconstruct_title_hierarchy,
    make_fallback_error,
    safe_resolve_under,
    simhash_hamming_distance,
    slice_tall_image,
    validate_safe_filename,
)
from omniloom.governance import cli as gov_cli
from omniloom.governance.base_parser import BaseDocumentParser

# 动态加载同仓库合成夹具生成脚本（避免依赖 tests/__init__.py）
_FIXTURE_SCRIPT = Path(__file__).resolve().parents[1] / "fixtures" / "build_complex_fixtures.py"
_SPEC = importlib.util.spec_from_file_location("build_complex_fixtures", _FIXTURE_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_FIXTURE_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["build_complex_fixtures"] = _FIXTURE_MOD
_SPEC.loader.exec_module(_FIXTURE_MOD)
build_complex_fixtures = _FIXTURE_MOD.build_complex_fixtures


class MockModelClient:
    """严格遵循 `omniloom.contracts.ModelClientProtocol` 的纯离线测试 Mock 客户端。"""

    def __init__(
        self,
        *,
        chat_reply: str = "{}",
        vlm_reply: str = "折线图显示 PaddleOCR-VL 吞吐从 62 提升至 238，显著领先基线。",
        ocr_result: OCRResult | None = None,
        ocr_error: Exception | None = None,
    ) -> None:
        self.chat_reply = chat_reply
        self.vlm_reply = vlm_reply
        self.ocr_result = ocr_result
        self.ocr_error = ocr_error
        self.chat_calls: list[list[dict[str, Any]]] = []
        self.vlm_calls: list[tuple[str, int]] = []
        self.ocr_calls: list[str] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResponse:
        self.chat_calls.append(messages)
        return ChatResponse(content=self.chat_reply, model=model or "mock-llm", latency_ms=5.0)

    def chat_with_image(
        self,
        prompt: str,
        image: str | Path | bytes,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
    ) -> ChatResponse:
        img_len = len(image) if isinstance(image, (bytes, bytearray)) else Path(image).stat().st_size
        self.vlm_calls.append((prompt, img_len))
        return ChatResponse(content=self.vlm_reply, model=model or "mock-vlm", latency_ms=8.0)

    def chat_with_images(
        self,
        prompt: str,
        images: Sequence[str | Path | bytes],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        system_prompt: str | None = None,
    ) -> ChatResponse:
        return ChatResponse(content=self.vlm_reply, model=model or "mock-vlm", latency_ms=8.0)

    def llm_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 768,
    ) -> str:
        return self.chat([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]).content

    def llm_cached_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        return {"content": self.llm_text(system_prompt, user_prompt)}

    def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        dimensions: int | None = None,
        normalize: bool = True,
        model: str | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        return np.zeros((len(texts), dimensions or 8), dtype=np.float32)

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        model: str | None = None,
        return_documents: bool = True,
    ) -> list[RerankItem]:
        return [RerankItem(index=i, score=1.0 / (i + 1), document=d) for i, d in enumerate(documents[:top_n])]

    def parse_with_paddle_ocr(
        self,
        file_path_or_url: str | Path,
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        output_dir: str | Path | None = None,
        poll_interval_s: float = 3.0,
        pending_fallback_s: float = 25.0,
        max_wait_s: float = 180.0,
    ) -> OCRResult:
        self.ocr_calls.append(str(file_path_or_url))
        if self.ocr_error is not None:
            raise self.ocr_error
        assert self.ocr_result is not None
        return self.ocr_result

    def ledger_summary(self) -> dict[str, Any]:
        return {"chat_calls": len(self.chat_calls), "vlm_calls": len(self.vlm_calls), "ocr_jobs": len(self.ocr_calls)}


def _create_sample_pdf(path: Path) -> None:
    """使用 PyMuPDF 离线生成一份含双页文本与标题的轻量测试 PDF。"""
    import pymupdf

    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 72), "OmniLoom PDF Governance Benchmark", fontsize=16)
    p1.insert_text(
        (72, 120),
        "Section 1 Introduction: Heterogeneous document governance converts PDF, DOCX, PPTX, XLSX, and HTML into homogeneous Markdown.",
        fontsize=11,
    )
    p1.insert_text((72, 160), "Page 1 baseline verification paragraph with technical terms and numbers 2025.", fontsize=11)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 72), "Section 2 Architecture Details", fontsize=14)
    p2.insert_text(
        (72, 120),
        "Content-addressed asset pools deduplicate identical images using MD5 checksums and persist bidirectional source maps.",
        fontsize=11,
    )
    doc.save(str(path))
    doc.close()


# ==================== 1. 魔数探测、伪造后缀与安全护栏测试 ====================


def test_magic_detection_and_spoofed_extension(tmp_path: Path) -> None:
    fixtures = build_complex_fixtures(tmp_path / "raw")

    # 真实 PNG 被改名为 .pdf，应识破伪造后缀并纠偏为 image
    det_type, is_spoofed, detail = guess_file_type(fixtures["spoofed_png_as_pdf"])
    assert det_type == "image"
    assert is_spoofed is True
    assert "PNG" in detail

    # HTML 内容伪装 .pdf 也应识破
    fake_html_pdf = tmp_path / "fake_notice.pdf"
    fake_html_pdf.write_text("<!DOCTYPE html><html><body><h1>公告</h1><p>这是一份伪装为 PDF 的网页。</p></body></html>", encoding="utf-8")
    det2, spoof2, _ = guess_file_type(fake_html_pdf)
    assert det2 == "html"
    assert spoof2 is True

    # ZIP 容器精确区分 DOCX / PPTX / XLSX / EPUB
    for expected in ("docx", "pptx", "xlsx", "epub"):
        dtype, spoofed, _ = guess_file_type(fixtures[expected])
        assert dtype == expected
        assert spoofed is False

    # 锁文件拦截校验
    lock_file = tmp_path / "~$budget_2025.docx"
    lock_file.write_bytes(b"lock")
    assert is_office_temp_lock_file(lock_file) is True
    assert is_office_temp_lock_file(tmp_path / "._hidden.pdf") is True
    assert is_office_temp_lock_file(fixtures["docx"]) is False

    info = detect_file_info(fixtures["spoofed_png_as_pdf"])
    assert info["exists"] is True
    assert info["is_spoofed"] is True
    assert info["detected_type"] == "image"


def test_security_filename_and_path_traversal_and_atomic_write(tmp_path: Path) -> None:
    assert validate_safe_filename("normal_report_2025.pdf") == (True, "")
    assert validate_safe_filename("../evil.md")[0] is False
    assert validate_safe_filename("sub/dir.md")[0] is False
    assert validate_safe_filename("bad\x00name.txt")[0] is False
    assert validate_safe_filename("bad\nname.txt")[0] is False

    # safe_resolve_under 防 Zip-Slip 越界，必须抛 SecurityViolationError
    base = tmp_path / "assets"
    base.mkdir()
    ok_target = safe_resolve_under(base, "sub/img_01.png")
    assert ok_target.is_relative_to(base.resolve())

    with pytest.raises(SecurityViolationError):
        safe_resolve_under(base, "../../etc/passwd")

    with pytest.raises(SecurityViolationError):
        safe_resolve_under(base, "ok\x00evil.png")

    # atomic_output_path：失败时不留下目标文件或临时碎片，成功时原子落盘
    target = tmp_path / "out" / "atomic.md"
    with pytest.raises(RuntimeError), atomic_output_path(target) as tmp_p:
        tmp_p.write_text("partial", encoding="utf-8")
        raise RuntimeError("simulated crash")
    assert not target.exists()
    assert list((tmp_path / "out").glob("*.tmp")) == []

    with atomic_output_path(target) as tmp_p:
        tmp_p.write_text("complete", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "complete"


# ==================== 2. 文本清洗、SHA-256 去重、SimHash 与资产池清理 ====================


def test_text_utils_pua_ligatures_simhash_and_asset_pool(tmp_path: Path) -> None:
    # 康熙部首 + Latin 连字 + 零宽符修复
    dirty = "Ef\ufb01cient \ufb02ow 使\u2f64统\u2f00算法\u200b与\u2ed4限"
    cleaned = clean_text(dirty)
    assert "Efficient flow" in cleaned
    assert "使用统一算法" in cleaned
    assert "门限" in cleaned
    assert "\u200b" not in cleaned

    # PUA 损坏诊断
    diag = detect_unicode_corruption("公式损坏：\ue123\ue124 正常文本")
    assert diag["pua_count"] == 2
    assert diag["needs_repair"] is True

    # 词边界单元格拼接：保护型号 NT-X800-Pro，无缝拼接断行中文与英文软连词
    assert join_cell_lines(["NT-X800-", "Pro"]) == "NT-X800-Pro"
    assert join_cell_lines(["objec-", "tive"]) == "objective"
    assert join_cell_lines(["星辰智造", "工业网关"]) == "星辰智造工业网关"

    # SHA-256 精确哈希与 64-bit SimHash 近重复检测
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    base_txt = "星辰智造 2025 年核心工业云服务可用性规范：边缘网关遥测接入 SLA 为 99.95%，P1 响应时限 15 分钟，超标赔付月费 10%。"
    f1.write_text(base_txt, encoding="utf-8")
    f2.write_text(base_txt, encoding="utf-8")
    assert compute_file_sha256(f1) == compute_file_sha256(f2)

    s1 = compute_text_simhash(base_txt)
    s2 = compute_text_simhash(base_txt + " 注：修订版。")
    s3 = compute_text_simhash("Completely unrelated quantum mechanics lecture notes about Hilbert spaces and eigenvalues.")
    assert simhash_hamming_distance(s1, s2) <= 6
    assert simhash_hamming_distance(s1, s3) > 10

    # MD5 资产池去重 + unregister_asset 安全删盘清理
    assets_dir = tmp_path / "assets" / "demo"
    pool = ContentAddressedAssetPool(assets_dir, "assets/demo")
    img = Image.new("RGB", (64, 64), color=(10, 120, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_png = buf.getvalue()

    part1, is_new1 = pool.register_image(raw_png, name_hint="fig")
    part2, is_new2 = pool.register_image(raw_png, name_hint="fig_dup")
    assert is_new1 is True
    assert is_new2 is False
    assert part1.asset_id == part2.asset_id
    assert pool.dedup_hits == 1
    assert part1.ref_count == 2
    disk_file = assets_dir / Path(part1.rel_path).name
    assert disk_file.exists()

    # 第一次撤回：ref_count 降为 1，文件仍保留
    assert pool.unregister_asset(part1.rel_path) is True
    assert disk_file.exists()
    # 第二次撤回：ref_count 归零，自动删盘并清理空目录
    assert pool.unregister_asset(part1.rel_path) is True
    assert not disk_file.exists()
    assert not assets_dir.exists()


# ==================== 3. 全格式合成复杂文档离线治理与六阶段目录管线测试 ====================


def test_all_complex_synthetic_formats_offline_governance(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_docs"
    out_dir = tmp_path / "governed_out"
    fixtures = build_complex_fixtures(raw_dir)

    # 追加：合成 PDF + 精确重复副本 + 0 字节空文件 + Office 临时锁文件
    _create_sample_pdf(raw_dir / "sample_synthetic.pdf")
    (raw_dir / "duplicate_runbook.md").write_bytes(fixtures["md"].read_bytes())
    (raw_dir / "empty_broken.md").write_bytes(b"")
    (raw_dir / "~$complex_rd_spec_v2.docx").write_bytes(b"lock-bytes")

    summary = govern_directory(raw_dir, out_dir)
    assert summary["failed"] == 0
    assert summary["skipped_duplicate"] >= 1
    assert summary["skipped_empty"] >= 1
    assert summary["skipped_lock"] >= 1
    assert summary["spoofed_extensions_caught"] >= 1
    assert summary["succeeded"] >= 12
    assert (out_dir / "governance_manifest.json").exists()

    # 覆盖全部预期真实格式
    covered = set(summary["formats_covered"])
    for expected_fmt in ("pdf", "docx", "pptx", "xlsx", "html", "xml", "md", "csv", "tsv", "image", "epub", "misc"):
        assert expected_fmt in covered, f"缺少格式：{expected_fmt}，实际覆盖：{covered}"

    # 核验每一份产出同构 Markdown 的 YAML Frontmatter、content_list.json 与质量门禁 100% PASS
    audit_report = KnowledgeGovernancePipeline.audit_directory(out_dir)
    assert audit_report["total_docs"] >= 12
    assert audit_report["failed_docs"] == 0, f"门禁存在告警：{audit_report['files']}"
    assert audit_report["pass_rate"] == 100.0

    # 抽检 DOCX MD5 去重节省生效（重复插入的业务图）
    docx_md = out_dir / "docx" / "complex_rd_spec_v2.md"
    assert docx_md.exists()
    fm = yaml.safe_load(docx_md.read_text(encoding="utf-8").split("\n---\n", 1)[0][4:])
    assert fm["asset_dedup_saved"] >= 1
    assert fm["doc_type"] == "docx"

    # 抽检 PPTX 过滤隐藏页与谢幕页，且保留演讲者备注
    pptx_md = (out_dir / "pptx" / "complex_arch_deck.md").read_text(encoding="utf-8")
    assert "演讲者备注" in pptx_md
    assert "内部草稿-已隐藏" not in pptx_md
    assert "谢谢观看" not in pptx_md

    # 抽检 HTML 去除广告/导航并保留表格与代码
    html_md = (out_dir / "html" / "noisy_gateway_portal.md").read_text(encoding="utf-8")
    assert "VIP 战略客户" in html_md
    assert "def allow_request" in html_md
    assert "999 元大模型训练营代金券" not in html_md

    # 抽检 GBK CSV 解码无乱码
    csv_md = (out_dir / "csv" / "sensor_calibration_gbk.md").read_text(encoding="utf-8")
    assert "华东一号产线" in csv_md
    assert "SEN-101" in csv_md

    # 抽检 content_list.json 包含 md_source_map
    cl_data = json.loads((out_dir / "docx" / "complex_rd_spec_v2.content_list.json").read_text(encoding="utf-8"))
    assert cl_data["total_blocks"] > 0
    assert any(b.get("md_source_map") for b in cl_data["blocks"])

    # 验证顶层便捷单文件入口 govern_file 对伪造后缀自动纠偏并落盘
    single_res = govern_file(fixtures["spoofed_png_as_pdf"], output_dir=tmp_path / "single_spoof_out")
    assert single_res.governance_status == "ok"
    assert single_res.doc_type == "image"
    assert any(q.startswith("spoofed_extension_corrected:") for q in single_res.quality_issues)


# ==================== 4. FallbackError 链式回退与 ExecutionLease 超时熔断 ====================


def test_fallback_chain_trace_and_execution_lease_timeout(tmp_path: Path) -> None:
    class _AlwaysFallbackParser(BaseDocumentParser):
        doc_type = "md"
        parser_name = "mock_primary_v1"

        def parse(self, file_path: Path, raw_root: Path, output_root: Path, **kwargs: Any) -> ParsedDocumentResult:
            raise make_fallback_error("主引擎模拟不可用", engine=self.parser_name, reason="simulated_outage")

    sample_md = tmp_path / "demo.md"
    sample_md.write_text("# 标题\n\n这是一段用于验证回退链追踪机制的完整技术段落内容。", encoding="utf-8")

    router = ParserChainRouter()
    orig_chain = router.get_chain("md")
    router.register_chain("md", [_AlwaysFallbackParser(), *orig_chain])
    res = router.parse_with_fallback("md", sample_md, tmp_path, tmp_path / "out")

    assert res.governance_status == "ok"
    assert res.parser_chain_trace[0] == "mock_primary_v1:fallback(simulated_outage)"
    assert res.parser_chain_trace[1].endswith(":ok")
    assert any(q.startswith("degraded_fallback:") for q in res.quality_issues)

    # ExecutionLease 正常通过与超时熔断（抛 LeaseExpiredError）
    fast_lease = ExecutionLease(timeout_seconds=0.02, doc_label="slow.pdf")
    assert fast_lease.remaining_seconds() >= 0.0
    time.sleep(0.04)
    assert fast_lease.is_expired() is True
    with pytest.raises(LeaseExpiredError) as exc_info:
        fast_lease.check_timeout("unit_test_stage")
    assert exc_info.value.details["stage"] == "unit_test_stage"

    # 在 PDF 解析器内触发租约熔断
    pdf_path = tmp_path / "lease_test.pdf"
    _create_sample_pdf(pdf_path)
    out_res = router.parse_with_fallback("pdf", pdf_path, tmp_path, tmp_path / "out2", lease=fast_lease)
    assert out_res.governance_status == "failed"
    assert any(q.startswith("lease_expired:") for q in out_res.quality_issues)


def test_tall_image_pagination_plan(tmp_path: Path) -> None:
    tall_path = tmp_path / "tall_report.png"
    img = Image.new("RGB", (600, 3400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in range(100, 3300, 300):
        draw.rectangle([40, y, 560, y + 80], outline=(30, 64, 175), width=3)
    img.save(tall_path)

    plan = slice_tall_image(tall_path, tmp_path / "slices", max_slice_height=1200, overlap_px=150)
    assert plan.source_height == 3400
    assert len(plan.slices) >= 3
    assert (tmp_path / "slices" / "tall_report.pagination_plan.json").exists()
    for sl in plan.slices:
        assert (tmp_path / "slices" / sl["file_name"]).exists()


# ==================== 5. ModelClientProtocol Mock 注入（VLM / LLM 后处理 / PaddleOCR） ====================


def test_mock_model_client_protocol_injection(tmp_path: Path) -> None:
    # 验证 Mock 客户端完全满足冻结的运行时协议 ModelClientProtocol
    mock_ocr = OCRResult(
        model="PaddleOCR-VL-1.8",
        full_markdown=(
            "OmniLoom PDF Governance Benchmark\n"
            "Section 1 Introduction: Heterogeneous document governance converts PDF, DOCX, PPTX, XLSX, and HTML into homogeneous Markdown.\n"
            "Page 1 baseline verification paragraph with technical terms and numbers 2025.\n"
            "Section 2 Architecture Details\n"
            "Content-addressed asset pools deduplicate identical images using MD5 checksums and persist bidirectional source maps."
        ),
        pages=[
            {
                "width": 1190,
                "height": 1684,
                "markdown": {"text": "Page 1"},
                "images": {},
                "blocks": [
                    {"block_label": "doc_title", "block_bbox": [100, 120, 900, 180], "block_content": "OmniLoom PDF Governance Benchmark"},
                    {"block_label": "text", "block_bbox": [100, 220, 1050, 340], "block_content": "Section 1 Introduction: Heterogeneous document governance converts PDF, DOCX, PPTX, XLSX, and HTML into homogeneous Markdown."},
                    {"block_label": "display_formula", "block_bbox": [180, 380, 820, 440], "block_content": "E = mc^2"},
                    {"block_label": "formula_number", "block_bbox": [900, 390, 960, 430], "block_content": "(1)"},
                ],
            },
            {
                "width": 1190,
                "height": 1684,
                "markdown": {"text": "Page 2"},
                "images": {},
                "blocks": [
                    {"block_label": "paragraph_title", "block_bbox": [100, 120, 700, 170], "block_content": "2. Architecture Details"},
                    {"block_label": "text", "block_bbox": [100, 210, 1050, 320], "block_content": "Content-addressed asset pools deduplicate identical images using MD5 checksums and persist bidirectional source maps."},
                ],
            },
        ],
    )
    mock_client = MockModelClient(
        chat_reply="<think>reasoning</think>\n```json\n[1, 1, 1]\n```",
        vlm_reply="高密度折线图展示 PaddleOCR-VL 在 Q4 达到 238 吞吐峰值。",
        ocr_result=mock_ocr,
    )
    assert isinstance(mock_client, ModelClientProtocol)

    # 5.1 测试 PaddleOCRVLParser + OCRResult + 真实 bbox 回绑 + 公式编号 \tag{1}
    pdf_path = tmp_path / "cloud_test.pdf"
    _create_sample_pdf(pdf_path)
    engine = GovernanceEngine(
        config=GovernanceConfig(
            output_dir=tmp_path / "out_cloud",
            enable_cloud_pdf_first=True,
            enable_vlm=True,
            enable_llm_postprocess=True,
            export_vision_index=True,
        ),
        model_client=mock_client,
    )
    pdf_res = engine.govern_file(pdf_path)
    assert pdf_res.governance_status == "ok"
    assert len(mock_client.ocr_calls) == 1
    assert pdf_res.stats["formula_tags_attached"] == 1
    assert pdf_res.vision_index_manifest != ""
    assert (tmp_path / "out_cloud" / pdf_res.vision_index_manifest).exists()
    pdf_md_txt = (tmp_path / "out_cloud" / pdf_res.output_md_path).read_text(encoding="utf-8")
    assert r"\tag{1}" in pdf_md_txt

    # 5.2 测试吞字安全护栏触发自动降级至 PDFPlainFallbackParser
    bad_ocr_client = MockModelClient(
        ocr_result=OCRResult(model="PaddleOCR-VL-1.8", full_markdown="too short", pages=[])
    )
    fallback_engine = GovernanceEngine(
        config=GovernanceConfig(output_dir=tmp_path / "out_fb", enable_cloud_pdf_first=True),
        model_client=bad_ocr_client,
    )
    fb_res = fallback_engine.govern_file(pdf_path)
    assert fb_res.governance_status == "ok"
    assert any("safety_guard_failed" in step for step in fb_res.parser_chain_trace)
    assert any("pdf_plain_fallback" in step for step in fb_res.parser_chain_trace)

    # 5.3 测试 VLM 注入独立图像治理
    fixtures = build_complex_fixtures(tmp_path / "raw_vlm")
    img_res = engine.govern_file(fixtures["png"], output_dir=tmp_path / "out_vlm")
    assert img_res.governance_status == "ok"
    assert len(mock_client.vlm_calls) == 1
    img_md = (tmp_path / "out_vlm" / img_res.output_md_path).read_text(encoding="utf-8")
    assert "238 吞吐峰值" in img_md

    # 5.4 测试 ResilientLLMPostprocessor 跨页表单元格合并与标题树重构（含 </think> 剥离）
    post = ResilientLLMPostprocessor(model_client=mock_client)
    merged_row, did_merge = llm_merge_cross_page_table_cells(
        ["SVC-03", "知识库检索中台", "月费10%（含多租户与"],
        ["", "", "AES-256加密保障）"],
        llm_client=post,
    )
    assert did_merge is True
    assert "AES-256加密保障）" in merged_row[2]

    title_mock = MockModelClient(chat_reply='{"0": 2, "1": 3, "2": 2}')
    title_post = ResilientLLMPostprocessor(model_client=title_mock)
    rebuilt, ok_rebuild = llm_reconstruct_title_hierarchy(
        [
            {"index": 0, "title": "1 Introduction", "level": 2},
            {"index": 1, "title": "1.1 Background", "level": 2},
            {"index": 2, "title": "2 Method", "level": 2},
        ],
        llm_client=title_post,
        doc_title="Paper",
    )
    assert ok_rebuild is True
    assert rebuilt == {0: 2, 1: 3, 2: 2}


# ==================== 6. omniloom-govern CLI 全子命令测试 ====================


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixtures = build_complex_fixtures(tmp_path / "cli_raw")

    # 1) formats --json
    assert gov_cli.main(["formats", "--json"]) == 0
    fmt_data = json.loads(capsys.readouterr().out)
    assert fmt_data["total_formats"] >= 16

    # 2) detect --json（检测伪造后缀）
    assert gov_cli.main(["detect", str(fixtures["spoofed_png_as_pdf"]), "--json"]) == 0
    det_data = json.loads(capsys.readouterr().out)
    assert det_data["detected_type"] == "image"
    assert det_data["is_spoofed"] is True

    # 3) file -o ... --json
    out_single = tmp_path / "cli_single_out"
    assert gov_cli.main(["file", str(fixtures["xlsx"]), "-o", str(out_single), "--json"]) == 0
    file_data = json.loads(capsys.readouterr().out)
    assert file_data["governance_status"] == "ok"
    assert file_data["doc_type"] == "xlsx"

    # 4) dir -o ... --json
    out_batch = tmp_path / "cli_batch_out"
    assert gov_cli.main(["dir", str(tmp_path / "cli_raw"), "-o", str(out_batch), "--max-pages", "5", "--json"]) == 0
    dir_data = json.loads(capsys.readouterr().out)
    assert dir_data["failed"] == 0
    assert dir_data["succeeded"] >= 10

    # 5) audit --json
    assert gov_cli.main(["audit", str(out_batch), "--json"]) == 0
    audit_data = json.loads(capsys.readouterr().out)
    assert audit_data["failed_docs"] == 0
    assert audit_data["pass_rate"] == 100.0
