"""OmniLoom 知识治理生产扩展模块（单文档超时预算守卫 + 超长竖图智能分页 + 全页视觉索引导出）。

核心能力：
1. `ExecutionLease`：基于单调时钟 `time.monotonic()` 管控单份文档解析的总超时预算，
   超时即刻抛出 `omniloom.errors.LeaseExpiredError` 熔断，防止单个损坏 PDF 或超巨型文档拖垮整条批处理管线；
2. `PaginationPlan` & `slice_tall_image()`：针对超长移动端网页截图、聊天记录或超长报表竖图，
   按 `max_slice_height` 与重叠缓冲带 `overlap_px` 智能切页并原子落盘，避免送入 VLM 压缩失真；
3. `export_vision_index_pages()`：在输出同构 Markdown 的同时，可选为 PDF 双轨导出全页视觉 PNG
   与 `vision_index.json` 清单，无缝对接页面级多模态视觉 RAG 检索。
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omniloom.errors import LeaseExpiredError

from .file_detector import atomic_output_path
from .text_utils import import_pymupdf, require_dependency


class ExecutionLease:
    """单文档解析超时预算租约：全程追踪单调时钟消耗，超时立即抛出 `LeaseExpiredError` 熔断。"""

    def __init__(self, timeout_seconds: float = 180.0, doc_label: str = "") -> None:
        if float(timeout_seconds) <= 0:
            raise ValueError(f"timeout_seconds 必须大于 0，当前值：{timeout_seconds}")
        self.timeout_seconds = float(timeout_seconds)
        self.doc_label = doc_label
        self._start = time.monotonic()

    def elapsed_seconds(self) -> float:
        """返回自租约签发以来已消耗的单调时钟秒数。"""
        return round(time.monotonic() - self._start, 4)

    def remaining_seconds(self) -> float:
        """返回当前剩余可用时间预算（秒），耗尽时归零。"""
        return round(max(self.timeout_seconds - (time.monotonic() - self._start), 0.0), 4)

    def is_expired(self) -> bool:
        """判断当前租约是否已经超时。"""
        return (time.monotonic() - self._start) > self.timeout_seconds

    def check_timeout(self, stage: str = "parsing") -> None:
        """在解析关键检查点核验时间预算；若已耗尽则立即抛出 `LeaseExpiredError`。"""
        elapsed = time.monotonic() - self._start
        if elapsed > self.timeout_seconds:
            raise LeaseExpiredError(
                f"文档 [{self.doc_label or 'unknown'}] 在阶段 [{stage}] 超出单文档超时预算"
                f"（已用 {elapsed:.2f}s > 上限 {self.timeout_seconds:.2f}s）。",
                code="lease_expired",
                retryable=False,
                provider="execution_lease",
                details={
                    "doc_label": self.doc_label,
                    "stage": stage,
                    "elapsed_seconds": round(elapsed, 3),
                    "timeout_seconds": self.timeout_seconds,
                },
            )


@dataclass
class PaginationPlan:
    """记录超长图像按最大高度滑窗切分后的完整分页坐标映射计划。"""

    source_sha256: str
    source_width: int
    source_height: int
    max_slice_height: int
    overlap_px: int
    slices: list[dict[str, Any]] = field(default_factory=list)


def slice_tall_image(
    image_path: Path,
    output_dir: Path,
    max_slice_height: int = 1600,
    overlap_px: int = 120,
) -> PaginationPlan:
    """将超长竖图按重叠滑窗自动切分为若干标准高度子图，防止 VLM 压缩失真并保留精确纵向坐标映射。"""
    pil_image = require_dependency("PIL.Image", "pillow", feature="超长竖图智能分页")
    raw_bytes = image_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)

    with pil_image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.width, rgb.height
        plan = PaginationPlan(
            source_sha256=sha,
            source_width=w,
            source_height=h,
            max_slice_height=max_slice_height,
            overlap_px=overlap_px,
        )
        step = max(max_slice_height - overlap_px, 200)
        y0 = 0
        s_idx = 0
        while y0 < h:
            s_idx += 1
            y1 = min(y0 + max_slice_height, h)
            crop = rgb.crop((0, y0, w, y1))
            out_file = output_dir / f"{image_path.stem}_slice_{s_idx:03d}.png"
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            with atomic_output_path(out_file) as tmp_p:
                tmp_p.write_bytes(buf.getvalue())
            plan.slices.append(
                {
                    "slice_index": s_idx,
                    "y0": y0,
                    "y1": y1,
                    "height": y1 - y0,
                    "file_name": out_file.name,
                }
            )
            if y1 >= h:
                break
            y0 += step

    plan_file = output_dir / f"{image_path.stem}.pagination_plan.json"
    with atomic_output_path(plan_file) as tmp_j:
        tmp_j.write_text(json.dumps(plan.__dict__, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def export_vision_index_pages(
    pdf_path: Path,
    output_root: Path,
    dpi: int = 120,
    max_pages: int = 30,
    *,
    lease: ExecutionLease | None = None,
) -> dict[str, Any]:
    """双轨视觉索引导出器：为 PDF 每页渲染独立 PNG 并落盘 `vision_index.json` 清单。"""
    pymupdf = import_pymupdf(feature="全页视觉索引导出")
    vision_dir = output_root / "vision_index" / pdf_path.stem
    vision_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(pdf_path))
    try:
        total_pages = len(doc)
        limit = min(total_pages, max_pages)
        exported: list[dict[str, Any]] = []

        for p_idx in range(1, limit + 1):
            if lease is not None:
                lease.check_timeout(f"vision_index_p{p_idx}")
            page = doc[p_idx - 1]
            pix = page.get_pixmap(dpi=dpi)
            out_png = vision_dir / f"page_{p_idx:03d}.png"
            with atomic_output_path(out_png) as tmp_p:
                tmp_p.write_bytes(pix.tobytes("png"))
            exported.append(
                {
                    "page_num": p_idx,
                    "image_rel_path": str(out_png.relative_to(output_root)),
                    "width_px": pix.width,
                    "height_px": pix.height,
                }
            )
    finally:
        doc.close()

    manifest = {
        "source_file": pdf_path.name,
        "dpi": dpi,
        "total_pages": total_pages,
        "exported_pages": len(exported),
        "pages": exported,
    }
    manifest_path = vision_dir / "vision_index.json"
    with atomic_output_path(manifest_path) as tmp_m:
        tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_rel_path"] = str(manifest_path.relative_to(output_root))
    return manifest


__all__ = [
    "ExecutionLease",
    "PaginationPlan",
    "export_vision_index_pages",
    "slice_tall_image",
]
