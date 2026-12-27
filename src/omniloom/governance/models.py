"""OmniLoom 文档资产知识治理核心数据模型与配置定义。

本模块定义全格式异构文档知识治理统一使用的中间表示（IR）、治理配置与交付模型：
1. `GovernanceConfig`：强类型知识治理配置对象（默认纯离线零密钥安全运行，按需开启云端视觉版面模型、VLM 图表理解、LLM 后处理与全页视觉索引）；
2. `AssetBinPart`：基于字节 MD5 内容寻址的视觉图片资产对象（自动跨页去重并缓存 VLM 摘要）；
3. `ParsedBlock` / `ParsedPage`：按自然阅读顺序排列的统一结构化内容块与逻辑页模型（内置 `md_source_map` / `pdf_source_map` 双向溯源）；
4. `ParsedDocumentResult`：单文档收敛为同构 Markdown + `content_list.json` 后的完整交付对象；
5. 复用并统一导出 `omniloom.errors` 中的治理异常层级，提供 `make_fallback_error` 构造带 `engine` / `reason` 字段的可恢复降级异常。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omniloom.errors import (
    FallbackError,
    GovernanceError,
    LeaseExpiredError,
    SecurityViolationError,
    UnsupportedFormatError,
)


def make_fallback_error(
    message: str,
    *,
    engine: str = "",
    reason: str = "fallback",
    cause: Exception | None = None,
) -> FallbackError:
    """构造标准可恢复降级异常 `FallbackError`，同步填充 `engine` / `reason` 结构化字段。

    Args:
        message: 面向开发者的可读降级说明。
        engine: 触发降级的解析引擎标识。
        reason: 机器可读的降级原因码（如 `unconfigured` / `safety_guard_failed` / `max_pages_exceeded`）。
        cause: 可选底层原始异常对象。

    Returns:
        携带完整定位与审计字段的 `omniloom.errors.FallbackError` 实例。
    """
    err = FallbackError(
        message,
        code=reason or "fallback",
        retryable=True,
        provider=engine or None,
        cause=cause,
        details={"engine": engine, "reason": reason},
    )
    # 挂载便捷属性以兼容下游读取 err.engine / err.reason
    err.engine = engine  # type: ignore[attr-defined]
    err.reason = reason  # type: ignore[attr-defined]
    return err


def extract_fallback_reason(err: FallbackError) -> str:
    """从 `FallbackError` 实例安全提取机器可读的降级原因码。"""
    reason = getattr(err, "reason", None)
    if isinstance(reason, str) and reason:
        return reason
    detail_reason = err.details.get("reason")
    if isinstance(detail_reason, str) and detail_reason:
        return detail_reason
    return err.code or "fallback"


@dataclass
class GovernanceConfig:
    """OmniLoom 文档资产知识治理强类型运行配置。

    设计原则：
    - 默认处于纯离线零密钥模式（`enable_cloud_pdf_first=False`、`enable_vlm=False`、`enable_llm_postprocess=False`），
      无需 `.env` 或任何 API Key 即可稳定完成全部 16+ 格式文档治理；
    - 开启任意云端/大模型增强开关时，可注入 `ModelClientProtocol` 或由管线按 `env_file` 懒加载 `OmniModelClient`；
    - 内置单文档超时租约（`lease_timeout_s`）、最大页数限制（`max_pages`）与超大 PPTX 音视频流剥离保护（`pptx_strip_av_media`），
      确保面对百兆级企业实战文档时不 OOM、不拖死批处理管线。
    """

    output_dir: Path | str = Path("governed_out")
    enable_cloud_pdf_first: bool = False
    enable_vlm: bool = False
    enable_llm_postprocess: bool = False
    enable_llm_html_prune: bool = True
    enable_title_leveling: bool = False
    export_vision_index: bool = False
    vision_index_dpi: int = 120
    vision_index_max_pages: int = 100
    lease_timeout_s: float = 180.0
    max_pages: int | None = None
    paddle_model: str | None = None
    paddle_max_pages: int = 100
    max_vlm_calls_per_doc: int = 24
    simhash_threshold: int = 3
    fetch_remote_images: bool = False
    env_file: Path | str | None = None
    pptx_strip_av_media: bool = True
    pptx_max_image_pixels: int = 2400

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.env_file is not None:
            self.env_file = Path(self.env_file)
        if self.lease_timeout_s <= 0:
            raise GovernanceError(f"lease_timeout_s 必须大于 0，当前值：{self.lease_timeout_s}", code="invalid_config")
        if self.max_pages is not None and self.max_pages <= 0:
            raise GovernanceError(f"max_pages 必须为正整数或 None，当前值：{self.max_pages}", code="invalid_config")
        if self.paddle_max_pages <= 0:
            raise GovernanceError(
                f"paddle_max_pages 必须为正整数，当前值：{self.paddle_max_pages}", code="invalid_config"
            )
        if self.vision_index_dpi < 50 or self.vision_index_dpi > 600:
            raise GovernanceError(
                f"vision_index_dpi 应在 [50, 600] 区间内，当前值：{self.vision_index_dpi}", code="invalid_config"
            )
        if self.max_vlm_calls_per_doc < 0:
            raise GovernanceError(
                f"max_vlm_calls_per_doc 不可为负数，当前值：{self.max_vlm_calls_per_doc}", code="invalid_config"
            )

    @property
    def needs_model_client(self) -> bool:
        """判断当前配置是否启用了任意需要大模型/视觉/OCR 客户端的能力。"""
        return bool(self.enable_cloud_pdf_first or self.enable_vlm or self.enable_llm_postprocess)

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的配置摘要字典。"""
        return {
            "output_dir": str(self.output_dir),
            "enable_cloud_pdf_first": self.enable_cloud_pdf_first,
            "enable_vlm": self.enable_vlm,
            "enable_llm_postprocess": self.enable_llm_postprocess,
            "enable_llm_html_prune": self.enable_llm_html_prune,
            "enable_title_leveling": self.enable_title_leveling,
            "export_vision_index": self.export_vision_index,
            "vision_index_dpi": self.vision_index_dpi,
            "vision_index_max_pages": self.vision_index_max_pages,
            "lease_timeout_s": self.lease_timeout_s,
            "max_pages": self.max_pages,
            "paddle_model": self.paddle_model,
            "paddle_max_pages": self.paddle_max_pages,
            "max_vlm_calls_per_doc": self.max_vlm_calls_per_doc,
            "simhash_threshold": self.simhash_threshold,
            "fetch_remote_images": self.fetch_remote_images,
            "pptx_strip_av_media": self.pptx_strip_av_media,
            "pptx_max_image_pixels": self.pptx_max_image_pixels,
        }


@dataclass
class AssetBinPart:
    """内容寻址二进制视觉资产对象：按字节 MD5 唯一寻址，避免同一 Logo 或图表重复落盘与重复调用 VLM。"""

    asset_id: str  # 32 位小写 MD5 哈希值
    mime_type: str  # 标准 MIME 类型（如 image/png）
    ext: str  # 规范化扩展名（如 .png）
    rel_path: str  # 相对同构 Markdown 目录的引用路径（如 assets/<stem>/img_<md5>.png）
    size_bytes: int  # 落盘图片字节数
    vlm_description: str = ""  # 缓存的 VLM 视觉摘要（命中去重时直接零成本复用）
    ref_count: int = 1  # 文档内累计引用次数

    def to_uri(self) -> str:
        """生成标准内容寻址逻辑 URI（`asset://<md5>?mime_type=...`）。"""
        return f"asset://{self.asset_id}?mime_type={self.mime_type}"


@dataclass
class ParsedBlock:
    """表示任意异构文档中按自然阅读顺序排列的一个结构化内容块（含双向 SourceMap）。"""

    block_id: str  # 全局唯一块编号（如 p01_table_01 / docx_table_01）
    block_type: str  # 块语义类型：heading / text / list / callout / code / algorithm / formula / image / chart / vector_figure / table / notes
    page_num: int  # 逻辑页码或序号（PDF 页码 / PPT 幻灯片号 / Excel Sheet 序号 / EPUB 章节号 / 流式文档默认 1）
    bbox: list[float]  # 页面坐标系边界框 [x0, y0, x1, y1]（流式文档统一为 [0, 0, 0, 0]）
    markdown: str  # 规范化后的 Markdown 正文内容
    section_path: str = ""  # 当前块所属章节面包屑路径（如 "财务报告 > Q3 指标"）
    heading_level: int = 0  # 标题层级（仅 heading 块使用：1..6，其余为 0）
    crop_image_path: str | None = None  # 关联视觉图片相对路径
    asset_uri: str | None = None  # 内容寻址视觉资产逻辑 URI
    md_source_map: list[int] = field(default_factory=list)  # 在同构 Markdown 中的精确行号闭区间 [start_line, end_line]（1-based）
    pdf_source_map: list[dict[str, Any]] = field(default_factory=list)  # 溯源回原始 PDF 页面的多页坐标映射列表
    metadata: dict[str, Any] = field(default_factory=dict)  # 块级结构化扩展元数据（如 table_json / vlm_description）

    def to_anchor_dict(self) -> dict[str, Any]:
        """构造植入同构 Markdown 注释锚点 `<!-- rag:block {...} -->` 的轻量元数据字典。"""
        payload: dict[str, Any] = {
            "block_id": self.block_id,
            "type": self.block_type,
            "page_num": self.page_num,
            "bbox": [round(float(v), 1) for v in self.bbox],
            "section_path": self.section_path,
        }
        if self.crop_image_path:
            payload["crop_image_path"] = self.crop_image_path
        if self.asset_uri:
            payload["asset_uri"] = self.asset_uri
        # 锚点注释仅保留轻量定位与审计字段，大体积的 vlm_description 与 table_json 保留在正文及 content_list.json 中
        for mk, mv in self.metadata.items():
            if mk in ("vlm_description", "table_json"):
                continue
            payload[mk] = mv
        if self.metadata.get("vlm_description"):
            payload["has_vlm_summary"] = True
        return payload

    def to_content_list_item(self) -> dict[str, Any]:
        """导出供下游 RAG 切片与双向溯源高亮使用的 `content_list.json` 标准化条目。"""
        item: dict[str, Any] = {
            "block_id": self.block_id,
            "type": self.block_type,
            "page_idx": max(self.page_num - 1, 0),
            "page_num": self.page_num,
            "bbox": [round(float(v), 1) for v in self.bbox],
            "section_path": self.section_path,
            "heading_level": self.heading_level,
            "md_source_map": self.md_source_map,
            "pdf_source_map": self.pdf_source_map,
            "text": self.markdown,
        }
        if self.crop_image_path:
            item["img_path"] = self.crop_image_path
        if self.asset_uri:
            item["asset_uri"] = self.asset_uri
        if self.metadata:
            item["metadata"] = self.metadata
        return item


@dataclass
class ParsedPage:
    """表示单个逻辑单元（PDF 单页 / PPT 幻灯片 / Excel Sheet / EPUB 章节）的解析容器。"""

    page_num: int
    page_width: float = 0.0
    page_height: float = 0.0
    unit_title: str = ""
    page_layout: str = "single_column"
    blocks: list[ParsedBlock] = field(default_factory=list)


@dataclass
class ParsedDocumentResult:
    """表示单个异构文档完成治理收敛为同构 Markdown + `content_list.json` 后的完整交付产物。"""

    doc_id: str  # 源文件 SHA-256 前 16 位
    source_path: str  # 脱敏后的相对源路径
    doc_type: str  # 魔数确认的真实源格式
    output_md_path: str  # 同构 Markdown 相对输出路径（拦截/失败时为空串）
    assets_dir: str  # 视觉资产相对目录路径
    total_units: int  # 逻辑单元总数（页数 / 幻灯片数 / Sheet 数 / 章节数）
    elapsed_seconds: float  # 单文档端到端治理耗时（秒）
    governance_status: str  # 最终状态：ok / skipped_empty / skipped_duplicate / skipped_lock / failed
    frontmatter: dict[str, Any]  # 标准 YAML Frontmatter 字典
    content_list_path: str = ""  # 双轨输出 `content_list.json` 相对路径
    vision_index_manifest: str = ""  # 可选全页视觉索引 `vision_index.json` 相对路径
    parser_chain_trace: list[str] = field(default_factory=list)  # 多引擎回退链执行轨迹
    asset_dedup_saved: int = 0  # MD5 内容寻址资产池节省的重复图片存储与 VLM 调用次数
    pages: list[ParsedPage] = field(default_factory=list)  # 逻辑页解析对象列表
    stats: dict[str, Any] = field(default_factory=dict)  # 细粒度解析统计指标
    quality_issues: list[str] = field(default_factory=list)  # 自动化质量门禁告警项

    @property
    def total_blocks(self) -> int:
        """返回文档解析出的结构化内容块总数。"""
        return sum(len(pg.blocks) for pg in self.pages)

    def to_summary_dict(self) -> dict[str, Any]:
        """导出面向 CLI / 审计清单的轻量摘要字典（不含大体积 pages 对象）。"""
        return {
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "doc_type": self.doc_type,
            "governance_status": self.governance_status,
            "output_md_path": self.output_md_path,
            "content_list_path": self.content_list_path,
            "vision_index_manifest": self.vision_index_manifest,
            "assets_dir": self.assets_dir,
            "total_units": self.total_units,
            "total_blocks": self.total_blocks,
            "asset_dedup_saved": self.asset_dedup_saved,
            "elapsed_seconds": self.elapsed_seconds,
            "parser_chain_trace": list(self.parser_chain_trace),
            "stats": dict(self.stats),
            "quality_issues": list(self.quality_issues),
        }


__all__ = [
    "AssetBinPart",
    "FallbackError",
    "GovernanceConfig",
    "GovernanceError",
    "LeaseExpiredError",
    "ParsedBlock",
    "ParsedDocumentResult",
    "ParsedPage",
    "SecurityViolationError",
    "UnsupportedFormatError",
    "extract_fallback_reason",
    "make_fallback_error",
]
