"""OmniLoom 文档资产知识治理六阶段编排管线与多引擎回退路由器。

核心架构：
1. 阶段 1 · 智能入库扫描与魔数安全门禁：
   - 拦截 Office 编辑期临时锁文件（`~$*.docx`）与系统隐藏侧车文件（`._*` / `.DS_Store`）；
   - 校验文件名安全性并执行二进制魔数 + ZIP 容器清单真实格式探测，识破伪造后缀；
2. 阶段 2 · 精确去重门禁（SHA-256）：拦截内容逐字节一致的重复副本，零冗余解析开销；
3. 阶段 3 · 优先级多引擎回退链（`ParserChainRouter`）：
   - 按魔数确认后的真实类型调度有序解析链，捕获 `FallbackError` 自动降级并留痕 `parser_chain_trace`；
   - 全程挂载 `ExecutionLease` 单文档超时预算守卫，通过统一 `ModelClientProtocol` 按需注入视觉版面模型、VLM 与 LLM 后处理器；
4. 阶段 4 · 统一双轨原子收敛：全部 16+ 异构格式统一原子落盘为同构 Markdown（YAML Frontmatter + `<!-- rag:block -->` 锚点）
   与伴生 `content_list.json`（含 `md_source_map` + `pdf_source_map`），可选同步导出 `vision_index.json`；
5. 阶段 5 · 近重复检测（64-bit SimHash）：跨文档识别微调改版/近重复文件并打标预警；
6. 阶段 6 · 增强自动化质量门禁审计：核查 Frontmatter 契约、正文长度、自适应代码围栏配平、
   本地图片零断链、伴生 `content_list.json` 与 PDF 物理坐标合法性，原子落盘 `governance_manifest.json`。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from omniloom.contracts import ModelClientProtocol
from omniloom.errors import FallbackError, LeaseExpiredError

from .base_parser import BaseDocumentParser
from .extensions import ExecutionLease, export_vision_index_pages
from .file_detector import (
    atomic_output_path,
    guess_file_type,
    is_office_temp_lock_file,
    validate_safe_filename,
)
from .models import GovernanceConfig, ParsedDocumentResult, extract_fallback_reason
from .office_parsers import (
    DOCXDocumentParser,
    DOCXVisualEscalationParser,
    LegacyOfficeParser,
    PPTXDocumentParser,
    PPTXVisualVLParser,
    XLSXDocumentParser,
)
from .pdf_parser import PaddleOCRVLParser, PDFPlainFallbackParser
from .postprocessor import (
    ResilientLLMPostprocessor,
    make_vlm_describer,
    resolve_model_client,
)
from .text_utils import compute_file_sha256, simhash_hamming_distance
from .web_text_parsers import (
    CSVTSVDocumentParser,
    EPUBDocumentParser,
    HTMLDocumentParser,
    ImageDocumentParser,
    MarkdownNormalizer,
    MarkItDownFallbackParser,
    XMLDocumentParser,
)

# 声明治理管线支持的全部 16+ 异构格式候选扩展名（最终路由一律以魔数探测结果为准）
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".doc",
    ".ppt",
    ".xls",
    ".md",
    ".markdown",
    ".txt",
    ".html",
    ".htm",
    ".xml",
    ".csv",
    ".tsv",
    ".epub",
    ".rtf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".gif",
}


def audit_image_links(md_path: Path) -> tuple[int, list[str]]:
    """核查同构 Markdown 中全部本地相对图片链接是否物理存在，返回 `(本地图总数, 断链列表)`。"""
    txt = md_path.read_text(encoding="utf-8")
    refs = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", txt)
    broken: list[str] = []
    local_cnt = 0
    for ref in refs:
        if ref.startswith(("http://", "https://", "data:")):
            continue
        local_cnt += 1
        if not (md_path.parent / ref).exists():
            broken.append(ref)
    return local_cnt, broken


class ParserChainRouter:
    """全格式优先级多引擎回退路由工厂：按魔数真实类型顺序尝试解析链，遇 `FallbackError` 自动无缝降级。"""

    def __init__(
        self,
        model_client: ModelClientProtocol | None = None,
        *,
        paddle_client: Any | None = None,
        enable_cloud_pdf_first: bool = False,
        paddle_model: str | None = None,
        paddle_max_pages: int = 100,
    ) -> None:
        client = model_client or paddle_client
        self.model_client = client

        pdf_chain: list[BaseDocumentParser] = []
        if enable_cloud_pdf_first and client is not None:
            pdf_chain.append(
                PaddleOCRVLParser(model_client=client, model=paddle_model, max_pages=paddle_max_pages)
            )
        pdf_chain.append(PDFPlainFallbackParser())

        markitdown_fb = MarkItDownFallbackParser()
        docx_chain: list[BaseDocumentParser] = []
        if enable_cloud_pdf_first and client is not None:
            docx_chain.append(
                DOCXVisualEscalationParser(model_client=client, model=paddle_model, max_pages=paddle_max_pages)
            )
        docx_chain.extend([DOCXDocumentParser(), markitdown_fb])

        pptx_chain: list[BaseDocumentParser] = []
        if enable_cloud_pdf_first and client is not None:
            pptx_chain.append(
                PPTXVisualVLParser(
                    model_client=client, model=paddle_model, max_pages=max(paddle_max_pages, 120)
                )
            )
        pptx_chain.extend([PPTXDocumentParser(), markitdown_fb])

        self._chains: dict[str, list[BaseDocumentParser]] = {
            "pdf": pdf_chain,
            "docx": docx_chain,
            "pptx": pptx_chain,
            "xlsx": [XLSXDocumentParser(), markitdown_fb],
            "doc": [LegacyOfficeParser(), markitdown_fb],
            "ppt": [LegacyOfficeParser(), markitdown_fb],
            "xls": [LegacyOfficeParser(), markitdown_fb],
            "md": [MarkdownNormalizer()],
            "txt": [MarkdownNormalizer()],
            "html": [HTMLDocumentParser(), markitdown_fb],
            "xml": [XMLDocumentParser(), markitdown_fb],
            "csv": [CSVTSVDocumentParser(doc_type="csv"), markitdown_fb],
            "tsv": [CSVTSVDocumentParser(doc_type="tsv"), markitdown_fb],
            "epub": [EPUBDocumentParser(), markitdown_fb],
            "image": [ImageDocumentParser()],
            "rtf": [markitdown_fb],
        }

    def register_chain(self, doc_type: str, parsers: list[BaseDocumentParser]) -> None:
        """为指定文档类型自定义或覆盖解析器优先级回退链（便于扩展与测试）。"""
        self._chains[doc_type.lower()] = list(parsers)

    def get_chain(self, detected_type: str) -> list[BaseDocumentParser]:
        """根据魔数探测确认的真实文档类型返回有序解析引擎链。"""
        key = detected_type.lower()
        if key not in self._chains:
            return [MarkItDownFallbackParser()]
        return list(self._chains[key])

    def parse_with_fallback(
        self,
        detected_type: str,
        file_path: Path,
        raw_root: Path,
        output_root: Path,
        *,
        raise_on_timeout: bool = False,
        **kwargs: Any,
    ) -> ParsedDocumentResult:
        """沿优先级回退链顺序尝试解析引擎；捕获 `FallbackError` 自动降级并记录完整轨迹。"""
        chain = self.get_chain(detected_type)
        trace: list[str] = []
        last_err = ""

        for parser in chain:
            try:
                res = parser.parse(file_path=file_path, raw_root=raw_root, output_root=output_root, **kwargs)
                trace.append(f"{parser.parser_name}:ok")
                res.parser_chain_trace = trace
                res.frontmatter["parser_chain_trace"] = trace
                if any((":fallback(" in step or ":error(" in step) for step in trace):
                    res.quality_issues.append(f"degraded_fallback:{' -> '.join(trace)}")
                return res
            except LeaseExpiredError as le:
                trace.append(f"{parser.parser_name}:timeout(lease_expired)")
                if raise_on_timeout:
                    raise
                last_err = f"LeaseExpiredError: {le}"
                break
            except FallbackError as fbe:
                reason = extract_fallback_reason(fbe)
                if reason == "native_xml_preferred":
                    trace.append(f"{parser.parser_name}:route({reason})")
                else:
                    trace.append(f"{parser.parser_name}:fallback({reason})")
                last_err = str(fbe)
                continue
            except Exception as exc:
                trace.append(f"{parser.parser_name}:error({type(exc).__name__})")
                last_err = f"{type(exc).__name__}: {exc}"
                continue

        rel_src = (
            str(file_path.resolve().relative_to(raw_root.resolve()))
            if raw_root.resolve() in file_path.resolve().parents
            else file_path.name
        )
        sha = compute_file_sha256(file_path) if file_path.exists() else "0" * 64
        issue_prefix = "lease_expired" if last_err.startswith("LeaseExpiredError") else "all_parsers_failed"
        return ParsedDocumentResult(
            doc_id=sha[:16],
            source_path=rel_src,
            doc_type=detected_type,
            output_md_path="",
            assets_dir="",
            total_units=0,
            elapsed_seconds=0.0,
            governance_status="failed",
            frontmatter={"doc_id": sha[:16], "doc_type": detected_type, "parser_chain_trace": trace},
            parser_chain_trace=trace,
            quality_issues=[f"{issue_prefix}:{last_err[:180]}"],
        )


UnifiedDocumentRouter = ParserChainRouter


class KnowledgeGovernancePipeline:
    """OmniLoom 企业级六阶段全格式文档资产知识治理管线。

    设计亮点：
    - 统一依赖注入 `model_client: ModelClientProtocol | None = None`，彻底消除内部私有 HTTP 客户端；
    - 默认纯离线零密钥模式即可覆盖 PDF/DOCX/PPTX/XLSX/HTML/XML/MD/CSV/TSV/EPUB/IMG/RTF 等 16+ 格式；
    - 开启 `enable_cloud_pdf_first` / `enable_vlm` / `enable_llm_postprocess` 时自动复用 `model_client`（未传入则懒加载 `OmniModelClient`）；
    - 提供单文件治理 `govern_file()`、目录批量治理 `govern_directory()` 与质量门禁审计 `audit_directory()`。
    """

    def __init__(
        self,
        config: GovernanceConfig | None = None,
        *,
        model_client: ModelClientProtocol | None = None,
        vlm_describer: Callable[[bytes, str], str] | None = None,
        llm_client: ResilientLLMPostprocessor | None = None,
        paddle_client: Any | None = None,
        enable_cloud_pdf_first: bool | None = None,
        enable_vlm: bool | None = None,
        enable_llm_postprocess: bool | None = None,
        paddle_model: str | None = None,
        paddle_max_pages: int | None = None,
        per_doc_timeout_seconds: float | None = None,
        enable_vision_index: bool | None = None,
        vision_index_max_pages: int | None = None,
        max_pages: int | None = None,
        env_file: str | Path | None = None,
    ) -> None:
        base_cfg = config if config is not None else GovernanceConfig()
        # 合并显式关键字覆写参数
        self.config = GovernanceConfig(
            output_dir=base_cfg.output_dir,
            enable_cloud_pdf_first=(
                enable_cloud_pdf_first if enable_cloud_pdf_first is not None else base_cfg.enable_cloud_pdf_first
            ),
            enable_vlm=enable_vlm if enable_vlm is not None else base_cfg.enable_vlm,
            enable_llm_postprocess=(
                enable_llm_postprocess if enable_llm_postprocess is not None else base_cfg.enable_llm_postprocess
            ),
            enable_llm_html_prune=base_cfg.enable_llm_html_prune,
            enable_title_leveling=base_cfg.enable_title_leveling,
            export_vision_index=(
                enable_vision_index if enable_vision_index is not None else base_cfg.export_vision_index
            ),
            vision_index_dpi=base_cfg.vision_index_dpi,
            vision_index_max_pages=(
                vision_index_max_pages if vision_index_max_pages is not None else base_cfg.vision_index_max_pages
            ),
            lease_timeout_s=(
                per_doc_timeout_seconds if per_doc_timeout_seconds is not None else base_cfg.lease_timeout_s
            ),
            max_pages=max_pages if max_pages is not None else base_cfg.max_pages,
            paddle_model=paddle_model if paddle_model is not None else base_cfg.paddle_model,
            paddle_max_pages=paddle_max_pages if paddle_max_pages is not None else base_cfg.paddle_max_pages,
            max_vlm_calls_per_doc=base_cfg.max_vlm_calls_per_doc,
            simhash_threshold=base_cfg.simhash_threshold,
            fetch_remote_images=base_cfg.fetch_remote_images,
            env_file=env_file if env_file is not None else base_cfg.env_file,
            pptx_strip_av_media=base_cfg.pptx_strip_av_media,
            pptx_max_image_pixels=base_cfg.pptx_max_image_pixels,
        )

        provided_client = model_client or paddle_client
        # 仅当配置显式开启需要模型客户端的功能且外部未注入自定义回调/客户端时才懒加载 OmniModelClient
        need_lazy_client = (
            (self.config.enable_cloud_pdf_first and provided_client is None)
            or (self.config.enable_vlm and vlm_describer is None and provided_client is None)
            or (self.config.enable_llm_postprocess and llm_client is None and provided_client is None)
        )
        self.model_client = resolve_model_client(
            provided_client,
            needed=need_lazy_client,
            env_file=self.config.env_file,
        )

        self.vlm_describer = vlm_describer
        if self.vlm_describer is None and self.config.enable_vlm and self.model_client is not None:
            self.vlm_describer = make_vlm_describer(self.model_client)

        self.llm_client = llm_client
        if self.llm_client is None and self.config.enable_llm_postprocess and self.model_client is not None:
            self.llm_client = ResilientLLMPostprocessor(model_client=self.model_client)

        self.router = ParserChainRouter(
            model_client=self.model_client,
            enable_cloud_pdf_first=self.config.enable_cloud_pdf_first,
            paddle_model=self.config.paddle_model,
            paddle_max_pages=self.config.paddle_max_pages,
        )
        self.per_doc_timeout_seconds = self.config.lease_timeout_s
        self.enable_vision_index = self.config.export_vision_index
        self.vision_index_max_pages = self.config.vision_index_max_pages

    @staticmethod
    def audit_governed_markdown(
        md_path: Path,
        content_list_path: Path | None = None,
        *,
        check_image_links: bool = True,
    ) -> list[str]:
        """自动化治理质量门禁审计：核查 YAML Frontmatter、正文长度、代码围栏配平、本地图链与 `content_list.json`。"""
        issues: list[str] = []
        content = md_path.read_text(encoding="utf-8")
        if not content.startswith("---\n"):
            return ["missing_yaml_frontmatter"]
        parts = content.split("\n---\n", 1)
        if len(parts) < 2:
            return ["unclosed_yaml_frontmatter"]
        try:
            fm = yaml.safe_load(parts[0][4:])
            for req_key in ("doc_id", "doc_type", "file_sha256", "content_simhash", "governance_status"):
                if req_key not in (fm or {}):
                    issues.append(f"missing_fm_key:{req_key}")
        except Exception:
            return ["invalid_yaml_frontmatter"]

        body = parts[1].strip()
        if len(body) < 20:
            issues.append("governed_body_too_short")

        # 自适应反引号代码围栏配平校验（支持 ``` 与 ```` 等长匹配）
        open_fence: str | None = None
        for ln in body.splitlines():
            m_f = re.match(r"^(`{3,})", ln.strip())
            if m_f:
                ticks = m_f.group(1)
                if open_fence is None:
                    open_fence = ticks
                elif len(ticks) >= len(open_fence) and ln.strip() == ticks:
                    open_fence = None
        if open_fence is not None:
            issues.append("unbalanced_code_fence")

        if check_image_links:
            _, broken = audit_image_links(md_path)
            if broken:
                issues.append(f"broken_local_images:{len(broken)}")

        if content_list_path is not None:
            if not content_list_path.exists():
                issues.append("missing_content_list_json")
            else:
                try:
                    cl = json.loads(content_list_path.read_text(encoding="utf-8"))
                    if "blocks" not in cl or not isinstance(cl["blocks"], list):
                        issues.append("invalid_content_list_schema")
                    elif cl.get("doc_type") == "pdf" and cl["blocks"]:
                        last_pnum = 0
                        invalid_bbox_cnt = 0
                        for b_item in cl["blocks"]:
                            pnum = int(b_item.get("page_num", 1))
                            if pnum < last_pnum:
                                issues.append(f"layout_order_violation:page_inversion:{last_pnum}->{pnum}")
                            last_pnum = max(last_pnum, pnum)
                            bb = b_item.get("bbox")
                            if (
                                not isinstance(bb, list)
                                or len(bb) != 4
                                or float(bb[2]) < float(bb[0])
                                or float(bb[3]) < float(bb[1])
                            ):
                                invalid_bbox_cnt += 1
                        if invalid_bbox_cnt > 0:
                            issues.append(f"invalid_pdf_bbox_count:{invalid_bbox_cnt}")
                except Exception:
                    issues.append("corrupt_content_list_json")
        return issues

    @classmethod
    def audit_directory(cls, governed_dir: str | Path) -> dict[str, Any]:
        """对已治理输出目录中全部同构 Markdown 文件与伴生 `content_list.json` 执行批量质量门禁审计。"""
        root = Path(governed_dir).resolve()
        md_files = sorted(p for p in root.rglob("*.md") if p.is_file() and not p.name.startswith("._"))
        file_reports: list[dict[str, Any]] = []
        passed = 0
        for md_p in md_files:
            cl_p = md_p.with_name(f"{md_p.stem}.content_list.json")
            issues = cls.audit_governed_markdown(md_p, content_list_path=cl_p, check_image_links=True)
            img_cnt, broken = audit_image_links(md_p)
            block_count = 0
            if cl_p.exists():
                try:
                    block_count = int(json.loads(cl_p.read_text(encoding="utf-8")).get("total_blocks", 0))
                except Exception:
                    block_count = 0
            ok = len(issues) == 0
            if ok:
                passed += 1
            file_reports.append(
                {
                    "md_path": str(md_p.relative_to(root)),
                    "content_list_exists": cl_p.exists(),
                    "block_count": block_count,
                    "local_image_links": img_cnt,
                    "broken_images": broken,
                    "passed": ok,
                    "issues": issues,
                }
            )
        total = len(file_reports)
        return {
            "governed_dir": str(root),
            "total_docs": total,
            "passed_docs": passed,
            "failed_docs": total - passed,
            "pass_rate": round((passed / total * 100.0), 2) if total else 100.0,
            "files": file_reports,
        }

    def govern_file(
        self,
        file_path: str | Path,
        output_dir: str | Path | None = None,
        *,
        raw_root: str | Path | None = None,
        max_pages: int | None = None,
        export_vision_index: bool | None = None,
        raise_on_timeout: bool = False,
    ) -> ParsedDocumentResult:
        """对单个本地文件执行完整端到端治理（安检 -> 魔数识真 -> 多引擎回退链 -> 双轨落盘 -> 质量门禁）。"""
        fpath = Path(file_path).expanduser().resolve()
        out_root = Path(output_dir if output_dir is not None else self.config.output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        root_dir = Path(raw_root).expanduser().resolve() if raw_root is not None else fpath.parent

        if not fpath.exists() or not fpath.is_file():
            return ParsedDocumentResult(
                doc_id="",
                source_path=fpath.name,
                doc_type="unknown",
                output_md_path="",
                assets_dir="",
                total_units=0,
                elapsed_seconds=0.0,
                governance_status="failed",
                frontmatter={},
                quality_issues=["file_not_found_or_not_regular_file"],
            )

        if is_office_temp_lock_file(fpath):
            return ParsedDocumentResult(
                doc_id="",
                source_path=fpath.name,
                doc_type="office_lock",
                output_md_path="",
                assets_dir="",
                total_units=0,
                elapsed_seconds=0.0,
                governance_status="skipped_lock",
                frontmatter={},
                parser_chain_trace=["file_detector:blocked_office_temp_lock"],
                quality_issues=["office_temp_lock_file_blocked"],
            )

        safe_ok, safe_reason = validate_safe_filename(fpath.name)
        if not safe_ok:
            return ParsedDocumentResult(
                doc_id="",
                source_path=fpath.name,
                doc_type="invalid",
                output_md_path="",
                assets_dir="",
                total_units=0,
                elapsed_seconds=0.0,
                governance_status="failed",
                frontmatter={},
                parser_chain_trace=[f"file_detector:{safe_reason}"],
                quality_issues=[safe_reason],
            )

        if fpath.stat().st_size == 0:
            return ParsedDocumentResult(
                doc_id="",
                source_path=fpath.name,
                doc_type=fpath.suffix.lstrip(".").lower() or "unknown",
                output_md_path="",
                assets_dir="",
                total_units=0,
                elapsed_seconds=0.0,
                governance_status="skipped_empty",
                frontmatter={},
                parser_chain_trace=["file_detector:blocked_zero_byte_file"],
                quality_issues=["empty_zero_byte_file"],
            )

        detected_type, is_spoofed, detect_detail = guess_file_type(fpath)
        eff_max_pages = max_pages if max_pages is not None else self.config.max_pages
        eff_vision = export_vision_index if export_vision_index is not None else self.config.export_vision_index

        lease = ExecutionLease(timeout_seconds=self.config.lease_timeout_s, doc_label=fpath.name)
        res = self.router.parse_with_fallback(
            detected_type=detected_type,
            file_path=fpath,
            raw_root=root_dir,
            output_root=out_root,
            raise_on_timeout=raise_on_timeout,
            vlm_describer=self.vlm_describer,
            llm_client=self.llm_client,
            max_vlm_calls_per_doc=self.config.max_vlm_calls_per_doc,
            enable_vision_index=eff_vision,
            vision_index_max_pages=self.config.vision_index_max_pages,
            enable_llm_prune=self.config.enable_llm_html_prune,
            enable_title_leveling=self.config.enable_title_leveling,
            fetch_remote_images=self.config.fetch_remote_images,
            max_pages=eff_max_pages,
            pptx_strip_av_media=self.config.pptx_strip_av_media,
            pptx_max_image_pixels=self.config.pptx_max_image_pixels,
            lease=lease,
        )
        res.frontmatter["magic_detect"] = detect_detail
        res.frontmatter["extension_spoofed"] = is_spoofed
        if is_spoofed:
            res.quality_issues.append(
                f"spoofed_extension_corrected:{fpath.suffix.lower()}->{detected_type}({detect_detail})"
            )

        vision_manifest_rel = str(res.frontmatter.get("vision_index_manifest", ""))
        if eff_vision and res.governance_status == "ok" and detected_type == "pdf" and not vision_manifest_rel:
            v_limit = min(self.config.vision_index_max_pages, eff_max_pages) if eff_max_pages else self.config.vision_index_max_pages
            v_info = export_vision_index_pages(
                fpath,
                out_root,
                dpi=self.config.vision_index_dpi,
                max_pages=v_limit,
                lease=lease,
            )
            vision_manifest_rel = str(v_info.get("manifest_rel_path", ""))
            if int(v_info.get("exported_pages", 0)) < int(v_info.get("total_pages", 0)):
                res.quality_issues.append(
                    f"vision_index_truncated:{v_info.get('exported_pages')}/{v_info.get('total_pages')}"
                )
        res.vision_index_manifest = vision_manifest_rel

        if res.governance_status == "ok" and res.output_md_path:
            cl_abs = (out_root / res.content_list_path) if res.content_list_path else None
            audit_issues = self.audit_governed_markdown(
                out_root / res.output_md_path,
                content_list_path=cl_abs,
                check_image_links=True,
            )
            res.quality_issues.extend(audit_issues)

        return res

    def govern_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path | None = None,
        *,
        simhash_threshold: int | None = None,
        max_pages: int | None = None,
        max_vlm_calls_per_doc: int | None = None,
    ) -> dict[str, Any]:
        """对输入目录下全部异构文档执行六阶段端到端治理，输出同构 Markdown、`content_list.json` 与 `governance_manifest.json`。"""
        raw_root = Path(input_dir).expanduser().resolve()
        output_root = Path(output_dir if output_dir is not None else self.config.output_dir).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        eff_simhash = simhash_threshold if simhash_threshold is not None else self.config.simhash_threshold
        eff_max_pages = max_pages if max_pages is not None else self.config.max_pages
        eff_vlm_budget = (
            max_vlm_calls_per_doc if max_vlm_calls_per_doc is not None else self.config.max_vlm_calls_per_doc
        )

        all_candidates = sorted(p for p in raw_root.rglob("*") if p.is_file())

        seen_sha256: dict[str, str] = {}
        seen_simhashes: list[tuple[str, str]] = []
        records: list[dict[str, Any]] = []

        for fpath in all_candidates:
            rel_src = str(fpath.resolve().relative_to(raw_root))

            # 跳过浏览器“另存为完整网页”生成的同名 <stem>_files/ 伴生资源目录
            is_html_sidecar = False
            for anc in fpath.parents:
                if anc == raw_root or anc == anc.parent:
                    break
                if anc.name.endswith("_files"):
                    stem_base = anc.name[:-6]
                    if stem_base and (
                        (anc.parent / f"{stem_base}.html").exists() or (anc.parent / f"{stem_base}.htm").exists()
                    ):
                        is_html_sidecar = True
                        break
            if is_html_sidecar:
                continue

            # 阶段 1A：拦截 Office 临时锁文件与系统侧车文件
            if is_office_temp_lock_file(fpath):
                if fpath.name.startswith(("._", ".DS_Store")):
                    continue
                records.append(
                    {
                        "source_path": rel_src,
                        "doc_type": "office_lock",
                        "doc_id": "",
                        "governance_status": "skipped_lock",
                        "output_md_path": "",
                        "content_list_path": "",
                        "elapsed_seconds": 0.0,
                        "parser_chain_trace": ["file_detector:blocked_office_temp_lock"],
                        "stats": {},
                        "quality_issues": ["office_temp_lock_file_blocked"],
                    }
                )
                continue

            # 阶段 1B：文件名安检 + 二进制魔数探测
            safe_ok, safe_reason = validate_safe_filename(fpath.name)
            if not safe_ok:
                records.append(
                    {
                        "source_path": rel_src,
                        "doc_type": "invalid",
                        "doc_id": "",
                        "governance_status": "failed",
                        "output_md_path": "",
                        "content_list_path": "",
                        "elapsed_seconds": 0.0,
                        "parser_chain_trace": [f"file_detector:{safe_reason}"],
                        "stats": {},
                        "quality_issues": [safe_reason],
                    }
                )
                continue

            if fpath.suffix.lower() not in SUPPORTED_EXTENSIONS and fpath.name.startswith("."):
                continue

            if fpath.stat().st_size == 0:
                records.append(
                    {
                        "source_path": rel_src,
                        "doc_type": fpath.suffix.lstrip(".").lower() or "unknown",
                        "doc_id": "",
                        "governance_status": "skipped_empty",
                        "output_md_path": "",
                        "content_list_path": "",
                        "elapsed_seconds": 0.0,
                        "parser_chain_trace": ["file_detector:blocked_zero_byte_file"],
                        "stats": {},
                        "quality_issues": ["empty_zero_byte_file"],
                    }
                )
                continue

            detected_type, is_spoofed, detect_detail = guess_file_type(fpath)
            if detected_type == "unknown" and fpath.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            # 阶段 2：SHA-256 精确去重门禁
            file_sha = compute_file_sha256(fpath)
            if file_sha in seen_sha256:
                records.append(
                    {
                        "source_path": rel_src,
                        "doc_type": detected_type,
                        "magic_detect": detect_detail,
                        "extension_spoofed": is_spoofed,
                        "doc_id": file_sha[:16],
                        "governance_status": "skipped_duplicate",
                        "duplicate_of": seen_sha256[file_sha],
                        "output_md_path": "",
                        "content_list_path": "",
                        "elapsed_seconds": 0.0,
                        "parser_chain_trace": ["sha256_dedup:exact_duplicate_blocked"],
                        "stats": {},
                        "quality_issues": [f"exact_duplicate_of:{seen_sha256[file_sha]}"],
                    }
                )
                continue

            # 阶段 3 & 4：沿优先级回退链执行解析并双轨落盘
            lease = ExecutionLease(timeout_seconds=self.config.lease_timeout_s, doc_label=rel_src)
            res = self.router.parse_with_fallback(
                detected_type=detected_type,
                file_path=fpath,
                raw_root=raw_root,
                output_root=output_root,
                vlm_describer=self.vlm_describer,
                llm_client=self.llm_client,
                max_vlm_calls_per_doc=eff_vlm_budget,
                enable_vision_index=self.config.export_vision_index,
                vision_index_max_pages=self.config.vision_index_max_pages,
                enable_llm_prune=self.config.enable_llm_html_prune,
                enable_title_leveling=self.config.enable_title_leveling,
                fetch_remote_images=self.config.fetch_remote_images,
                max_pages=eff_max_pages,
                pptx_strip_av_media=self.config.pptx_strip_av_media,
                pptx_max_image_pixels=self.config.pptx_max_image_pixels,
                lease=lease,
            )
            if is_spoofed:
                res.quality_issues.append(
                    f"spoofed_extension_corrected:{fpath.suffix.lower()}->{detected_type}({detect_detail})"
                )

            vision_manifest_rel = str(res.frontmatter.get("vision_index_manifest", ""))
            if (
                self.config.export_vision_index
                and res.governance_status == "ok"
                and detected_type == "pdf"
                and not vision_manifest_rel
            ):
                v_limit = (
                    min(self.config.vision_index_max_pages, eff_max_pages)
                    if eff_max_pages
                    else self.config.vision_index_max_pages
                )
                v_info = export_vision_index_pages(
                    fpath,
                    output_root,
                    dpi=self.config.vision_index_dpi,
                    max_pages=v_limit,
                    lease=lease,
                )
                vision_manifest_rel = str(v_info.get("manifest_rel_path", ""))
                if int(v_info.get("exported_pages", 0)) < int(v_info.get("total_pages", 0)):
                    res.quality_issues.append(
                        f"vision_index_truncated:{v_info.get('exported_pages')}/{v_info.get('total_pages')}"
                    )

            # 阶段 5 & 6：近重复 SimHash 预警与质量门禁审计
            near_dup_of = None
            if res.governance_status == "ok" and res.output_md_path:
                seen_sha256[file_sha] = rel_src
                cur_sim = str(res.frontmatter.get("content_simhash", ""))
                if cur_sim and cur_sim != "0" * 16:
                    for prev_sim, prev_path in seen_simhashes:
                        if simhash_hamming_distance(cur_sim, prev_sim) <= eff_simhash:
                            near_dup_of = prev_path
                            res.quality_issues.append(f"near_duplicate_of:{prev_path}")
                            break
                    seen_simhashes.append((cur_sim, rel_src))

                cl_abs = (output_root / res.content_list_path) if res.content_list_path else None
                audit_issues = self.audit_governed_markdown(
                    output_root / res.output_md_path,
                    content_list_path=cl_abs,
                    check_image_links=True,
                )
                res.quality_issues.extend(audit_issues)

            records.append(
                {
                    "source_path": res.source_path,
                    "doc_type": res.doc_type,
                    "magic_detect": detect_detail,
                    "extension_spoofed": is_spoofed,
                    "doc_id": res.doc_id,
                    "governance_status": res.governance_status,
                    "degraded_fallback": any(q.startswith("degraded_fallback:") for q in res.quality_issues),
                    "near_duplicate_of": near_dup_of,
                    "output_md_path": res.output_md_path,
                    "content_list_path": res.content_list_path,
                    "vision_index_manifest": vision_manifest_rel,
                    "assets_dir": res.assets_dir,
                    "asset_dedup_saved": res.asset_dedup_saved,
                    "parser_chain_trace": res.parser_chain_trace,
                    "total_units": res.total_units,
                    "total_blocks": res.total_blocks,
                    "elapsed_seconds": res.elapsed_seconds,
                    "stats": res.stats,
                    "quality_issues": res.quality_issues,
                }
            )

        summary = {
            "pipeline_version": "3.2.0",
            "total_scanned": len(records),
            "succeeded": sum(1 for r in records if r["governance_status"] == "ok"),
            "skipped_empty": sum(1 for r in records if r["governance_status"] == "skipped_empty"),
            "skipped_duplicate": sum(1 for r in records if r["governance_status"] == "skipped_duplicate"),
            "skipped_lock": sum(1 for r in records if r["governance_status"] == "skipped_lock"),
            "failed": sum(1 for r in records if r["governance_status"] == "failed"),
            "degraded_fallbacks": sum(1 for r in records if r.get("degraded_fallback")),
            "spoofed_extensions_caught": sum(1 for r in records if r.get("extension_spoofed")),
            "total_asset_dedup_saved": sum(int(r.get("asset_dedup_saved", 0)) for r in records),
            "total_blocks": sum(int(r.get("total_blocks", 0)) for r in records),
            "formats_covered": sorted({r["doc_type"] for r in records if r["governance_status"] == "ok"}),
            "records": records,
        }
        manifest_path = output_root / "governance_manifest.json"
        with atomic_output_path(manifest_path) as tmp_m:
            tmp_m.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return summary

    def run_directory(
        self,
        raw_root: Path,
        output_root: Path,
        simhash_threshold: int = 3,
        max_vlm_calls_per_doc: int = 24,
    ) -> dict[str, Any]:
        """`govern_directory()` 的兼容别名。"""
        return self.govern_directory(
            raw_root,
            output_root,
            simhash_threshold=simhash_threshold,
            max_vlm_calls_per_doc=max_vlm_calls_per_doc,
        )


# SDK 主推荐简洁别名
GovernanceEngine = KnowledgeGovernancePipeline


def govern_file(
    file_path: str | Path,
    output_dir: str | Path = "governed_out",
    *,
    config: GovernanceConfig | None = None,
    model_client: ModelClientProtocol | None = None,
    **kwargs: Any,
) -> ParsedDocumentResult:
    """顶层便捷单文件治理接口：一行代码将任意异构文档收敛为同构 Markdown + `content_list.json`。"""
    cfg = config if config is not None else GovernanceConfig(output_dir=output_dir)
    pipeline = KnowledgeGovernancePipeline(config=cfg, model_client=model_client, **kwargs)
    return pipeline.govern_file(file_path, output_dir=output_dir)


def govern_directory(
    input_dir: str | Path,
    output_dir: str | Path = "governed_out",
    *,
    config: GovernanceConfig | None = None,
    model_client: ModelClientProtocol | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """顶层便捷目录批量治理接口：一行代码执行六阶段去重、解析、双轨落盘与质量门禁审计。"""
    cfg = config if config is not None else GovernanceConfig(output_dir=output_dir)
    pipeline = KnowledgeGovernancePipeline(config=cfg, model_client=model_client, **kwargs)
    return pipeline.govern_directory(input_dir, output_dir=output_dir)


__all__ = [
    "GovernanceEngine",
    "KnowledgeGovernancePipeline",
    "ParserChainRouter",
    "SUPPORTED_EXTENSIONS",
    "UnifiedDocumentRouter",
    "audit_image_links",
    "govern_directory",
    "govern_file",
]
