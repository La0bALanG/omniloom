"""OmniLoom 知识治理统一抽象基类：原子落盘 + MD5 内容寻址资产池 + 双向 SourceMap + `content_list.json` 双轨导出。

核心契约：
1. 统一生成标准 YAML Frontmatter（含 `doc_id` / `doc_type` / `file_sha256` / `content_simhash` / `stats`）；
2. 统一维护 `ContentAddressedAssetPool`，实现跨页/跨章节重复图片与 Logo 字节级 MD5 去重与 VLM 摘要缓存；
3. 统一在渲染同构 Markdown 时自动回填每个 `ParsedBlock.md_source_map = [start_line, end_line]`，
   通过 `atomic_output_path()` 原子落盘 `.md` 与伴生 `.content_list.json`；
4. 所有对外路径严格脱敏为相对路径，绝不泄露宿主机绝对路径。
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from .file_detector import atomic_output_path
from .models import ParsedDocumentResult, ParsedPage
from .text_utils import (
    ContentAddressedAssetPool,
    compute_file_sha256,
    compute_text_simhash,
    extract_doc_date,
    extract_version_tag,
)

TZ_SHANGHAI = timezone(timedelta(hours=8))


class BaseDocumentParser(ABC):
    """异构文档解析器抽象基类：全部格式解析器继承此类，保证 100% 收敛为同构 Markdown + `content_list.json`。"""

    doc_type: str = "unknown"
    parser_name: str = "base_parser_v3.2"

    def resolve_output_paths(
        self,
        source_path: Path,
        raw_root: Path,
        output_root: Path,
        create_assets_dir: bool = False,
    ) -> tuple[Path, Path, str, str]:
        """计算统一的输出 `.md` 路径、视觉资产目录、无空格资产相对前缀及源文件脱敏相对路径。"""
        try:
            rel_src = str(source_path.resolve().relative_to(raw_root.resolve()))
        except ValueError:
            rel_src = source_path.name

        out_dir = output_root / self.doc_type
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = source_path.stem
        out_md_path = out_dir / f"{stem}.md"
        # 将资产目录名中的空白字符替换为下划线，避免 CommonMark/Obsidian 图片链接因含空格而渲染失效
        safe_asset_stem = re.sub(r"\s+", "_", stem).strip("_") or "doc"
        assets_rel_prefix = f"assets/{safe_asset_stem}"
        assets_dir = out_dir / assets_rel_prefix
        if create_assets_dir:
            assets_dir.mkdir(parents=True, exist_ok=True)
        return out_md_path, assets_dir, assets_rel_prefix, rel_src

    def create_asset_pool(
        self,
        assets_dir: Path,
        assets_rel_prefix: str,
        *,
        max_image_side: int | None = None,
    ) -> ContentAddressedAssetPool:
        """创建单文档级 MD5 内容寻址图片资产池（延迟按需建目录，重复图片自动零成本复用）。"""
        return ContentAddressedAssetPool(
            assets_dir=assets_dir,
            assets_rel_prefix=assets_rel_prefix,
            max_image_side=max_image_side,
        )

    def build_frontmatter(
        self,
        source_path: Path,
        rel_src: str,
        body_text: str,
        stats: dict[str, Any],
        elapsed_seconds: float,
        governance_status: str = "ok",
        assets_rel_prefix: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """构建全格式 100% 对齐的标准 YAML Frontmatter 文档头元数据。"""
        sha = compute_file_sha256(source_path)
        fm: dict[str, Any] = {
            "doc_id": sha[:16],
            "file_name": source_path.name,
            "relative_source": rel_src,
            "doc_type": self.doc_type,
            "version_tag": extract_version_tag(source_path.name),
            "doc_date": extract_doc_date(source_path.name),
            "file_size_bytes": source_path.stat().st_size,
            "file_sha256": sha,
            "content_simhash": compute_text_simhash(body_text),
            "governance_status": governance_status,
            "parsed_at": datetime.now(TZ_SHANGHAI).isoformat(timespec="seconds"),
            "parser_version": self.parser_name,
        }
        if assets_rel_prefix:
            fm["assets_dir"] = assets_rel_prefix
        if extra:
            fm.update(extra)
        fm["stats"] = stats
        fm["parse_elapsed_seconds"] = round(elapsed_seconds, 3)
        return fm

    @staticmethod
    def format_frontmatter(frontmatter: dict[str, Any]) -> str:
        """将 Frontmatter 字典渲染为标准 YAML 头部区块。"""
        yaml_str = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False, width=120).strip()
        return f"---\n{yaml_str}\n---"

    @staticmethod
    def format_anchor(kind: str, payload: dict[str, Any]) -> str:
        """渲染规范 HTML 注释定位锚点，例如 `<!-- rag:block {...} -->`。"""
        return f"<!-- rag:{kind} {json.dumps(payload, ensure_ascii=False)} -->"

    def write_markdown_and_content_list(
        self,
        out_md_path: Path,
        output_root: Path,
        frontmatter: dict[str, Any],
        body_text: str,
        pages: list[ParsedPage],
    ) -> str:
        """原子落盘同构 Markdown，自动回填每块 `md_source_map` 精确行号并双轨落盘 `content_list.json`。"""
        fm_block = self.format_frontmatter(frontmatter)
        full_md = f"{fm_block}\n\n{body_text.strip()}\n"
        md_lines = full_md.splitlines()

        search_cursor = 0
        content_items: list[dict[str, Any]] = []
        for pg in pages:
            for blk in pg.blocks:
                if not blk.md_source_map:
                    probe = blk.block_id
                    found_start = -1
                    for idx in range(search_cursor, len(md_lines)):
                        if probe in md_lines[idx]:
                            found_start = idx
                            break
                    if found_start == -1:
                        first_line = next((ln.strip() for ln in blk.markdown.splitlines() if ln.strip()), "")[:40]
                        if first_line:
                            for idx in range(search_cursor, len(md_lines)):
                                if first_line in md_lines[idx]:
                                    found_start = idx
                                    break
                    if found_start != -1:
                        span_lines = max(len([ln for ln in blk.markdown.splitlines() if ln.strip()]), 1)
                        end_line = min(found_start + span_lines + 1, len(md_lines))
                        blk.md_source_map = [found_start + 1, end_line]
                        search_cursor = found_start + 1
                if not blk.pdf_source_map and any(v != 0 for v in blk.bbox):
                    blk.pdf_source_map = [
                        {"page_idx": max(blk.page_num - 1, 0), "bbox": [round(float(v), 1) for v in blk.bbox]}
                    ]
                content_items.append(blk.to_content_list_item())

        with atomic_output_path(out_md_path) as tmp_md:
            tmp_md.write_text(full_md, encoding="utf-8")

        content_list_path = out_md_path.with_name(f"{out_md_path.stem}.content_list.json")
        cl_payload = {
            "doc_id": frontmatter.get("doc_id", ""),
            "file_name": frontmatter.get("file_name", ""),
            "doc_type": frontmatter.get("doc_type", self.doc_type),
            "parser_version": frontmatter.get("parser_version", self.parser_name),
            "total_blocks": len(content_items),
            "blocks": content_items,
        }
        with atomic_output_path(content_list_path) as tmp_cl:
            tmp_cl.write_text(json.dumps(cl_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        return str(content_list_path.relative_to(output_root))

    @abstractmethod
    def parse(
        self,
        file_path: Path,
        raw_root: Path,
        output_root: Path,
        **kwargs: Any,
    ) -> ParsedDocumentResult:
        """解析单个异构文档并双轨落盘为同构 Markdown 与 `content_list.json` 资产。"""


__all__ = ["BaseDocumentParser", "TZ_SHANGHAI"]
