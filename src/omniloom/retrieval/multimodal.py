"""OmniLoom 视觉原生多模态检索与主动视觉感知引擎（`omniloom.retrieval.multimodal`）。

生产级集成视觉原生多模态 RAG 全部核心组件，严格复用 `OmniModelClient` 统一高可用多模态接口
（内置 `image_tokens > 0` 静默吞图熔断、指数退避重试、熔断器与成本账本）与 `omniloom.retrieval.schema`
冻结数据契约，实现零硬编码、零私有路径依赖与可选依赖延迟加载：

1. 基础设施与治理闭环工具：
   - `calc_qwen_vl_patch_tokens`：28×28 动态分辨率视觉 Token 估算；
   - `compute_file_md5`：流式 MD5 内容寻址去重指纹；
   - `render_pdf_pages`：PyMuPDF 按页光栅化渲染并同步落盘标准 `vision_index.json`；
   - `load_vision_index`：无缝承接 `omniloom.governance` 产出的 `vision_index.json` 与 `content_list.json`；
   - `reciprocal_rank_fusion_ids`：无量纲多路加权倒数排名融合（RRF）。
2. 多向量视觉与压缩加速引擎：
   - `TokenPatchPooler`：页图重叠网格切块、空白方差剪枝、空间 2×2 / 步长池化、无引导盲剪枝基线与
     Light-ColPali 语义聚类 Token Merging（4× 压缩保真）；
   - `colpali_maxsim_score`：float64 安全延迟交互 MaxSim 算子；
   - `MuveraFDEEncoder`：严格实现 Google Research MUVERA（arXiv:2405.19504）SimHash 分区非对称 FDE +
     空桶汉明最近邻回填（Fill-Empty-Partitions）；
   - `QdrantMultiVectorStore`：基于 `qdrant-client` 单集合共存 `muvera_fde`（DOT 单向量粗排）与
     `colpali_patches`（原生 `MAX_SIM` 多向量 + 可选 1-bit BQ + `hnsw m=0` 二阶段精排）；
   - `render_visual_grounding_heatmap`：Visual Grounding 半透明热力图 + 红色证据框渲染器。
3. 动态选页与主动视觉感知工具箱：
   - `GMMDynamicTopKSelector`：严格实现 ViDoRAG（arXiv:2502.18017）双分量 1D EM-GMM 自适应动态 Top-K，
     带最小方差下界 $\\sigma_{\\min}^2$ 防坍塌与最小簇分离度守卫；
   - `VisualPerceptionToolkit`：Thinking-with-Images（Thyme / DeepEyes）轻量纯 PIL+NumPy 视觉工具箱
     （两阶段投影方差自动测角纠偏 + 浅灰水印漂白与伽马拉伸去噪 + 防底行截断归一化局部裁剪）。
4. 高层视觉原生检索与主动问答门面：
   - `VisualNativeRetriever(BaseRetriever)`：支持磁盘/内存向量缓存、离线可注入回调、视觉原生检索、
     视觉原图精排、ViDoRAG GMM 动态截断、文本+视觉双轨混合 RRF，并直接实现 `BaseRetriever` 协议接入
     `HybridRetrievalOrchestrator`；
   - `AgenticVisualQA`：支持单页/跨页 M3DocRAG 多图联合推理（`answer_pages`）、VRAG-RL 两轮
     Coarse-to-Fine 主动定位裁剪特写（`answer_with_crop_zoom`）与 Thinking-with-Images 视觉工具箱闭环
     （`answer_with_visual_tools`）。
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import io
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.errors import InvalidRequestError, OptionalDependencyError
from omniloom.models.siliconflow import (
    DEFAULT_VL_EMBEDDING_MODEL,
    DEFAULT_VL_RERANKER_MODEL,
)
from omniloom.retrieval.schema import (
    BaseRetriever,
    GMMSelectionResult,
    RetrievalDocument,
    RetrievalHit,
    VisualAnswerResult,
    VisualPageAsset,
    VisualSearchHit,
)

# Qwen3-VL 非对称“以文搜图”官方检索指令前缀
DEFAULT_VL_QUERY_INSTRUCTION = (
    "Retrieve document page images that contain the exact answer, chart, table, formula, or diagram for the user query."
)

# 合法 Thinking-with-Images 视觉工具动作白名单
_ALLOWED_VISUAL_TOOLS: frozenset[str] = frozenset({"deskew", "enhance_contrast", "crop_zoom"})

# 判定 omniloom.governance 结构化块属于视觉块的类型集合
_VISUAL_BLOCK_TYPES: frozenset[str] = frozenset({"chart", "image", "table", "vector_figure", "formula", "figure"})


# ==============================================================================
# 0. 可选依赖延迟导入与基础数值辅助函数
# ==============================================================================


def _import_pil(feature: str = "多模态图像处理") -> tuple[Any, Any, Any, Any]:
    """延迟导入 Pillow 核心子模块；缺失时抛出 `OptionalDependencyError(omniloom[gov])`。"""
    try:
        image_mod = importlib.import_module("PIL.Image")
        draw_mod = importlib.import_module("PIL.ImageDraw")
        enhance_mod = importlib.import_module("PIL.ImageEnhance")
        filter_mod = importlib.import_module("PIL.ImageFilter")
        return image_mod, draw_mod, enhance_mod, filter_mod
    except ImportError as exc:
        raise OptionalDependencyError("pillow", "gov", feature=feature) from exc


def _import_pymupdf(feature: str = "PDF 视觉页渲染") -> Any:
    """延迟导入 PyMuPDF（优先 `pymupdf`，兼容 `fitz`）；缺失时抛出 `OptionalDependencyError(omniloom[gov])`。"""
    try:
        return importlib.import_module("pymupdf")
    except ImportError:
        try:
            return importlib.import_module("fitz")
        except ImportError as exc:
            raise OptionalDependencyError("pymupdf", "gov", feature=feature) from exc


def _import_qdrant(feature: str = "Qdrant 原生多向量存储") -> tuple[Any, Any]:
    """延迟导入 `qdrant_client` 与 `models`；缺失时抛出 `OptionalDependencyError(omniloom[qdrant])`。"""
    try:
        qdrant_mod = importlib.import_module("qdrant_client")
        models_mod = importlib.import_module("qdrant_client.models")
        return qdrant_mod.QdrantClient, models_mod
    except ImportError as exc:
        raise OptionalDependencyError("qdrant-client", "qdrant", feature=feature) from exc


def _l2_normalize_2d(mat: np.ndarray) -> np.ndarray:
    """在 float64 精度下按行安全 L2 单位归一化并统一为二维矩阵 `(N, D)`，避免零向量除零与浮点告警。"""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.size == 0:
        if arr.ndim == 2:
            return arr.copy()
        return np.zeros((0, 0), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe_norms


def _ensure_pil_rgb(image_input: Any, *, feature: str = "多模态图像处理") -> Any:
    """将本地图像路径、原始字节流或内存 PIL Image 安全转换为独立的 RGB `PIL.Image.Image` 对象。"""
    pil_image, _, _, _ = _import_pil(feature=feature)
    if isinstance(image_input, (str, Path)):
        img_path = Path(image_input)
        if not img_path.is_file():
            raise FileNotFoundError(f"目标图像文件不存在：{img_path}")
        with pil_image.open(img_path) as raw:
            return raw.convert("RGB")
    if isinstance(image_input, (bytes, bytearray)):
        with pil_image.open(io.BytesIO(bytes(image_input))) as raw:
            return raw.convert("RGB")
    if hasattr(image_input, "convert") and hasattr(image_input, "size"):
        return image_input.convert("RGB")
    raise InvalidRequestError(f"不支持的图像输入类型：{type(image_input).__name__}")


def _pil_to_png_bytes(image: Any) -> bytes:
    """将内存中的 `PIL.Image.Image` 无损编码为 PNG 字节流，避免不必要的临时磁盘 IO。"""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _atomic_write_text(path: Path, text: str) -> None:
    """原子落盘 UTF-8 文本文件（临时文件 + `os.replace`），防止中断写入产生损坏 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """原子落盘二进制文件（临时文件 + `os.replace`），保护图像与缓存文件完整性。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    """检测目标可调用对象是否接受指定关键字参数（或 `**kwargs`），兼容不同客户端与单测桩。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


# ==============================================================================
# 1. 基础设施与治理闭环工具函数
# ==============================================================================


def calc_qwen_vl_patch_tokens(width_px: int, height_px: int, patch_stride: int = 28) -> int:
    """按 Qwen-VL 动态分辨率 28×28 步长（14×14 ViT Patch 经 2×2 Merger）计算理论视觉 Token 数。"""
    if patch_stride <= 0:
        raise ValueError(f"patch_stride 必须大于 0，当前值：{patch_stride}")
    if width_px <= 0 or height_px <= 0:
        return 0
    return math.ceil(int(width_px) / patch_stride) * math.ceil(int(height_px) / patch_stride)


def compute_file_md5(path: Path | str) -> str:
    """流式计算本地文件 32 位小写 MD5 内容寻址指纹（适配大尺寸高清页图，低内存占用）。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"计算 MD5 失败，目标文件不存在：{file_path}")
    hasher = hashlib.md5()
    with file_path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def render_pdf_pages(
    pdf_path: Path | str,
    out_dir: Path | str,
    *,
    dpi: int = 150,
    doc_id: str | None = None,
    pages: Sequence[int] | None = None,
) -> list[VisualPageAsset]:
    """使用 PyMuPDF 按指定 DPI 光栅化 PDF 页面，并同步写出标准 `vision_index.json` 清单。

    Args:
        pdf_path: 源 PDF 文件路径。
        out_dir: 页图与 `vision_index.json` 输出目录。
        dpi: 光栅化分辨率（建议粗看 72、常规检索 120~150、精裁 250）。
        doc_id: 逻辑文档主键（默认取源 PDF 文件名去后缀）。
        pages: 可选 1-based 目标页码序列；为 `None` 时渲染全部页面。

    Returns:
        按渲染顺序排列的 `list[VisualPageAsset]`。
    """
    if dpi <= 0:
        raise ValueError(f"dpi 必须大于 0，当前值：{dpi}")
    src_pdf = Path(pdf_path)
    if not src_pdf.is_file():
        raise FileNotFoundError(f"待渲染 PDF 文件不存在：{src_pdf}")

    pymupdf = _import_pymupdf(feature="PDF 视觉页渲染")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    eff_doc_id = (doc_id or src_pdf.stem).strip() or src_pdf.stem
    manifest_path = target_dir / "vision_index.json"

    assets: list[VisualPageAsset] = []
    manifest_pages: list[dict[str, Any]] = []

    doc = pymupdf.open(str(src_pdf))
    try:
        total_pages = len(doc)
        if pages is None:
            selected_nums = list(range(1, total_pages + 1))
        else:
            seen_pg: set[int] = set()
            selected_nums = []
            for raw_pg in pages:
                pg = int(raw_pg)
                if 1 <= pg <= total_pages and pg not in seen_pg:
                    seen_pg.add(pg)
                    selected_nums.append(pg)

        for pg in selected_nums:
            page = doc[pg - 1]
            pix = page.get_pixmap(dpi=dpi)
            png_name = f"page_{pg:03d}.png"
            png_path = target_dir / png_name
            _atomic_write_bytes(png_path, pix.tobytes("png"))

            resolved_png = png_path.resolve()
            width_px = int(pix.width)
            height_px = int(pix.height)
            asset_md5 = compute_file_md5(resolved_png)
            patch_tokens = calc_qwen_vl_patch_tokens(width_px, height_px)
            page_id = f"{eff_doc_id}_p{pg:02d}"

            assets.append(
                VisualPageAsset(
                    page_id=page_id,
                    doc_id=eff_doc_id,
                    page_num=pg,
                    image_path=str(resolved_png),
                    width=width_px,
                    height=height_px,
                    dpi=int(dpi),
                    asset_md5=asset_md5,
                    patch_tokens_28x28=patch_tokens,
                    visual_block_count=0,
                    governed_text="",
                    route_tier="vision_native",
                    metadata={
                        "source_file": src_pdf.name,
                        "origin": "render_pdf_pages",
                        "vision_index_path": str(manifest_path.resolve()),
                    },
                )
            )
            manifest_pages.append(
                {
                    "page_num": pg,
                    "page_id": page_id,
                    "image_rel_path": png_name,
                    "image_abs_path": str(resolved_png),
                    "width_px": width_px,
                    "height_px": height_px,
                    "asset_md5": asset_md5,
                    "patch_tokens_28x28": patch_tokens,
                }
            )
    finally:
        doc.close()

    manifest = {
        "doc_id": eff_doc_id,
        "source_file": src_pdf.name,
        "dpi": int(dpi),
        "total_pages": total_pages,
        "exported_pages": len(manifest_pages),
        "pages": manifest_pages,
    }
    _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return assets


def _resolve_vision_page_image(index_path: Path, page_info: dict[str, Any]) -> Path | None:
    """稳健还原 `vision_index.json` 中的页图路径（同时兼容 `omniloom.governance` 三级目录与同目录清单）。"""
    # 1. 优先检查显式绝对路径字段
    for abs_key in ("image_abs_path", "image_path"):
        raw_abs = page_info.get(abs_key)
        if raw_abs:
            candidate = Path(str(raw_abs))
            if candidate.is_file():
                return candidate.resolve()

    # 2. 按相对路径顺序探测同目录、上级、上两级（omniloom.governance 导出结构：output_root/vision_index/<stem>/vision_index.json）
    raw_rel = str(page_info.get("image_rel_path") or "").strip()
    if raw_rel:
        rel_path = Path(raw_rel)
        if rel_path.is_absolute() and rel_path.is_file():
            return rel_path.resolve()
        search_roots = [
            index_path.parent,
            index_path.parent.parent,
            index_path.parent.parent.parent,
        ]
        for root in search_roots:
            candidate = root / rel_path
            if candidate.is_file():
                return candidate.resolve()
        # 兜底：若清单与 PNG 被整包拷贝到新目录，尝试直接按文件名匹配同级目录
        same_dir_candidate = index_path.parent / rel_path.name
        if same_dir_candidate.is_file():
            return same_dir_candidate.resolve()
    return None


def load_vision_index(
    vision_index_json: Path | str,
    *,
    selected_pages: Sequence[int] | None = None,
    content_list_json: Path | str | None = None,
    doc_id: str | None = None,
) -> list[VisualPageAsset]:
    """加载标准 `vision_index.json` 清单，无缝承接 `omniloom.governance` 与 `render_pdf_pages` 产物。

    若同时提供伴生 `content_list.json`（治理结构化块 IR），自动按页聚合视觉块数量与治理文本，
    并依据页级视觉密度自动计算 `route_tier`（`vision_native` vs `text_first`）。
    """
    index_path = Path(vision_index_json)
    if not index_path.is_file():
        raise FileNotFoundError(f"未找到视觉索引清单文件：{index_path}")

    v_data = json.loads(index_path.read_text(encoding="utf-8"))
    source_file = str(v_data.get("source_file", "")).strip()
    inferred_doc_id = (
        doc_id
        or str(v_data.get("doc_id") or "").strip()
        or (Path(source_file).stem if source_file else "")
        or index_path.parent.name
    )
    default_dpi = int(v_data.get("dpi") or 150)

    raw_pages = v_data.get("pages") or []
    page_map: dict[int, dict[str, Any]] = {}
    ordered_page_nums: list[int] = []
    for item in raw_pages:
        if not isinstance(item, dict) or "page_num" not in item:
            continue
        pg = int(item["page_num"])
        if pg not in page_map:
            ordered_page_nums.append(pg)
        page_map[pg] = item

    # 可选加载伴生治理 content_list.json，用于页级视觉密度分析与文本通道对照
    blocks_by_page: dict[int, list[dict[str, Any]]] = {}
    has_content_list = False
    if content_list_json is not None:
        cl_path = Path(content_list_json)
        if cl_path.is_file():
            has_content_list = True
            cl_data = json.loads(cl_path.read_text(encoding="utf-8"))
            raw_blocks = cl_data.get("blocks", []) if isinstance(cl_data, dict) else (cl_data if isinstance(cl_data, list) else [])
            for blk in raw_blocks:
                if not isinstance(blk, dict):
                    continue
                pg = int(blk.get("page_num") or 1)
                blocks_by_page.setdefault(pg, []).append(blk)

    target_nums = (
        [int(pg) for pg in selected_pages]
        if selected_pages is not None
        else ordered_page_nums
    )

    assets: list[VisualPageAsset] = []
    seen_nums: set[int] = set()
    for pg in target_nums:
        if pg in seen_nums or pg not in page_map:
            continue
        seen_nums.add(pg)
        p_info = page_map[pg]
        abs_img = _resolve_vision_page_image(index_path, p_info)
        if abs_img is None:
            continue

        w_px = int(p_info.get("width_px") or p_info.get("width") or 0)
        h_px = int(p_info.get("height_px") or p_info.get("height") or 0)
        if (w_px <= 0 or h_px <= 0):
            try:
                pil_image, _, _, _ = _import_pil(feature="探测页图尺寸")
                with pil_image.open(abs_img) as im:
                    w_px, h_px = im.size
            except OptionalDependencyError:
                pass

        patch_tokens = int(p_info.get("patch_tokens_28x28") or calc_qwen_vl_patch_tokens(w_px, h_px))
        asset_md5 = str(p_info.get("asset_md5") or compute_file_md5(abs_img))
        page_id = str(p_info.get("page_id") or f"{inferred_doc_id}_p{pg:02d}")
        page_dpi = int(p_info.get("dpi") or default_dpi)

        if has_content_list:
            p_blocks = blocks_by_page.get(pg, [])
            visual_blk_cnt = sum(
                1 for b in p_blocks if str(b.get("type", "")).lower() in _VISUAL_BLOCK_TYPES
            )
            governed_text = "\n".join(
                str(b.get("text") or "").strip() for b in p_blocks if str(b.get("text") or "").strip()
            )
            route_tier = "vision_native" if (visual_blk_cnt >= 1 or len(governed_text) < 120) else "text_first"
        else:
            visual_blk_cnt = int(p_info.get("visual_block_count") or 0)
            governed_text = str(p_info.get("governed_text") or "")
            route_tier = str(p_info.get("route_tier") or "vision_native")

        assets.append(
            VisualPageAsset(
                page_id=page_id,
                doc_id=inferred_doc_id,
                page_num=pg,
                image_path=str(abs_img),
                width=w_px,
                height=h_px,
                dpi=page_dpi,
                asset_md5=asset_md5,
                patch_tokens_28x28=patch_tokens,
                visual_block_count=visual_blk_cnt,
                governed_text=governed_text,
                route_tier=route_tier,
                metadata={
                    "source_file": source_file,
                    "origin": "vision_index",
                    "vision_index_path": str(index_path.resolve()),
                    "governed_text_chars": len(governed_text),
                },
            )
        )
    return assets


def reciprocal_rank_fusion_ids(
    ranked_lists: Sequence[tuple[Sequence[str], float]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """无量纲加权倒数排名融合（RRF）：融合多通道有序 ID 列表（通道内自动按最佳名次去重防刷分）。"""
    if k < 0:
        raise ValueError(f"RRF 平滑常数 k 必须大于等于 0，当前值：{k}")
    scores: dict[str, float] = {}
    for id_list, weight in ranked_lists:
        seen_in_channel: set[str] = set()
        rank = 0
        w = float(weight)
        for raw_id in id_list:
            item_id = str(raw_id)
            if item_id in seen_in_channel:
                continue
            seen_in_channel.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + w / float(k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# ==============================================================================
# 2. 多向量视觉与压缩加速引擎（ColPali MaxSim / Token Merging / MUVERA / Qdrant / Grounding）
# ==============================================================================


class TokenPatchPooler:
    """视觉页面多向量 Patch 切分与压缩引擎。

    提供生产对比与落地的完整算子集合：
    - `slice_page_into_tiles`：带防截断重叠边缘的网格切块与纯白低熵空白块方差剪枝；
    - `pool_multivectors`：免训练空间 2×2（或步长 factor）Token Pooling 压缩；
    - `prune_low_salience_tokens`：索引期无查询引导均匀步长剪枝基线；
    - `semantic_token_merge`：借鉴 Light-ColPali 的贪心凝聚语义聚类 Token Merging（4× 压缩并完整保护局部独特证据）。
    """

    @staticmethod
    def slice_page_into_tiles(
        image_path: Path | str | Any,
        rows: int = 3,
        cols: int = 4,
        overlap_ratio: float = 0.08,
        prune_blank_std: float = 0.0,
    ) -> list[dict[str, Any]]:
        """将文档页图切分为带重叠边距的 `rows × cols` 局部视觉 Tile，可选按灰度标准差剪枝空白区。"""
        if rows < 1 or cols < 1:
            raise ValueError(f"rows 与 cols 必须均 >= 1，当前值：rows={rows}, cols={cols}")
        if overlap_ratio < 0.0:
            raise ValueError(f"overlap_ratio 不能为负数，当前值：{overlap_ratio}")

        img = _ensure_pil_rgb(image_path, feature="视觉页网格切块")
        w, h = img.size
        tile_w = w / float(cols)
        tile_h = h / float(rows)
        pad_x = tile_w * overlap_ratio
        pad_y = tile_h * overlap_ratio

        tiles: list[dict[str, Any]] = []
        for r in range(rows):
            for c in range(cols):
                x0 = max(0, int(round(c * tile_w - pad_x)))
                y0 = max(0, int(round(r * tile_h - pad_y)))
                x1 = min(w, int(round((c + 1) * tile_w + pad_x)))
                y1 = min(h, int(round((r + 1) * tile_h + pad_y)))
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = img.crop((x0, y0, x1, y1))
                gray_std = float(np.std(np.asarray(crop.convert("L"), dtype=np.float32)))
                if prune_blank_std > 0.0 and gray_std < prune_blank_std:
                    continue
                tiles.append(
                    {
                        "tile_id": f"r{r}c{c}",
                        "row": r,
                        "col": c,
                        "bbox_px": [x0, y0, x1, y1],
                        "bbox_norm": [
                            round(x0 / float(w), 4),
                            round(y0 / float(h), 4),
                            round(x1 / float(w), 4),
                            round(y1 / float(h), 4),
                        ],
                        "gray_std": round(gray_std, 2),
                        "image": crop,
                    }
                )
        return tiles

    @staticmethod
    def pool_multivectors(
        vectors: np.ndarray,
        factor: int = 4,
        *,
        grid_shape: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """免训练空间 Token Pooling：支持二维 2×2 空间块池化（传入 `grid_shape`）或一维相邻 `factor` 均值池化。"""
        mat = _l2_normalize_2d(vectors)
        n = mat.shape[0]
        if n <= 1 or factor <= 1:
            return mat

        # 若显式给出规则二维网格形状且 factor 为完全平方数（典型 2×2 -> factor=4），执行真实 2D 空间块池化
        if grid_shape is not None:
            g_rows, g_cols = int(grid_shape[0]), int(grid_shape[1])
            side = int(round(math.sqrt(factor)))
            if g_rows * g_cols == n and side * side == factor and side >= 2:
                grid = mat.reshape(g_rows, g_cols, mat.shape[1])
                pooled_2d: list[np.ndarray] = []
                for r0 in range(0, g_rows, side):
                    for c0 in range(0, g_cols, side):
                        block = grid[r0 : min(r0 + side, g_rows), c0 : min(c0 + side, g_cols), :]
                        pooled_2d.append(np.mean(block.reshape(-1, mat.shape[1]), axis=0))
                return _l2_normalize_2d(np.vstack(pooled_2d))

        pooled: list[np.ndarray] = []
        for start in range(0, n, factor):
            group = mat[start : start + factor]
            pooled.append(np.mean(group, axis=0))
        return _l2_normalize_2d(np.vstack(pooled))

    @staticmethod
    def prune_low_salience_tokens(vectors: np.ndarray, target_count: int = 16) -> np.ndarray:
        """索引期无查询引导均匀步长剪枝基线：等距硬保留 `target_count` 条 Patch 向量。"""
        mat = _l2_normalize_2d(vectors)
        n = mat.shape[0]
        if n == 0 or target_count >= n or target_count <= 0:
            return mat
        keep_idx = np.linspace(0, n - 1, num=target_count, dtype=np.int64)
        return mat[keep_idx]

    @staticmethod
    def semantic_token_merge(vectors: np.ndarray, target_count: int = 16) -> np.ndarray:
        """Light-ColPali 语义聚类 Token Merging：贪心迭代合并最相似冗余视觉块，4× 压缩并保留独特局部证据。"""
        mat = _l2_normalize_2d(vectors)
        n = mat.shape[0]
        if n == 0 or target_count >= n or target_count <= 0:
            return mat

        cluster_sums = mat.copy()
        cluster_sizes = np.ones(n, dtype=np.float64)
        cluster_units = mat.copy()
        alive = np.ones(n, dtype=bool)

        # 全对余弦相似度矩阵 (N, N)，对角线置 -2.0 屏蔽自合并
        sim_mat = np.einsum("id,jd->ij", cluster_units, cluster_units)
        np.fill_diagonal(sim_mat, -2.0)

        alive_count = n
        while alive_count > target_count:
            flat_best = int(np.argmax(sim_mat))
            i, j = divmod(flat_best, n)
            if sim_mat[i, j] <= -1.5:
                break

            # 按簇原始向量和加权合并，防止低频高价值关键信号被大面积背景块稀释
            cluster_sums[i] = cluster_sums[i] + cluster_sums[j]
            cluster_sizes[i] = cluster_sizes[i] + cluster_sizes[j]
            new_unit = cluster_sums[i] / max(float(np.linalg.norm(cluster_sums[i])), 1e-12)
            cluster_units[i] = new_unit

            alive[j] = False
            sim_mat[j, :] = -2.0
            sim_mat[:, j] = -2.0

            # O(N·D) 增量刷新簇 i 与所有仍活跃簇的相似度
            alive_idx = np.where(alive)[0]
            updated_sims = np.einsum("d,kd->k", new_unit, cluster_units[alive_idx])
            sim_mat[i, alive_idx] = updated_sims
            sim_mat[alive_idx, i] = updated_sims
            sim_mat[i, i] = -2.0
            alive_count -= 1

        return _l2_normalize_2d(cluster_units[alive])


def colpali_maxsim_score(
    query_vecs: np.ndarray,
    doc_vecs: np.ndarray,
    *,
    normalize_by_q: bool = True,
) -> float:
    """计算标准 Late Interaction MaxSim 得分：$\\sum_i \\max_j (q_i \\cdot d_j)$，可选按查询词数平均。"""
    q = _l2_normalize_2d(query_vecs)
    d = _l2_normalize_2d(doc_vecs)
    if q.shape[0] == 0 or d.shape[0] == 0:
        return 0.0
    if q.shape[1] != d.shape[1]:
        raise ValueError(f"MaxSim 维度不匹配：query dim={q.shape[1]} vs doc dim={d.shape[1]}")
    sim_mat = np.einsum("id,jd->ij", q, d)
    max_per_q = np.max(sim_mat, axis=1)
    total = float(np.sum(max_per_q))
    return total / float(q.shape[0]) if normalize_by_q else total


class MuveraFDEEncoder:
    """Google Research MUVERA（arXiv:2405.19504）SimHash 分区非对称定长编码器（Fixed Dimensional Encoding）。

    算法特性：
    - 独立生成 $R$ 组 $k$-bit 随机高斯超平面，将单位球面划分为 $B = 2^k$ 个分区桶；
    - 每组重复独立配备 Rademacher $\\{\\pm 1\\}/\\sqrt{d_{\\text{sub}}}$ 分区子投影矩阵，杜绝跨桶串扰；
    - 文档侧按桶求质心均值并执行 `Fill-Empty-Partitions`（用汉明距离最近的非空桶回填所有空桶）；
    - 查询侧按桶直接求和，双侧各除 $\\sqrt{R}$ 使内积 $\\langle \\text{FDE}_q, \\text{FDE}_d \\rangle$ 无偏逼近 MaxSim。
    """

    def __init__(
        self,
        input_dim: int,
        num_repetitions: int = 4,
        num_simhash_bits: int = 4,
        proj_dim: int = 512,
        seed: int = 42,
    ) -> None:
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须大于 0，当前值：{input_dim}")
        if num_repetitions < 1 or num_simhash_bits < 1 or proj_dim < 1:
            raise ValueError(
                f"num_repetitions({num_repetitions})、num_simhash_bits({num_simhash_bits}) 与 proj_dim({proj_dim}) 均必须 >= 1"
            )
        self.input_dim = int(input_dim)
        self.num_repetitions = int(num_repetitions)
        self.num_simhash_bits = int(num_simhash_bits)
        self.num_buckets = 1 << self.num_simhash_bits
        self.sub_dim = max(1, int(proj_dim) // (self.num_repetitions * self.num_buckets))
        self.proj_dim = self.num_repetitions * self.num_buckets * self.sub_dim
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        # 1. R 组各向同性高斯超平面 (R, k_sim, input_dim)
        self.hyperplanes = rng.standard_normal(
            (self.num_repetitions, self.num_simhash_bits, self.input_dim)
        ).astype(np.float64)
        # 2. 每组重复独立的 Rademacher 随机子投影矩阵 (R, input_dim, sub_dim)
        self.sub_proj = (
            rng.choice([-1.0, 1.0], size=(self.num_repetitions, self.input_dim, self.sub_dim))
            / math.sqrt(float(self.sub_dim))
        ).astype(np.float64)
        self._bit_weights = 1 << np.arange(self.num_simhash_bits, dtype=np.int64)
        # 3. 预计算 (B, B) 桶间汉明距离矩阵，支持毫秒级 Fill-Empty-Partitions 回填
        b_idx = np.arange(self.num_buckets, dtype=np.int64)
        self._hamming = np.array(
            [[bin(int(a) ^ int(b)).count("1") for b in b_idx] for a in b_idx],
            dtype=np.int64,
        )

    def _simhash_bucket_ids(self, vecs: np.ndarray, rep_idx: int) -> np.ndarray:
        """通过 $\\operatorname{sign}(v \\cdot h_m)$ 计算各向量的 $k$-bit SimHash 分区桶 ID。"""
        dots = np.einsum("nd,kd->nk", vecs, self.hyperplanes[rep_idx])
        bits = (dots >= 0.0).astype(np.int64)
        return bits @ self._bit_weights

    def _encode_set(self, vecs: np.ndarray, *, is_document: bool) -> np.ndarray:
        """向量化执行 MUVERA 非对称 FDE 编码（文档侧：均值 + 空桶汉明最近邻回填；查询侧：按桶求和）。"""
        mat = _l2_normalize_2d(vecs)
        if mat.shape[0] == 0:
            return np.zeros((self.proj_dim,), dtype=np.float32)
        if mat.shape[1] != self.input_dim:
            raise ValueError(f"输入多向量维度 {mat.shape[1]} 与编码器 input_dim={self.input_dim} 不匹配。")

        out_blocks: list[np.ndarray] = []
        for r in range(self.num_repetitions):
            b_ids = self._simhash_bucket_ids(mat, r)
            # 线性投影满足分配律：先做 (N, sub_dim) 投影再按桶聚合，与先聚合后投影数学严格等价且提速 10×
            proj_vecs = np.einsum("nd,ds->ns", mat, self.sub_proj[r])
            bucket_mat = np.zeros((self.num_buckets, self.sub_dim), dtype=np.float64)
            np.add.at(bucket_mat, b_ids, proj_vecs)

            if is_document:
                counts = np.bincount(b_ids, minlength=self.num_buckets)
                non_empty = np.where(counts > 0)[0]
                bucket_mat[non_empty] /= counts[non_empty, None].astype(np.float64)
                # Fill-Empty-Partitions：按汉明距离表为所有空桶回填最近非空桶质心
                if 0 < len(non_empty) < self.num_buckets:
                    empty_ids = np.where(counts == 0)[0]
                    nearest_pos = np.argmin(self._hamming[np.ix_(empty_ids, non_empty)], axis=1)
                    bucket_mat[empty_ids] = bucket_mat[non_empty[nearest_pos]]

            out_blocks.append(bucket_mat.reshape(-1))

        fde = np.concatenate(out_blocks, axis=0) / math.sqrt(float(self.num_repetitions))
        return fde.astype(np.float32)

    def encode_document(self, doc_multivecs: np.ndarray) -> np.ndarray:
        """将文档页 `(Np, D)` 视觉多向量编码为单条定长 MUVERA 文档代理向量 `(proj_dim,)`。"""
        return self._encode_set(doc_multivecs, is_document=True)

    def encode_query(self, query_multivecs: np.ndarray) -> np.ndarray:
        """将查询 `(Nq, D)` 多向量编码为单条定长 MUVERA 查询代理向量 `(proj_dim,)`。"""
        return self._encode_set(query_multivecs, is_document=False)

    @staticmethod
    def score_fde(query_fde: np.ndarray, doc_fdes: np.ndarray) -> np.ndarray:
        """使用 float64 内积批量计算查询 FDE 与文档 FDE 矩阵的粗排近似 MaxSim 分数。"""
        q64 = np.asarray(query_fde, dtype=np.float64).reshape(-1)
        d64 = np.asarray(doc_fdes, dtype=np.float64)
        if d64.size == 0:
            return np.zeros((0,), dtype=np.float64)
        if d64.ndim == 1:
            d64 = d64.reshape(1, -1)
        return np.einsum("d,nd->n", q64, d64)


class QdrantMultiVectorStore:
    """基于 `qdrant-client` 的原生多向量视觉存储引擎（单集合共存 MUVERA 粗排 + ColPali MAX_SIM 精排）。

    架构要点：
    - `muvera_fde`：单向量内积空间（`Distance.DOT`），支撑第一阶段 HNSW 毫秒级粗召回；
    - `colpali_patches`：原生多向量空间（`MultiVectorComparator.MAX_SIM`），强制关闭自身 HNSW（`m=0`）
      并支持 1-bit BinaryQuantization，仅服务于第二阶段候选集精确 MaxSim 重排，大幅节省内存。
    """

    def __init__(
        self,
        collection_name: str,
        patch_dim: int,
        fde_dim: int,
        db_path: Path | str | None = None,
        enable_bq: bool = True,
        *,
        recreate: bool = True,
        client: Any | None = None,
    ) -> None:
        qdrant_cls, models_mod = _import_qdrant(feature="Qdrant 原生多向量检索")
        self._models = models_mod
        self.collection_name = collection_name
        self.patch_dim = int(patch_dim)
        self.fde_dim = int(fde_dim)
        self.enable_bq = bool(enable_bq)
        self._owns_client = client is None
        self.client = client if client is not None else (
            qdrant_cls(path=str(db_path)) if db_path is not None else qdrant_cls(":memory:")
        )
        if recreate or not self.client.collection_exists(self.collection_name):
            self._recreate_collection(
                patch_dim=self.patch_dim,
                fde_dim=self.fde_dim,
                enable_bq=self.enable_bq,
            )

    def _recreate_collection(self, patch_dim: int, fde_dim: int, enable_bq: bool) -> None:
        """创建或重建同时承载 `muvera_fde` 单向量与 `colpali_patches` 原生 `MAX_SIM` 多向量的集合。"""
        models = self._models
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        bq_cfg = (
            models.BinaryQuantization(binary=models.BinaryQuantizationConfig(always_ram=True))
            if enable_bq
            else None
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "muvera_fde": models.VectorParams(
                    size=fde_dim,
                    distance=models.Distance.DOT,
                ),
                "colpali_patches": models.VectorParams(
                    size=patch_dim,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM,
                    ),
                    quantization_config=bq_cfg,
                    hnsw_config=models.HnswConfigDiff(m=0),
                ),
            },
        )

    def upsert_pages(self, records: Sequence[dict[str, Any]]) -> int:
        """批量写入带 `muvera_fde` 单向量与 `colpali_patches` 多向量矩阵的页面点位。"""
        if not records:
            return 0
        models = self._models
        points = [
            models.PointStruct(
                id=rec["point_id"],
                vector={
                    "muvera_fde": np.asarray(rec["fde_vec"], dtype=np.float32).reshape(-1).tolist(),
                    "colpali_patches": np.asarray(rec["patch_vecs"], dtype=np.float32).tolist(),
                },
                payload=dict(rec.get("payload") or {}),
            )
            for rec in records
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search_fde_only(self, query_fde: np.ndarray, top_k: int = 20) -> list[tuple[str, float]]:
        """仅执行第一阶段 `muvera_fde` 单向量粗召回（便于审计 Stage-1 召回保真度）。"""
        if top_k <= 0:
            return []
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=np.asarray(query_fde, dtype=np.float32).reshape(-1).tolist(),
            using="muvera_fde",
            limit=int(top_k),
        )
        return [(str((p.payload or {}).get("page_id", p.id)), float(p.score)) for p in resp.points]

    def search_exact_multivector(self, query_multivecs: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """直接执行全库 Qdrant 原生 `colpali_patches` MultiVector `MAX_SIM` 精确搜索。"""
        if top_k <= 0:
            return []
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=np.asarray(query_multivecs, dtype=np.float32).tolist(),
            using="colpali_patches",
            limit=int(top_k),
        )
        return [(str((p.payload or {}).get("page_id", p.id)), float(p.score)) for p in resp.points]

    def search_muvera_two_stage(
        self,
        query_fde: np.ndarray,
        query_multivecs: np.ndarray,
        prefetch_limit: int = 20,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """执行 Qdrant 原生 `Prefetch(muvera_fde) -> Query(colpali_patches MAX_SIM)` 两阶段高速高精视觉检索。"""
        if top_k <= 0:
            return []
        models = self._models
        resp = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=models.Prefetch(
                query=np.asarray(query_fde, dtype=np.float32).reshape(-1).tolist(),
                using="muvera_fde",
                limit=max(int(prefetch_limit), int(top_k)),
            ),
            query=np.asarray(query_multivecs, dtype=np.float32).tolist(),
            using="colpali_patches",
            limit=int(top_k),
        )
        return [(str((p.payload or {}).get("page_id", p.id)), float(p.score)) for p in resp.points]

    def count(self) -> int:
        """返回当前多向量集合中的页面点位总数。"""
        res = self.client.count(collection_name=self.collection_name, exact=True)
        return int(res.count)

    def close(self) -> None:
        """安全释放本地 Qdrant 客户端句柄（不误关外部注入的共享客户端）。"""
        if self._owns_client and hasattr(self.client, "close"):
            self.client.close()

    def __enter__(self) -> QdrantMultiVectorStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def render_visual_grounding_heatmap(
    image_path: Path | str,
    tiles: Sequence[dict[str, Any]],
    tile_scores: np.ndarray | Sequence[float],
    out_path: Path | str,
    query_label: str = "",
    *,
    heat_threshold: float = 0.45,
) -> dict[str, Any]:
    """将局部视觉 Tile 相似度叠加为半透明琥珀-红色热力图，并绘制最高响应证据红框（Visual Grounding）。"""
    pil_image, pil_draw, _, _ = _import_pil(feature="Visual Grounding 热力图渲染")
    scores = np.asarray(tile_scores, dtype=np.float64).reshape(-1)
    if not tiles or len(tiles) != len(scores):
        raise ValueError(f"tiles 数量（{len(tiles)}）与 tile_scores 长度（{len(scores)}）必须非空且严格一致。")

    base_img = _ensure_pil_rgb(image_path, feature="Visual Grounding 热力图渲染").convert("RGBA")
    w, h = base_img.size

    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    denom = max(s_max - s_min, 1e-6)

    heat_grid = np.zeros((h, w), dtype=np.float64)
    weight_grid = np.zeros((h, w), dtype=np.float64)
    for tile, sc in zip(tiles, scores, strict=False):
        norm_s = (float(sc) - s_min) / denom
        x0, y0, x1, y1 = [int(v) for v in tile["bbox_px"]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        heat_grid[y0:y1, x0:x1] += norm_s
        weight_grid[y0:y1, x0:x1] += 1.0

    safe_weights = np.where(weight_grid > 0.0, weight_grid, 1.0)
    norm_heat = np.clip(heat_grid / safe_weights, 0.0, 1.0)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    active = norm_heat >= float(heat_threshold)
    rgba[active, 0] = 255
    rgba[active, 1] = np.clip((1.0 - norm_heat[active]) * 380.0, 0, 220).astype(np.uint8)
    rgba[active, 2] = 30
    rgba[active, 3] = np.clip((norm_heat[active] - max(0.0, float(heat_threshold) - 0.10)) * 185.0, 0, 130).astype(
        np.uint8
    )

    overlay = pil_image.fromarray(rgba, mode="RGBA")
    composed = pil_image.alpha_composite(base_img, overlay).convert("RGB")
    draw = pil_draw.Draw(composed)

    best_idx = int(np.argmax(scores))
    best_tile = tiles[best_idx]
    bx0, by0, bx1, by1 = [int(v) for v in best_tile["bbox_px"]]
    for offset in range(4):
        draw.rectangle(
            [max(0, bx0 - offset), max(0, by0 - offset), min(w - 1, bx1 + offset), min(h - 1, by1 + offset)],
            outline=(220, 38, 38),
        )
    badge_y0 = max(0, by0 - 24)
    draw.rectangle([bx0, badge_y0, min(w, bx0 + 260), badge_y0 + 22], fill=(220, 38, 38))
    draw.text(
        (bx0 + 6, badge_y0 + 4),
        f"Top Evidence {best_tile.get('tile_id', best_idx)} (sim={scores[best_idx]:.3f})",
        fill=(255, 255, 255),
    )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out_file, format="PNG")
    return {
        "query": query_label,
        "best_tile_id": str(best_tile.get("tile_id", best_idx)),
        "best_score": round(float(scores[best_idx]), 4),
        "best_bbox_px": list(best_tile["bbox_px"]),
        "best_bbox_norm": list(best_tile["bbox_norm"]),
        "heatmap_path": str(out_file.resolve()),
    }


# ==============================================================================
# 3. 动态选页（ViDoRAG GMM）与主动视觉感知工具箱（Thinking-with-Images）
# ==============================================================================


class GMMDynamicTopKSelector:
    """ViDoRAG（arXiv:2502.18017）双分量 1D EM-GMM 自适应动态 Top-K 选页器。

    拟合候选页得分的高/低相关性双峰混合分布：
    $$P(s) = w_F \\mathcal{N}(s \\mid \\mu_F, \\sigma_F^2) + w_T \\mathcal{N}(s \\mid \\mu_T, \\sigma_T^2)$$
    内置最小方差下界 $\\sigma_{\\min}^2$（防单点簇方差坍塌）与最小簇分离度守卫（防平缓分布噪声膨胀），
    将单页证据题自动收缩为 $K=1$、跨页多跳题自动展开为 $K \\ge 2$。
    """

    def __init__(
        self,
        posterior_threshold: float = 0.55,
        min_cluster_gap: float = 0.08,
        min_k: int = 1,
        max_k: int = 3,
        max_iter: int = 40,
        var_floor: float = 1e-4,
    ) -> None:
        if var_floor <= 0.0:
            raise ValueError(f"var_floor 必须大于 0，当前值：{var_floor}")
        self.posterior_threshold = float(posterior_threshold)
        self.min_cluster_gap = float(min_cluster_gap)
        self.min_k = max(1, int(min_k))
        self.max_k = max(self.min_k, int(max_k))
        self.max_iter = max(1, int(max_iter))
        self.var_floor = float(var_floor)

    @staticmethod
    def _gaussian_pdf(x: np.ndarray, mu: float, var: float) -> np.ndarray:
        """向量化计算一维正态分布概率密度 $\\mathcal{N}(x \\mid \\mu, \\sigma^2)$。"""
        return np.exp(-0.5 * ((x - mu) ** 2) / var) / math.sqrt(2.0 * math.pi * var)

    def select(self, ranked_items: Sequence[tuple[str, float]]) -> GMMSelectionResult:
        """对候选 `(id, score)` 列表拟合双分量 1D GMM，返回标准化 `GMMSelectionResult`。"""
        if not ranked_items:
            return GMMSelectionResult(
                selected_ids=[],
                dynamic_k=0,
                posteriors=[],
                scores=[],
                decision_mode="empty_candidates",
            )

        ordered = sorted(ranked_items, key=lambda kv: -float(kv[1]))
        ids = [str(k) for k, _ in ordered]
        scores = np.asarray([float(v) for _, v in ordered], dtype=np.float64)
        n = len(scores)

        if n <= self.min_k:
            picked = ids[: self.min_k]
            return GMMSelectionResult(
                selected_ids=picked,
                dynamic_k=len(picked),
                posteriors=[1.0] * n,
                scores=[round(float(s), 4) for s in scores],
                mu_high=round(float(scores[0]), 4),
                mu_low=round(float(scores[-1]), 4),
                std_high=0.0,
                std_low=0.0,
                separation=0.0,
                decision_mode="candidates_lte_min_k",
            )

        # 1. 确定性初始化两簇参数（锚定最高分与尾部中位数，消除随机初值抖动）
        mu_t = float(scores[0])
        mu_f = float(np.median(scores[1:])) if n >= 3 else float(scores[-1])
        base_var = max(float(np.var(scores)), self.var_floor)
        var_t = max(base_var * 0.25, self.var_floor)
        var_f = max(base_var * 0.50, self.var_floor)
        w_t = min(0.35, max(1.0 / float(n), 0.2))
        w_f = 1.0 - w_t

        # 2. 1D EM 迭代求解（带最小方差正则与标签可辨识性守卫 mu_t >= mu_f）
        gamma_t = np.zeros(n, dtype=np.float64)
        for _ in range(self.max_iter):
            p_t = w_t * self._gaussian_pdf(scores, mu_t, var_t)
            p_f = w_f * self._gaussian_pdf(scores, mu_f, var_f)
            denom = np.maximum(p_t + p_f, 1e-30)
            new_gamma_t = p_t / denom
            new_gamma_f = 1.0 - new_gamma_t

            nk_t = max(float(np.sum(new_gamma_t)), 1e-6)
            nk_f = max(float(np.sum(new_gamma_f)), 1e-6)
            new_w_t = float(np.clip(nk_t / float(n), 0.05, 0.95))
            new_w_f = 1.0 - new_w_t
            new_mu_t = float(np.sum(new_gamma_t * scores) / nk_t)
            new_mu_f = float(np.sum(new_gamma_f * scores) / nk_f)
            new_var_t = max(float(np.sum(new_gamma_t * ((scores - new_mu_t) ** 2)) / nk_t), self.var_floor)
            new_var_f = max(float(np.sum(new_gamma_f * ((scores - new_mu_f) ** 2)) / nk_f), self.var_floor)

            if new_mu_t < new_mu_f:
                new_mu_t, new_mu_f = new_mu_f, new_mu_t
                new_var_t, new_var_f = new_var_f, new_var_t
                new_w_t, new_w_f = new_w_f, new_w_t
                new_gamma_t = 1.0 - new_gamma_t

            delta = abs(new_mu_t - mu_t) + abs(new_mu_f - mu_f)
            w_t, w_f, mu_t, mu_f, var_t, var_f, gamma_t = (
                new_w_t,
                new_w_f,
                new_mu_t,
                new_mu_f,
                new_var_t,
                new_var_f,
                new_gamma_t,
            )
            if delta < 1e-6:
                break

        # 3. 按最小簇分离度守卫与连续前缀后验阈值截断动态 K
        separation = float(mu_t - mu_f)
        if separation < self.min_cluster_gap:
            dyn_k = self.min_k
            decision_mode = "flat_distribution_guard"
        else:
            dyn_k = 0
            for prob in gamma_t:
                if float(prob) >= self.posterior_threshold:
                    dyn_k += 1
                else:
                    break
            dyn_k = max(self.min_k, min(self.max_k, dyn_k))
            decision_mode = "gmm_bimodal_cutoff"

        return GMMSelectionResult(
            selected_ids=ids[:dyn_k],
            dynamic_k=int(dyn_k),
            posteriors=[round(float(p), 4) for p in gamma_t],
            scores=[round(float(s), 4) for s in scores],
            mu_high=round(mu_t, 4),
            mu_low=round(mu_f, 4),
            std_high=round(math.sqrt(var_t), 4),
            std_low=round(math.sqrt(var_f), 4),
            separation=round(separation, 4),
            decision_mode=decision_mode,
        )


class VisualPerceptionToolkit:
    """Thinking-with-Images（Thyme / DeepEyes）轻量确定性视觉预处理工具箱（纯 PIL + NumPy，零 OpenCV 依赖）。"""

    @staticmethod
    def estimate_skew_angle(
        image: Any,
        angle_range: float = 20.0,
        coarse_step: float = 1.0,
        fine_step: float = 0.25,
    ) -> float:
        """通过文本行水平投影方差最大化，在 `[-angle_range, +angle_range]` 内两阶段估算扫描件纠偏角度（度）。"""
        pil_image, _, _, _ = _import_pil(feature="扫描件倾角自动检测")
        rgb = _ensure_pil_rgb(image, feature="扫描件倾角自动检测")
        gray = rgb.convert("L")
        scale = min(1.0, 480.0 / float(max(gray.size)))
        small = gray.resize(
            (max(64, int(gray.width * scale)), max(64, int(gray.height * scale))),
            pil_image.Resampling.BILINEAR,
        )
        arr = np.asarray(small, dtype=np.float32)

        # 基于页面背景中位数下移 24 灰阶构建自适应墨迹二值掩膜，剥离发灰底纸与浅水印
        med_val = float(np.median(arr))
        p4 = float(np.percentile(arr, 4.0))
        ink_thresh = max(p4 + 2.0, med_val - 24.0) if (med_val - p4) < 24.0 else (med_val - 24.0)
        ink_mask = pil_image.fromarray(((arr < ink_thresh).astype(np.uint8) * 255), mode="L")

        def _proj_score(deg: float) -> float:
            rot = ink_mask.rotate(deg, resample=pil_image.Resampling.NEAREST, expand=False, fillcolor=0)
            row_sums = np.sum(np.asarray(rot, dtype=np.float32), axis=1)
            return float(np.var(row_sums))

        coarse_angles = np.arange(-angle_range, angle_range + 1e-6, coarse_step)
        best_coarse = float(max(coarse_angles, key=lambda a: _proj_score(float(a))))

        fine_angles = np.arange(best_coarse - 1.5, best_coarse + 1.5 + 1e-6, fine_step)
        best_fine = float(max(fine_angles, key=lambda a: _proj_score(float(a))))
        return round(best_fine, 2)

    @staticmethod
    def deskew_image(image: Any, angle_deg: float | None = None) -> tuple[Any, float]:
        """执行双三次插值白底无裁切纠偏旋转，返回 `(纠偏后 PIL Image, 实际旋转角度)`。"""
        pil_image, _, _, _ = _import_pil(feature="扫描件旋转纠偏")
        rgb = _ensure_pil_rgb(image, feature="扫描件旋转纠偏")
        eff_angle = VisualPerceptionToolkit.estimate_skew_angle(rgb) if angle_deg is None else float(angle_deg)
        corrected = rgb.rotate(
            eff_angle,
            resample=pil_image.Resampling.BICUBIC,
            expand=True,
            fillcolor=(255, 255, 255),
        )
        return corrected, round(eff_angle, 2)

    @staticmethod
    def enhance_contrast_and_denoise(
        image: Any,
        watermark_cutoff: int | None = None,
        contrast_factor: float = 1.6,
    ) -> Any:
        """抑制浅灰斜向水印、将 `[墨迹黑点, 水印白点]` 平滑伽马拉伸至 `[0, 255]` 并自动裁除多余旋转白边。"""
        pil_image, _, pil_enhance, pil_filter = _import_pil(feature="水印抑制与对比度增强")
        rgb = _ensure_pil_rgb(image, feature="水印抑制与对比度增强")
        arr = np.asarray(rgb, dtype=np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        sat = np.max(arr, axis=2) - np.min(arr, axis=2)

        # 仅统计真实纸面区域（剔除 deskew 产生的纯白补边）
        paper_pixels = lum[lum < 250.0]
        paper_med = float(np.median(paper_pixels)) if paper_pixels.size > 100 else float(np.median(lum))

        # 灰度扫描件统一回 Rec.601 亮度，消除三通道颗粒噪点引发的假彩边
        if float(np.mean(sat)) < 12.0:
            arr = np.repeat(lum[:, :, None], 3, axis=2)
            sat = np.zeros_like(sat)

        eff_cutoff = float(watermark_cutoff) if watermark_cutoff is not None else max(160.0, min(210.0, paper_med - 24.0))

        # 基于核心墨迹像素稳健估算黑点，保护细小数字与淡墨笔画
        ink_mask = lum < (eff_cutoff - 10.0)
        ink_vals = lum[ink_mask]
        dark_p = float(np.percentile(ink_vals, 10.0)) if ink_vals.size > 50 else max(0.0, eff_cutoff - 42.0)
        dark_p = min(dark_p, eff_cutoff - 16.0)

        norm_val = np.clip((arr - dark_p) / max(eff_cutoff - dark_p, 16.0), 0.0, 1.0)
        gamma_stretched = np.power(norm_val, 1.35) * 255.0
        is_pure_bg = (lum >= eff_cutoff) & (sat < 26.0)
        gamma_stretched[is_pure_bg] = 255.0
        out_img = pil_image.fromarray(np.clip(gamma_stretched, 0.0, 255.0).astype(np.uint8), mode="RGB")

        # 裁除旋转留白并保留 28px 呼吸边，提升 VLM 有效分辨率占比
        out_lum = np.mean(gamma_stretched, axis=2)
        ys, xs = np.where(out_lum < 235.0)
        if ys.size > 100 and xs.size > 100:
            h_img, w_img = out_lum.shape
            pad = 28
            out_img = out_img.crop(
                (
                    max(0, int(xs.min()) - pad),
                    max(0, int(ys.min()) - pad),
                    min(w_img, int(xs.max()) + pad),
                    min(h_img, int(ys.max()) + pad),
                )
            )

        out_img = pil_enhance.Contrast(out_img).enhance(float(contrast_factor))
        out_img = out_img.filter(pil_filter.UnsharpMask(radius=1.0, percent=110, threshold=3))
        return out_img

    @staticmethod
    def crop_bbox_norm(
        image: Any,
        bbox_norm: Sequence[float],
        pad_x: float = 0.05,
        pad_y_top: float = 0.04,
        pad_y_bottom: float = 0.10,
    ) -> Any:
        """按归一化坐标框 `[x1, y1, x2, y2]` 裁剪高清局部特写，并附加防表格底行截断的非对称安全边距。"""
        if len(bbox_norm) != 4:
            raise ValueError(f"bbox_norm 必须包含 4 个归一化坐标，当前长度：{len(bbox_norm)}")
        rgb = _ensure_pil_rgb(image, feature="归一化区域局部裁剪")
        w, h = rgb.size
        rx1, ry1, rx2, ry2 = [float(v) for v in bbox_norm]
        if max(abs(rx1), abs(ry1), abs(rx2), abs(ry2)) > 1.5:
            rx1, ry1, rx2, ry2 = rx1 / 1000.0, ry1 / 1000.0, rx2 / 1000.0, ry2 / 1000.0
        rx1, rx2 = min(rx1, rx2), max(rx1, rx2)
        ry1, ry2 = min(ry1, ry2), max(ry1, ry2)

        x1 = max(0.0, rx1 - pad_x)
        y1 = max(0.0, ry1 - pad_y_top)
        x2 = min(1.0, rx2 + pad_x)
        y2 = min(1.0, ry2 + pad_y_bottom)

        px1 = max(0, min(w - 1, int(round(x1 * w))))
        py1 = max(0, min(h - 1, int(round(y1 * h))))
        px2 = max(px1 + 1, min(w, int(round(x2 * w))))
        py2 = max(py1 + 1, min(h, int(round(y2 * h))))
        return rgb.crop((px1, py1, px2, py2))

    @classmethod
    def detect_degradation(
        cls,
        image: Any,
        *,
        skew_threshold_deg: float = 2.0,
        low_contrast_std: float = 35.0,
    ) -> dict[str, Any]:
        """确定性探测图像歪斜角与低对比度/灰底退化程度，返回量化诊断与建议工具动作列表。"""
        rgb = _ensure_pil_rgb(image, feature="视觉退化自动检测")
        gray_arr = np.asarray(rgb.convert("L"), dtype=np.float32)
        gray_std = round(float(np.std(gray_arr)), 2)
        paper_median = round(float(np.median(gray_arr)), 2)
        est_angle = cls.estimate_skew_angle(rgb)

        is_skewed = abs(est_angle) >= float(skew_threshold_deg)
        is_low_contrast = gray_std < float(low_contrast_std) or (paper_median < 238.0 and gray_std < 48.0)

        recommended: list[str] = []
        if is_skewed:
            recommended.append("deskew")
        if is_low_contrast:
            recommended.append("enhance_contrast")

        return {
            "estimated_skew_deg": est_angle,
            "gray_std": gray_std,
            "paper_median": paper_median,
            "is_skewed": is_skewed,
            "is_low_contrast": is_low_contrast,
            "recommended_actions": recommended,
        }

    @classmethod
    def _run_plan_in_memory(
        cls,
        image: Any,
        plan: dict[str, Any],
    ) -> tuple[Any, float, list[dict[str, Any]]]:
        """在内存中顺序执行视觉工具计划，返回 `(处理后 PIL Image, 纠偏角, 工具轨迹)`。"""
        cur = _ensure_pil_rgb(image, feature="Thinking-with-Images 工具箱执行")
        actions = [str(a).strip().lower() for a in (plan.get("actions") or [])]
        trace: list[dict[str, Any]] = []
        detected_angle = 0.0

        if "deskew" in actions:
            explicit_angle = plan.get("angle_deg")
            cur, detected_angle = cls.deskew_image(
                cur,
                angle_deg=float(explicit_angle) if explicit_angle is not None else None,
            )
            trace.append(
                {
                    "tool": "deskew",
                    "applied_angle_deg": detected_angle,
                    "new_size": list(cur.size),
                }
            )
        if "enhance_contrast" in actions:
            cur = cls.enhance_contrast_and_denoise(cur)
            trace.append(
                {
                    "tool": "enhance_contrast",
                    "new_size": list(cur.size),
                }
            )
        if "crop_zoom" in actions and isinstance(plan.get("bbox"), (list, tuple)) and len(plan["bbox"]) == 4:
            bbox = [float(v) for v in plan["bbox"]]
            cur = cls.crop_bbox_norm(cur, bbox)
            trace.append(
                {
                    "tool": "crop_zoom",
                    "bbox_norm": bbox,
                    "new_size": list(cur.size),
                }
            )
        return cur, detected_angle, trace

    @classmethod
    def execute_plan(
        cls,
        image_path: Path | str,
        plan: dict[str, Any],
        out_dir: Path | str,
        prefix: str = "twi",
    ) -> dict[str, Any]:
        """按 VLM 规划的 `actions` 顺序执行 `deskew` / `enhance_contrast` / `crop_zoom` 并落盘增强图像。"""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        cur, detected_angle, trace = cls._run_plan_in_memory(image_path, plan)

        out_path = target_dir / f"{prefix}_enhanced.png"
        cur.save(out_path, format="PNG")
        return {
            "enhanced_path": str(out_path.resolve()),
            "applied_angle_deg": detected_angle,
            "final_size": list(cur.size),
            "tool_trace": trace,
        }


# ==============================================================================
# 4. 高层视觉原生检索门面（VisualNativeRetriever）与主动视觉问答（AgenticVisualQA）
# ==============================================================================


def _match_page_filters(page: VisualPageAsset, filters: dict[str, Any] | None) -> bool:
    """对 `VisualPageAsset` 字段及 `metadata` 执行声明式标量过滤（支持等值、集合包含与数值范围）。"""
    if not filters:
        return True
    for key, expected in filters.items():
        if hasattr(page, key):
            actual = getattr(page, key)
        else:
            actual = page.metadata.get(key)

        if isinstance(expected, dict):
            if "in" in expected and actual not in expected["in"]:
                return False
            if "nin" in expected and actual in expected["nin"]:
                return False
            if "eq" in expected and actual != expected["eq"]:
                return False
            if "ne" in expected and actual == expected["ne"]:
                return False
            if "gte" in expected and (actual is None or actual < expected["gte"]):
                return False
            if "gt" in expected and (actual is None or actual <= expected["gt"]):
                return False
            if "lte" in expected and (actual is None or actual > expected["lte"]):
                return False
            if "lt" in expected and (actual is None or actual >= expected["lt"]):
                return False
        elif isinstance(expected, (list, tuple, set, frozenset)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


class VisualNativeRetriever(BaseRetriever):
    """视觉原生多模态检索器（实现 `BaseRetriever` 协议，可直接注册入 `HybridRetrievalOrchestrator`）。

    核心能力：
    - 统一调用 `OmniModelClient.embed_images` / `embed_vl_texts` / `rerank_images`（全链路自带 `image_tokens > 0` 熔断）；
    - 支持可注入 `embed_image_fn` / `embed_text_fn` / `rerank_images_fn`，满足零网络离线单元测试与自定义本地编码器；
    - 支持内存与磁盘 `.npz` 指纹缓存（按 `page_id + asset_md5 + model + dimensions` 校验，未变更免重复计费）；
    - 支持可选像素级视觉精排（`rerank=True`）、ViDoRAG 双分量 GMM 动态截断（`use_gmm=True`）及文本+视觉双轨混合 RRF。
    """

    def __init__(
        self,
        pages: Sequence[VisualPageAsset],
        model_client: Any | None = None,
        *,
        embed_image_fn: Callable[[Sequence[Any]], np.ndarray | tuple[np.ndarray, list[int]]] | None = None,
        embed_text_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
        rerank_images_fn: Callable[[str, Sequence[Any], int], Sequence[Any]] | None = None,
        vl_embedding_model: str = DEFAULT_VL_EMBEDDING_MODEL,
        vl_reranker_model: str = DEFAULT_VL_RERANKER_MODEL,
        dimensions: int | None = 512,
        max_side: int = 1280,
        query_instruction: str | None = DEFAULT_VL_QUERY_INSTRUCTION,
        cache_path: Path | str | None = None,
        cache_dir: Path | str | None = None,
        gmm_selector: GMMDynamicTopKSelector | None = None,
        verify_image_tokens: bool = True,
        channel_name: str = "vision_native",
    ) -> None:
        self.channel_name = channel_name
        self._pages: list[VisualPageAsset] = list(pages)
        self._page_lookup: dict[str, VisualPageAsset] = {p.page_id: p for p in self._pages}
        self._doc_page_lookup: dict[tuple[str, int], str] = {
            (p.doc_id, int(p.page_num)): p.page_id for p in self._pages
        }
        self.model_client = model_client
        self._embed_image_fn = embed_image_fn
        self._embed_text_fn = embed_text_fn
        self._rerank_images_fn = rerank_images_fn
        self.vl_embedding_model = vl_embedding_model
        self.vl_reranker_model = vl_reranker_model
        self.dimensions = dimensions
        self.max_side = int(max_side)
        self.query_instruction = query_instruction
        if cache_path is not None:
            self.cache_path: Path | None = Path(cache_path)
        elif cache_dir is not None:
            self.cache_path = Path(cache_dir) / "vision_embeddings.npz"
        else:
            self.cache_path = None
        self.gmm_selector = gmm_selector or GMMDynamicTopKSelector()
        self.verify_image_tokens = bool(verify_image_tokens)

        self._page_vectors: np.ndarray | None = None
        self._page_vectors_f64: np.ndarray | None = None
        self._last_image_tokens: list[int] = []

    @property
    def pages(self) -> list[VisualPageAsset]:
        """返回当前已注册的视觉页资产列表副本。"""
        return list(self._pages)

    @property
    def is_indexed(self) -> bool:
        """返回当前视觉页向量索引是否已就绪。"""
        return self._page_vectors is not None

    @property
    def last_image_tokens(self) -> list[int]:
        """返回最近一次建索消耗的各批次真实 `image_tokens` 列表（离线回调模式为空）。"""
        return list(self._last_image_tokens)

    def add_pages(self, pages: Sequence[VisualPageAsset]) -> None:
        """追加新的视觉页资产并使内存向量缓存失效，下一次检索或调用 `index_pages()` 时自动重建。"""
        if not pages:
            return
        for page in pages:
            if page.page_id in self._page_lookup:
                idx = next(i for i, p in enumerate(self._pages) if p.page_id == page.page_id)
                self._pages[idx] = page
            else:
                self._pages.append(page)
            self._page_lookup[page.page_id] = page
            self._doc_page_lookup[(page.doc_id, int(page.page_num))] = page.page_id
        self._page_vectors = None
        self._page_vectors_f64 = None

    def _resolve_cache_files(self) -> tuple[Path, Path] | None:
        """解析向量磁盘缓存对应的 `.npz` 数据文件与 `.meta.json` 指纹元数据文件路径。"""
        if self.cache_path is None:
            return None
        if self.cache_path.suffix.lower() == ".npz":
            npz_file = self.cache_path
            meta_file = self.cache_path.with_suffix(".meta.json")
        else:
            npz_file = self.cache_path / "vision_pages_index.npz"
            meta_file = self.cache_path / "vision_pages_index.meta.json"
        return npz_file, meta_file

    def _build_corpus_signature(self) -> str:
        """基于有序页面列表、MD5 内容指纹、模型与维度计算确定性缓存签名。"""
        sig_payload = {
            "model": self.vl_embedding_model,
            "dimensions": self.dimensions,
            "max_side": self.max_side,
            "pages": [
                {
                    "page_id": p.page_id,
                    "asset_md5": p.asset_md5 or "",
                    "image_path": p.image_path,
                }
                for p in self._pages
            ],
        }
        raw = json.dumps(sig_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _try_load_disk_cache(self, signature: str) -> np.ndarray | None:
        """尝试从磁盘加载签名完全一致的视觉页向量缓存。"""
        files = self._resolve_cache_files()
        if files is None:
            return None
        npz_file, meta_file = files
        if not (npz_file.is_file() and meta_file.is_file()):
            return None
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("signature") != signature or meta.get("page_ids") != [p.page_id for p in self._pages]:
                return None
            with np.load(npz_file) as data:
                vecs = np.asarray(data["vectors"], dtype=np.float32)
            if vecs.shape[0] != len(self._pages):
                return None
            return vecs
        except Exception:
            return None

    def _save_disk_cache(self, signature: str, vectors: np.ndarray) -> None:
        """将视觉页向量矩阵与校验签名原子写入磁盘缓存。"""
        files = self._resolve_cache_files()
        if files is None:
            return
        npz_file, meta_file = files
        npz_file.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        np.savez_compressed(buf, vectors=vectors.astype(np.float32))
        _atomic_write_bytes(npz_file, buf.getvalue())
        meta = {
            "signature": signature,
            "model": self.vl_embedding_model,
            "dimensions": self.dimensions,
            "count": len(self._pages),
            "page_ids": [p.page_id for p in self._pages],
        }
        _atomic_write_text(meta_file, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    def index_pages(self, *, force_rebuild: bool = False) -> np.ndarray:
        """为所有注册页面建立（或从内存/磁盘缓存恢复）视觉原生向量索引，返回 `(N, D)` `float32` 单位矩阵。"""
        if not self._pages:
            empty = np.zeros((0, int(self.dimensions or 0)), dtype=np.float32)
            self._page_vectors = empty
            self._page_vectors_f64 = empty.astype(np.float64)
            self._last_image_tokens = []
            return empty

        if self._page_vectors is not None and not force_rebuild:
            return self._page_vectors

        signature = self._build_corpus_signature()
        if not force_rebuild:
            cached = self._try_load_disk_cache(signature)
            if cached is not None:
                unit_f64 = _l2_normalize_2d(cached)
                self._page_vectors_f64 = unit_f64
                self._page_vectors = unit_f64.astype(np.float32)
                self._last_image_tokens = []
                return self._page_vectors

        image_inputs = [p.image_path for p in self._pages]
        img_tokens: list[int] = []
        if self._embed_image_fn is not None:
            raw_out = self._embed_image_fn(image_inputs)
            if isinstance(raw_out, tuple) and len(raw_out) == 2:
                raw_vecs, raw_toks = raw_out
                vecs_arr = np.asarray(raw_vecs)
                img_tokens = [int(t) for t in raw_toks]
            else:
                vecs_arr = np.asarray(raw_out)
        elif self.model_client is not None:
            vecs_arr, img_tokens = self.model_client.embed_images(
                image_inputs,
                model=self.vl_embedding_model,
                dimensions=self.dimensions,
                normalize=True,
                batch_size=1,
                max_side=self.max_side,
                verify_image_tokens=self.verify_image_tokens,
            )
        else:
            raise InvalidRequestError(
                "VisualNativeRetriever 建索失败：请提供 `model_client`（OmniModelClient）或离线 `embed_image_fn`。"
            )

        unit_f64 = _l2_normalize_2d(vecs_arr)
        if unit_f64.shape[0] != len(self._pages):
            raise InvalidRequestError(
                f"视觉页编码条数与输入页数不匹配：期望 {len(self._pages)}，实际 {unit_f64.shape[0]}。"
            )

        self._page_vectors_f64 = unit_f64
        self._page_vectors = unit_f64.astype(np.float32)
        self._last_image_tokens = img_tokens
        self._save_disk_cache(signature, self._page_vectors)
        return self._page_vectors

    def _encode_query(self, query: str) -> np.ndarray:
        """将文本查询编码到图文共享向量空间并返回归一化 1D `float64` 向量。"""
        if self._embed_text_fn is not None:
            q_mat = _l2_normalize_2d(np.asarray(self._embed_text_fn([query])))
            return q_mat[0]
        if self.model_client is None:
            raise InvalidRequestError(
                "VisualNativeRetriever 查询编码失败：请提供 `model_client` 或离线 `embed_text_fn`。"
            )
        q_mat = self.model_client.embed_vl_texts(
            [query],
            model=self.vl_embedding_model,
            dimensions=self.dimensions,
            normalize=True,
            instruction=self.query_instruction,
        )
        return _l2_normalize_2d(q_mat)[0]

    def _rerank_candidates(
        self,
        query: str,
        candidates: list[tuple[VisualPageAsset, float]],
    ) -> list[tuple[VisualPageAsset, float, float]]:
        """调用视觉精排器对候选页原图做跨模态精排，返回 `[(page, rerank_score, coarse_score), ...]`。"""
        if not candidates:
            return []
        cand_images = [p.image_path for p, _ in candidates]
        if self._rerank_images_fn is not None:
            raw_items = list(self._rerank_images_fn(query, cand_images, len(cand_images)))
        elif self.model_client is not None:
            raw_items = self.model_client.rerank_images(
                query,
                cand_images,
                model=self.vl_reranker_model,
                top_n=len(cand_images),
                max_side=self.max_side,
                verify_image_tokens=self.verify_image_tokens,
            )
        else:
            raise InvalidRequestError(
                "VisualNativeRetriever 启用了 rerank=True，但未提供 `model_client` 或 `rerank_images_fn`。"
            )

        reranked: list[tuple[VisualPageAsset, float, float]] = []
        seen_idx: set[int] = set()
        for item in raw_items:
            if isinstance(item, tuple) and len(item) >= 2:
                idx, sc = int(item[0]), float(item[1])
            elif hasattr(item, "index") and hasattr(item, "score"):
                idx, sc = int(item.index), float(item.score)
            elif isinstance(item, dict):
                idx = int(item["index"])
                sc = float(item.get("score", item.get("relevance_score", 0.0)))
            else:
                continue
            if 0 <= idx < len(candidates) and idx not in seen_idx:
                seen_idx.add(idx)
                page, coarse_sc = candidates[idx]
                reranked.append((page, sc, coarse_sc))
        reranked.sort(key=lambda row: -row[1])
        return reranked

    def search_pages(
        self,
        query: str,
        top_k: int = 5,
        rerank: bool = False,
        rerank_candidates: int = 5,
        use_gmm: bool = False,
        *,
        filters: dict[str, Any] | None = None,
        gmm_selector: GMMDynamicTopKSelector | None = None,
    ) -> tuple[list[VisualSearchHit], GMMSelectionResult | None]:
        """执行视觉原生页面检索（可选像素级精排与 ViDoRAG GMM 自适应动态 Top-K 选页）。"""
        if top_k <= 0 or not self._pages:
            return [], None

        if self._page_vectors_f64 is None:
            self.index_pages()
        assert self._page_vectors_f64 is not None

        valid_indices = [idx for idx, page in enumerate(self._pages) if _match_page_filters(page, filters)]
        if not valid_indices:
            return [], None

        q_vec = self._encode_query(query)
        cand_mat = self._page_vectors_f64[valid_indices]
        if q_vec.shape[0] != cand_mat.shape[1]:
            raise ValueError(
                f"查询向量维度（{q_vec.shape[0]}）与视觉页索引维度（{cand_mat.shape[1]}）不一致。"
            )

        raw_scores = np.einsum("d,nd->n", q_vec, cand_mat)
        order = np.argsort(-raw_scores)

        # 若启用精排或 GMM，先取足够宽的候选池以支撑像素重排与双峰拟合
        pool_size = min(
            len(valid_indices),
            max(int(top_k), int(rerank_candidates)) if (rerank or use_gmm) else int(top_k),
        )
        coarse_candidates: list[tuple[VisualPageAsset, float]] = [
            (self._pages[valid_indices[int(pos)]], float(raw_scores[int(pos)]))
            for pos in order[:pool_size]
        ]

        if rerank:
            reranked_rows = self._rerank_candidates(query, coarse_candidates)
            scored_hits = [
                VisualSearchHit(
                    page=page,
                    score=round(rrk_score, 6),
                    source="vl_reranker",
                    rank=rank_idx,
                    metadata={"coarse_embedding_score": round(coarse_sc, 6)},
                )
                for rank_idx, (page, rrk_score, coarse_sc) in enumerate(reranked_rows, start=1)
            ]
        else:
            scored_hits = [
                VisualSearchHit(
                    page=page,
                    score=round(coarse_sc, 6),
                    source="vl_embedding",
                    rank=rank_idx,
                    metadata={},
                )
                for rank_idx, (page, coarse_sc) in enumerate(coarse_candidates, start=1)
            ]

        gmm_res: GMMSelectionResult | None = None
        if use_gmm:
            selector = gmm_selector or self.gmm_selector
            gmm_res = selector.select([(h.page.page_id, h.score) for h in scored_hits])
            selected_set = set(gmm_res.selected_ids)
            final_hits = [h for h in scored_hits if h.page.page_id in selected_set][: gmm_res.dynamic_k]
        else:
            final_hits = scored_hits[: int(top_k)]

        for rank_idx, hit in enumerate(final_hits, start=1):
            hit.rank = rank_idx
        return final_hits, gmm_res

    def _extract_page_id_from_text_hit(self, item: Any) -> str | None:
        """将文本检索命中对象（`RetrievalHit` / `(id, score)` / `str` / `dict`）解析为对齐的 `page_id`。"""
        if isinstance(item, str):
            return item if item in self._page_lookup else None
        if isinstance(item, tuple) and len(item) >= 1:
            cand = str(item[0])
            return cand if cand in self._page_lookup else None
        if isinstance(item, dict):
            for key in ("page_id", "chunk_id", "id"):
                val = item.get(key)
                if val and str(val) in self._page_lookup:
                    return str(val)
            doc_id = item.get("doc_id")
            pg_num = item.get("page_num")
            if doc_id is not None and pg_num is not None:
                return self._doc_page_lookup.get((str(doc_id), int(pg_num)))
            return None
        if isinstance(item, RetrievalHit):
            for meta_src in (item.metadata, item.document.metadata):
                pid = meta_src.get("page_id")
                if pid and str(pid) in self._page_lookup:
                    return str(pid)
                pg_num = meta_src.get("page_num")
                if pg_num is not None:
                    mapped = self._doc_page_lookup.get((item.doc_id, int(pg_num)))
                    if mapped is not None:
                        return mapped
                    guess = f"{item.doc_id}_p{int(pg_num):02d}"
                    if guess in self._page_lookup:
                        return guess
            if item.chunk_id in self._page_lookup:
                return item.chunk_id
            if item.doc_id in self._page_lookup:
                return item.doc_id
            return None
        return None

    def hybrid_rrf_with_text(
        self,
        query: str,
        text_hits: Sequence[RetrievalHit | tuple[str, float] | str | dict[str, Any]],
        *,
        vision_weight: float = 0.6,
        text_weight: float = 0.4,
        top_k: int = 5,
        rrf_k: int = 60,
        rerank: bool = False,
        rerank_candidates: int = 5,
        vision_candidates: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[VisualSearchHit]:
        """执行视觉原生通道 + 外部文本检索通道的跨模态加权 RRF 双轨融合（可选衔接像素级精排）。"""
        if top_k <= 0 or not self._pages:
            return []

        eff_vision_k = vision_candidates or max(int(top_k) * 2, int(rerank_candidates), 10)
        vision_hits, _ = self.search_pages(
            query,
            top_k=eff_vision_k,
            rerank=False,
            use_gmm=False,
            filters=filters,
        )
        vision_ids = [h.page.page_id for h in vision_hits]
        vision_rank_map = {pid: idx for idx, pid in enumerate(vision_ids, start=1)}

        text_ids: list[str] = []
        for item in text_hits:
            pid = self._extract_page_id_from_text_hit(item)
            if pid is not None and _match_page_filters(self._page_lookup[pid], filters):
                text_ids.append(pid)
        text_rank_map: dict[str, int] = {}
        for pid in text_ids:
            if pid not in text_rank_map:
                text_rank_map[pid] = len(text_rank_map) + 1

        fused_pairs = reciprocal_rank_fusion_ids(
            [(vision_ids, vision_weight), (text_ids, text_weight)],
            k=rrf_k,
        )
        fused_pages: list[tuple[VisualPageAsset, float]] = [
            (self._page_lookup[pid], sc) for pid, sc in fused_pairs if pid in self._page_lookup
        ]
        if not fused_pages:
            return []

        if rerank:
            pool = fused_pages[: max(int(top_k), int(rerank_candidates))]
            reranked = self._rerank_candidates(query, pool)
            results: list[VisualSearchHit] = []
            for rank_idx, (page, rrk_sc, rrf_sc) in enumerate(reranked[: int(top_k)], start=1):
                results.append(
                    VisualSearchHit(
                        page=page,
                        score=round(rrk_sc, 6),
                        source="hybrid_vision_text_rrf_rerank",
                        rank=rank_idx,
                        metadata={
                            "rrf_score": round(rrf_sc, 6),
                            "vision_rank": vision_rank_map.get(page.page_id),
                            "text_rank": text_rank_map.get(page.page_id),
                        },
                    )
                )
            return results

        return [
            VisualSearchHit(
                page=page,
                score=round(rrf_sc, 6),
                source="hybrid_vision_text_rrf",
                rank=rank_idx,
                metadata={
                    "rrf_score": round(rrf_sc, 6),
                    "vision_rank": vision_rank_map.get(page.page_id),
                    "text_rank": text_rank_map.get(page.page_id),
                },
            )
            for rank_idx, (page, rrf_sc) in enumerate(fused_pages[: int(top_k)], start=1)
        ]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[RetrievalHit]:
        """实现 `BaseRetriever` 统一协议，将视觉原生页命中封装为标准 `list[RetrievalHit]` 供总控融合。"""
        rerank = bool(kwargs.get("rerank", False))
        rerank_candidates = int(kwargs.get("rerank_candidates", max(int(top_k), 5)))
        use_gmm = bool(kwargs.get("use_gmm", False))

        v_hits, gmm_res = self.search_pages(
            query,
            top_k=top_k,
            rerank=rerank,
            rerank_candidates=rerank_candidates,
            use_gmm=use_gmm,
            filters=filters,
        )

        out: list[RetrievalHit] = []
        for vh in v_hits:
            page = vh.page
            fallback_desc = f"[VisualPage {page.page_id} | page={page.page_num} | image={page.image_path}]"
            display_text = page.governed_text.strip() or fallback_desc
            doc_meta = {
                **page.metadata,
                "modality": "vision",
                "page_id": page.page_id,
                "page_num": page.page_num,
                "image_path": page.image_path,
                "width": page.width,
                "height": page.height,
                "dpi": page.dpi,
                "asset_md5": page.asset_md5,
                "patch_tokens_28x28": page.patch_tokens_28x28,
                "visual_block_count": page.visual_block_count,
                "route_tier": page.route_tier,
            }
            doc = RetrievalDocument(
                chunk_id=page.page_id,
                doc_id=page.doc_id,
                text=display_text,
                clean_text=display_text,
                parent_id=page.doc_id,
                parent_text=display_text,
                section_path=str(page.metadata.get("section_path", f"page_{page.page_num:02d}")),
                department=str(page.metadata.get("department", "general")),
                status=str(page.metadata.get("status", "active")),
                access_level=str(page.metadata.get("access_level", "internal")),
                metadata=doc_meta,
            )
            hit_meta = {
                **vh.metadata,
                "modality": "vision",
                "page_id": page.page_id,
                "page_num": page.page_num,
                "image_path": page.image_path,
                "vision_source": vh.source,
            }
            if gmm_res is not None:
                hit_meta["gmm_dynamic_k"] = gmm_res.dynamic_k
                hit_meta["gmm_decision_mode"] = gmm_res.decision_mode
            out.append(
                RetrievalHit(
                    document=doc,
                    score=vh.score,
                    source=self.channel_name,
                    rank=vh.rank,
                    metadata=hit_meta,
                )
            )
        return out


class AgenticVisualQA:
    """前沿主动视觉问答门面：统一封装单页/跨页多图推理、VRAG-RL 主动缩放裁剪与 Thinking-with-Images 工具闭环。

    所有视觉模型推理一律经由 `OmniModelClient.chat_with_image` / `chat_with_images` 发起，
    自动继承重试、熔断器、限流与成本账本能力。
    """

    def __init__(
        self,
        model_client: Any,
        *,
        vlm_model: str | None = None,
        temperature: float = 0.0,
        default_system_prompt: str | None = None,
    ) -> None:
        if model_client is None:
            raise InvalidRequestError("AgenticVisualQA 需要提供有效的 `model_client`（OmniModelClient）。")
        self.model_client = model_client
        self.vlm_model = vlm_model
        self.temperature = float(temperature)
        self.default_system_prompt = default_system_prompt

    @staticmethod
    def _as_page_asset(page_or_image: VisualPageAsset | Path | str) -> VisualPageAsset:
        """将 `VisualPageAsset` 或裸图像路径统一封装为标准 `VisualPageAsset`。"""
        if isinstance(page_or_image, VisualPageAsset):
            return page_or_image
        img_path = Path(page_or_image)
        resolved = str(img_path.resolve()) if img_path.exists() else str(page_or_image)
        return VisualPageAsset(
            page_id=img_path.stem or "image_p01",
            doc_id=img_path.stem or "image",
            page_num=1,
            image_path=resolved,
        )

    @staticmethod
    def _parse_bbox_json(raw_text: str) -> tuple[list[float], str]:
        """容错解析 VLM 返回的归一化定位框 `[x1, y1, x2, y2]`（兼容 `[0, 1]` 与 `[0, 1000]` 坐标系）。"""
        cleaned = re.sub(r"```(?:json)?\s*", "", raw_text or "", flags=re.IGNORECASE).replace("```", "").strip()
        l_pos = cleaned.find("{")
        r_pos = cleaned.rfind("}")
        if l_pos != -1 and r_pos > l_pos:
            try:
                obj = json.loads(cleaned[l_pos : r_pos + 1])
                raw_box = obj.get("bbox")
                reason = str(obj.get("reason", "")).strip()
                if isinstance(raw_box, list) and len(raw_box) == 4:
                    vals = [float(v) for v in raw_box]
                    if max(abs(v) for v in vals) > 1.5:
                        vals = [v / 1000.0 for v in vals]
                    x1, y1, x2, y2 = vals
                    x1, x2 = min(x1, x2), max(x1, x2)
                    y1, y2 = min(y1, y2), max(y1, y2)
                    if (x2 - x1) >= 0.08 and (y2 - y1) >= 0.08:
                        return [max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)], reason
            except Exception:
                pass
        return [0.0, 0.0, 1.0, 1.0], "解析坐标失败，安全回退全页"

    @staticmethod
    def _parse_tool_plan_json(
        raw_text: str,
        *,
        fallback_actions: Sequence[str] = ("deskew", "enhance_contrast"),
    ) -> tuple[dict[str, Any], bool]:
        """容错解析 VLM 规划的 Thinking-with-Images 工具动作 JSON，返回 `(plan_dict, parsed_ok)`。"""
        cleaned = re.sub(r"```(?:json)?\s*", "", raw_text or "", flags=re.IGNORECASE).replace("```", "").strip()
        l_pos = cleaned.find("{")
        r_pos = cleaned.rfind("}")
        if l_pos != -1 and r_pos > l_pos:
            try:
                parsed = json.loads(cleaned[l_pos : r_pos + 1])
                if isinstance(parsed, dict) and isinstance(parsed.get("actions"), list):
                    valid_actions = [
                        str(a).strip().lower()
                        for a in parsed["actions"]
                        if str(a).strip().lower() in _ALLOWED_VISUAL_TOOLS
                    ]
                    out_plan: dict[str, Any] = {
                        "diagnosis": str(parsed.get("diagnosis", "")).strip(),
                        "actions": valid_actions,
                    }
                    if isinstance(parsed.get("bbox"), list) and len(parsed["bbox"]) == 4:
                        out_plan["bbox"] = [float(v) for v in parsed["bbox"]]
                    return out_plan, True
            except Exception:
                pass
        return {"diagnosis": "fallback", "actions": list(fallback_actions)}, False

    def _invoke_vlm(
        self,
        prompt: str,
        images: Sequence[str | Path | bytes],
        *,
        max_side: int | None = 1600,
        max_tokens: int = 512,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """统一调度 `OmniModelClient.chat_with_image` / `chat_with_images` 并提取标准计量字段。"""
        if not images:
            raise InvalidRequestError("VLM 推理至少需要传入 1 张图像。")
        eff_sys = system_prompt if system_prompt is not None else self.default_system_prompt
        t0 = time.perf_counter()

        common_kwargs: dict[str, Any] = {
            "model": self.vlm_model,
            "temperature": self.temperature,
            "max_tokens": int(max_tokens),
            "enable_thinking": False,
            "system_prompt": eff_sys,
        }

        if len(images) == 1:
            single_fn = getattr(self.model_client, "chat_with_image", None)
            multi_fn = getattr(self.model_client, "chat_with_images", None)
            if max_side is not None and single_fn is not None and _accepts_kwarg(single_fn, "max_side"):
                resp = single_fn(prompt=prompt, image=images[0], max_side=max_side, **common_kwargs)
            elif max_side is not None and multi_fn is not None and _accepts_kwarg(multi_fn, "max_side"):
                resp = multi_fn(prompt=prompt, images=[images[0]], max_side=max_side, **common_kwargs)
            elif single_fn is not None:
                resp = single_fn(prompt=prompt, image=images[0], **common_kwargs)
            elif multi_fn is not None:
                resp = multi_fn(prompt=prompt, images=[images[0]], **common_kwargs)
            else:
                raise InvalidRequestError("model_client 未实现 `chat_with_image` 或 `chat_with_images` 接口。")
        else:
            multi_fn = getattr(self.model_client, "chat_with_images", None)
            if multi_fn is None:
                raise InvalidRequestError("多图联合推理要求 model_client 实现 `chat_with_images` 接口。")
            if max_side is not None and _accepts_kwarg(multi_fn, "max_side"):
                resp = multi_fn(prompt=prompt, images=list(images), max_side=max_side, **common_kwargs)
            else:
                resp = multi_fn(prompt=prompt, images=list(images), **common_kwargs)

        fallback_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(resp, dict):
            return {
                "content": str(resp.get("content", "")).strip(),
                "prompt_tokens": int(resp.get("prompt_tokens", 0)),
                "completion_tokens": int(resp.get("completion_tokens", 0)),
                "latency_ms": round(float(resp.get("latency_ms", fallback_ms)), 2),
                "model": str(resp.get("model", self.vlm_model or "")),
            }
        return {
            "content": str(getattr(resp, "content", "")).strip(),
            "prompt_tokens": int(getattr(resp, "prompt_tokens", 0)),
            "completion_tokens": int(getattr(resp, "completion_tokens", 0)),
            "latency_ms": round(float(getattr(resp, "latency_ms", fallback_ms)), 2),
            "model": str(getattr(resp, "model", self.vlm_model or "")),
        }

    def answer_pages(
        self,
        question: str,
        pages: Sequence[VisualPageAsset | Path | str],
        *,
        max_side: int = 1600,
        max_tokens: int = 512,
        system_prompt: str | None = None,
        gmm_result: GMMSelectionResult | None = None,
    ) -> VisualAnswerResult:
        """单页精读或 M3DocRAG 跨页多图联合推理：将多张证据页原图一次性打包直喂 VLM。"""
        if not pages:
            raise InvalidRequestError("answer_pages 至少需要提供 1 张证据页面。")
        assets = [self._as_page_asset(p) for p in pages]
        image_paths = [a.image_path for a in assets]

        if len(assets) == 1:
            prompt = (
                f"请严格依据所给的文档页面原图精确回答下面问题：\n问题：{question}\n"
                "要求：仔细核对图中的数字、小数、图表曲线、表格单元格、箭头连线标签与角落附注，简洁准确作答；"
                "若图中缺少必要证据请明确说明，严禁臆测。"
            )
            mode = "single_page_vlm"
        else:
            page_labels = "、".join(f"图像{i}({a.page_id})" for i, a in enumerate(assets, start=1))
            prompt = (
                f"请严格依据所给的多张文档页面原图（{page_labels}）进行跨页联合推理并回答：\n问题：{question}\n"
                "要求：若信息分散在不同图像中，请跨图对齐并给出明确计算/排序结论及全部精确原值；"
                "若所有图像均缺少关键证据请明确指出缺失，严禁臆测。"
            )
            mode = "multi_page_joint_vlm"

        res = self._invoke_vlm(
            prompt=prompt,
            images=image_paths,
            max_side=max_side,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )
        return VisualAnswerResult(
            question=question,
            answer=res["content"],
            selected_pages=assets,
            prompt_tokens=res["prompt_tokens"],
            completion_tokens=res["completion_tokens"],
            latency_ms=res["latency_ms"],
            gmm_result=gmm_result,
            tool_trace=[
                {
                    "step": mode,
                    "page_ids": [a.page_id for a in assets],
                    "max_side": max_side,
                    "latency_ms": res["latency_ms"],
                }
            ],
            metadata={"mode": mode, "model": res["model"], "page_count": len(assets)},
        )

    def answer_with_crop_zoom(
        self,
        question: str,
        page_or_image: VisualPageAsset | Path | str,
        *,
        high_res_image: Path | str | None = None,
        locate_max_side: int = 768,
        zoom_max_side: int = 1600,
        out_dir: Path | str | None = None,
        max_tokens: int = 512,
        pad_x: float = 0.05,
        pad_y_top: float = 0.04,
        pad_y_bottom: float = 0.12,
        system_prompt: str | None = None,
    ) -> VisualAnswerResult:
        """VRAG-RL 风格 Coarse-to-Fine 两轮主动视觉感知（低清全局定位 BBox -> 高清局部裁剪特写精读）。"""
        asset = self._as_page_asset(page_or_image)
        low_res_src = asset.image_path
        high_res_src = str(Path(high_res_image).resolve()) if high_res_image is not None else asset.image_path

        # Round 1：低分辨率全局定位目标表格或附注区域（宁紧不包旁表、底行完整）
        locate_prompt = (
            f"你正在执行视觉主动缩放定位（Crop-and-Zoom）。用户问题是：\n{question}\n"
            "请观察这张整页图，只框选包含答案的那一个目标表格、图表或附注区域（不要框入旁边无关内容），"
            "并务必把目标区域底部的最后几行完整包在框内。返回归一化坐标 [x1, y1, x2, y2]（0.0~1.0，左上角为 (0,0)，右下角为 (1,1)）。\n"
            '严格只输出 JSON：{"bbox": [x1, y1, x2, y2], "reason": "区域简述"}'
        )
        r_loc = self._invoke_vlm(
            prompt=locate_prompt,
            images=[low_res_src],
            max_side=locate_max_side,
            max_tokens=160,
            system_prompt=system_prompt,
        )
        bbox_norm, loc_reason = self._parse_bbox_json(r_loc["content"])

        # 局部高清裁剪（带加宽底部边距防止长表格底行汇总被裁断）
        _, pil_draw, _, _ = _import_pil(feature="VRAG-RL 局部高清裁剪")
        full_hr_img = _ensure_pil_rgb(high_res_src, feature="VRAG-RL 局部高清裁剪")
        hr_w, hr_h = full_hr_img.size
        crop_img = VisualPerceptionToolkit.crop_bbox_norm(
            full_hr_img,
            bbox_norm,
            pad_x=pad_x,
            pad_y_top=pad_y_top,
            pad_y_bottom=pad_y_bottom,
        )
        cw, ch = crop_img.size
        area_pct = round((cw * ch) / float(max(1, hr_w * hr_h)) * 100.0, 1)

        crop_path_str: str | None = None
        preview_path_str: str | None = None
        zoom_input: str | bytes
        if out_dir is not None:
            target_dir = Path(out_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            prefix = asset.page_id
            crop_file = target_dir / f"{prefix}_zoom_crop.png"
            preview_file = target_dir / f"{prefix}_zoom_locate.png"
            crop_img.save(crop_file, format="PNG")
            crop_path_str = str(crop_file.resolve())

            # 同步绘制绿色定位示意图便于前端/审计回溯
            preview = full_hr_img.copy()
            draw = pil_draw.Draw(preview)
            x1 = max(0, int(round(max(0.0, bbox_norm[0] - pad_x) * hr_w)))
            y1 = max(0, int(round(max(0.0, bbox_norm[1] - pad_y_top) * hr_h)))
            x2 = min(hr_w, int(round(min(1.0, bbox_norm[2] + pad_x) * hr_w)))
            y2 = min(hr_h, int(round(min(1.0, bbox_norm[3] + pad_y_bottom) * hr_h)))
            for off in range(5):
                draw.rectangle(
                    [max(0, x1 - off), max(0, y1 - off), min(hr_w - 1, x2 + off), min(hr_h - 1, y2 + off)],
                    outline=(16, 185, 129),
                )
            preview.save(preview_file, format="PNG")
            preview_path_str = str(preview_file.resolve())
            zoom_input = crop_path_str
        else:
            zoom_input = _pil_to_png_bytes(crop_img)

        # Round 2：将高清局部特写子图送入 VLM 精确读数
        read_prompt = f"请严格看这张局部高清特写图精确回答（保留全部数字、小数与单位，简洁作答）：\n{question}"
        r_zoom = self._invoke_vlm(
            prompt=read_prompt,
            images=[zoom_input],
            max_side=zoom_max_side,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )

        trace = [
            {
                "step": "round1_locate",
                "locate_max_side": locate_max_side,
                "bbox_norm": [round(x, 4) for x in bbox_norm],
                "reason": loc_reason,
                "prompt_tokens": r_loc["prompt_tokens"],
                "latency_ms": r_loc["latency_ms"],
            },
            {
                "step": "crop_bbox_norm",
                "high_res_size": [hr_w, hr_h],
                "crop_size": [cw, ch],
                "crop_area_pct": area_pct,
                "crop_path": crop_path_str,
                "preview_path": preview_path_str,
            },
            {
                "step": "round2_zoom_read",
                "zoom_max_side": zoom_max_side,
                "prompt_tokens": r_zoom["prompt_tokens"],
                "latency_ms": r_zoom["latency_ms"],
            },
        ]
        return VisualAnswerResult(
            question=question,
            answer=r_zoom["content"],
            selected_pages=[asset],
            prompt_tokens=r_loc["prompt_tokens"] + r_zoom["prompt_tokens"],
            completion_tokens=r_loc["completion_tokens"] + r_zoom["completion_tokens"],
            latency_ms=round(r_loc["latency_ms"] + r_zoom["latency_ms"], 2),
            tool_trace=trace,
            metadata={
                "mode": "vrag_crop_zoom",
                "located_bbox_norm": [round(x, 4) for x in bbox_norm],
                "locate_reason": loc_reason,
                "crop_area_pct": area_pct,
                "crop_path": crop_path_str,
                "preview_path": preview_path_str,
            },
        )

    def answer_with_visual_tools(
        self,
        question: str,
        image_path: Path | str | VisualPageAsset,
        *,
        out_dir: Path | str | None = None,
        auto_detect_degradation: bool = True,
        plan_max_side: int = 720,
        read_max_side: int = 1600,
        max_tokens: int = 512,
        system_prompt: str | None = None,
    ) -> VisualAnswerResult:
        """Thinking-with-Images（Thyme / DeepEyes）视觉工具箱闭环：退化诊断 -> 工具链执行 -> 第二轮高清精读。"""
        asset = self._as_page_asset(image_path)
        src_path = asset.image_path
        trace: list[dict[str, Any]] = []

        # 1. 可选本地确定性退化探测（毫秒级量化倾角与低反差特征，为 VLM 规划与兜底提供客观依据）
        probe: dict[str, Any] | None = None
        fallback_actions: list[str] = ["deskew", "enhance_contrast"]
        if auto_detect_degradation:
            probe = VisualPerceptionToolkit.detect_degradation(src_path)
            fallback_actions = list(probe["recommended_actions"])
            trace.append({"step": "degradation_probe", **probe})

        # 2. Round 1：VLM 低清全局诊断并规划视觉预处理工具链（deskew / enhance_contrast / crop_zoom）
        probe_hint = ""
        if probe is not None:
            probe_hint = (
                f"\n本地图像质量探针参考：估计倾角={probe['estimated_skew_deg']:+.2f}°，"
                f"灰度标准差={probe['gray_std']}，建议动作={probe['recommended_actions']}。"
            )
        plan_prompt = (
            "你是一位配备视觉工具箱的文档分析智能体，可用工具包括：\n"
            '- "deskew"：对歪斜旋转的扫描件自动测角并纠偏摆正；\n'
            '- "enhance_contrast"：漂白浅灰斜向水印并大幅增强淡墨文字对比度与锐度；\n'
            '- "crop_zoom"：按归一化 bbox [x1, y1, x2, y2] 裁切局部特写。\n'
            f"当前任务：{question}{probe_hint}\n"
            "请先诊断这张图像存在哪些视觉退化问题，并给出需要依次执行的工具列表（若图像已端正清晰可返回空数组 []）。\n"
            '严格只输出 JSON：{"diagnosis": "缺陷简述", "actions": ["deskew", "enhance_contrast"]}'
        )
        r_plan = self._invoke_vlm(
            prompt=plan_prompt,
            images=[src_path],
            max_side=plan_max_side,
            max_tokens=180,
            system_prompt=system_prompt,
        )
        plan_obj, parsed_ok = self._parse_tool_plan_json(
            r_plan["content"],
            fallback_actions=fallback_actions,
        )
        # 若自动探测开启且 VLM 解析失败或漏掉显著退化动作，则补齐确定性推荐动作
        if auto_detect_degradation and probe is not None and not parsed_ok:
            plan_obj["actions"] = list(probe["recommended_actions"])

        trace.append(
            {
                "step": "round1_vlm_tool_plan",
                "parsed_ok": parsed_ok,
                "plan": plan_obj,
                "prompt_tokens": r_plan["prompt_tokens"],
                "latency_ms": r_plan["latency_ms"],
            }
        )

        # 3. 执行本地确定性视觉工具链（无动作时直通原图）
        applied_angle = 0.0
        enhanced_path_str: str | None = None
        read_input: str | bytes = src_path
        if plan_obj.get("actions"):
            if out_dir is not None:
                exec_res = VisualPerceptionToolkit.execute_plan(
                    src_path,
                    plan_obj,
                    out_dir=Path(out_dir),
                    prefix=f"twi_{asset.page_id}",
                )
                applied_angle = float(exec_res["applied_angle_deg"])
                enhanced_path_str = str(exec_res["enhanced_path"])
                trace.extend(exec_res["tool_trace"])
                read_input = enhanced_path_str
            else:
                enhanced_img, applied_angle, exec_trace = VisualPerceptionToolkit._run_plan_in_memory(
                    src_path,
                    plan_obj,
                )
                trace.extend(exec_trace)
                read_input = _pil_to_png_bytes(enhanced_img)

        # 4. Round 2：将预处理增强并纠偏后的高清图像回传 VLM 精确作答
        read_prompt = f"请严格看图精确回答（保留全部英文编号、数字、小数与单位，简洁作答）：\n{question}"
        r_read = self._invoke_vlm(
            prompt=read_prompt,
            images=[read_input],
            max_side=read_max_side,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )
        trace.append(
            {
                "step": "round2_enhanced_read",
                "read_max_side": read_max_side,
                "prompt_tokens": r_read["prompt_tokens"],
                "latency_ms": r_read["latency_ms"],
            }
        )

        return VisualAnswerResult(
            question=question,
            answer=r_read["content"],
            selected_pages=[asset],
            prompt_tokens=r_plan["prompt_tokens"] + r_read["prompt_tokens"],
            completion_tokens=r_plan["completion_tokens"] + r_read["completion_tokens"],
            latency_ms=round(r_plan["latency_ms"] + r_read["latency_ms"], 2),
            tool_trace=trace,
            metadata={
                "mode": "thinking_with_images_tools",
                "vlm_tool_plan": plan_obj,
                "degradation_probe": probe,
                "applied_angle_deg": applied_angle,
                "enhanced_path": enhanced_path_str,
            },
        )


__all__ = [
    "DEFAULT_VL_QUERY_INSTRUCTION",
    "AgenticVisualQA",
    "GMMDynamicTopKSelector",
    "MuveraFDEEncoder",
    "QdrantMultiVectorStore",
    "TokenPatchPooler",
    "VisualNativeRetriever",
    "VisualPerceptionToolkit",
    "calc_qwen_vl_patch_tokens",
    "colpali_maxsim_score",
    "compute_file_md5",
    "load_vision_index",
    "reciprocal_rank_fusion_ids",
    "render_pdf_pages",
    "render_visual_grounding_heatmap",
]
