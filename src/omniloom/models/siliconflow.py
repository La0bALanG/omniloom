"""硅基流动（SiliconFlow）专属 Embedding / Reranker / VL 多模态检索适配器。

核心能力与工程防坑：
1. ``embed_texts`` / ``aembed_texts``：
   - 支持 MRL 变维输出（``dimensions``）；
   - 支持查询指令前缀（``instruction``，适配 Qwen3-Embedding 检索指令模板）；
   - 分批发送并**严格按服务端返回 ``index`` 重排**，杜绝乱序错位；
   - 使用 ``float64`` 精确计算 L2 范数归一化后再转回紧凑 ``float32`` 矩阵，杜绝低精度漂移与零向量除零。
2. ``rerank`` / ``arerank``：
   - 专属对接硅基流动 ``POST /v1/rerank`` 接口，输出按相关性降序排列的 ``list[RerankItem]``。
3. ``embed_images`` / ``rerank_images``（原生视觉多模态检索，如 Qwen3-VL-Embedding / Qwen3-VL-Reranker）：
   - 严格使用纯 ``{"image": data_uri}`` 载荷（避免混入 ``text`` 导致服务端静默吞图）；
   - **内置 ``image_tokens > 0`` 熔断校验**：一旦检测到服务端返回 ``image_tokens == 0``，
     立即抛出 ``InvalidRequestError(code="zero_image_tokens")`` 阻断伪多模态退化！
"""

from __future__ import annotations

import base64
import io
import mimetypes
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from omniloom.config import OmniLoomConfig
from omniloom.contracts import RerankItem
from omniloom.errors import InvalidRequestError, OptionalDependencyError
from omniloom.models.breaker import CircuitBreaker
from omniloom.models.clock import DEFAULT_CLOCK, Clock
from omniloom.models.middleware import BudgetGuard, RetryPolicy, UsageLedger, active_ledger_var
from omniloom.models.pricing import DEFAULT_PRICING, PricingRegistry
from omniloom.models.transport import AsyncHTTPTransport, SyncHTTPTransport, extract_request_id

DEFAULT_VL_EMBEDDING_MODEL = "Qwen/Qwen3-VL-Embedding-8B"
DEFAULT_VL_RERANKER_MODEL = "Qwen/Qwen3-VL-Reranker-8B"


def detect_image_mime(raw: bytes, fallback: str = "image/png") -> str:
    """基于文件魔数探测常见图像 MIME 类型。"""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith(b"BM"):
        return "image/bmp"
    return fallback


def encode_image_to_data_uri(
    image: Any,
    *,
    max_side: int | None = None,
    require_pillow_for_resize: bool = False,
) -> str:
    """将本地图片路径、原始字节流、内存 PIL Image 或公网 URL 规整为 OpenAI/SiliconFlow 兼容的图像 URI。

    支持：
    - 公网 ``http://`` / ``https://`` URL 或已有 ``data:`` URI：直接原样返回；
    - 本地文件路径（``str`` / ``Path``）：读取字节并按后缀或魔数识别 MIME；
    - 原始图像 ``bytes``：按魔数识别 MIME；
    - 内存中的 ``PIL.Image.Image`` 对象：自动转 RGB 并编码为无损 PNG（零磁盘 IO）；
    - 当指定 ``max_side`` 时，若已安装 Pillow（``omniloom[gov]``），自动等比缩放长边至不超过 ``max_side``。
    """
    if isinstance(image, str):
        stripped = image.strip()
        if stripped.startswith(("http://", "https://", "data:")):
            return stripped
        path = Path(stripped)
        if not path.is_file():
            raise FileNotFoundError(f"待编码图像文件不存在：{path}")
        raw_bytes = path.read_bytes()
        guessed, _ = mimetypes.guess_type(str(path))
        mime = guessed or detect_image_mime(raw_bytes)
    elif isinstance(image, Path):
        if not image.is_file():
            raise FileNotFoundError(f"待编码图像文件不存在：{image}")
        raw_bytes = image.read_bytes()
        guessed, _ = mimetypes.guess_type(str(image))
        mime = guessed or detect_image_mime(raw_bytes)
    elif isinstance(image, (bytes, bytearray)):
        raw_bytes = bytes(image)
        mime = detect_image_mime(raw_bytes)
    elif hasattr(image, "save") and hasattr(image, "convert") and hasattr(image, "size"):
        # 鸭子类型兼容 PIL.Image.Image，避免强依赖 Pillow
        rgb_img = image.convert("RGB")
        buf = io.BytesIO()
        rgb_img.save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        mime = "image/png"
    else:
        raise InvalidRequestError(f"不支持的图像输入类型：{type(image).__name__}")

    if max_side is not None and max_side > 0:
        try:
            from PIL import Image  # type: ignore[import-not-found]
        except ImportError as exc:
            if require_pillow_for_resize:
                raise OptionalDependencyError("pillow", "gov", feature="图像缩放预处理") from exc
        else:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                w, h = img.size
                if max(w, h) > max_side:
                    scale = max_side / float(max(w, h))
                    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
                    resized = img.resize(new_size, Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    fmt = "JPEG" if mime == "image/jpeg" else "PNG"
                    if fmt == "JPEG" and resized.mode not in ("RGB", "L"):
                        resized = resized.convert("RGB")
                    resized.save(buf, format=fmt)
                    raw_bytes = buf.getvalue()
                    mime = "image/jpeg" if fmt == "JPEG" else "image/png"

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def l2_normalize_rows(matrix: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
    """在 float64 精度下逐行 L2 单位归一化，再安全转换为目标浮点类型（默认 float32）。"""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(dtype)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / max(norm, 1e-12)).astype(dtype)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    normalized = arr / np.clip(norms, 1e-12, None)
    return normalized.astype(dtype)


def cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """使用 float64 逐元素乘加计算已归一化向量之间的余弦相似度（规避 BLAS 浮点告警）。"""
    q64 = np.asarray(query_vec, dtype=np.float64)
    m64 = np.asarray(doc_matrix, dtype=np.float64)
    if m64.ndim == 1:
        return np.asarray([float(np.sum(m64 * q64))], dtype=np.float64)
    return np.sum(m64 * q64, axis=1)


def _join_siliconflow_url(base_url: str, path: str) -> str:
    base = base_url.rstrip("/")
    rel = path.lstrip("/")
    return f"{base}/{rel}"


class SiliconFlowAdapter:
    """硅基流动专属适配器（文本/多模态 Embedding + Reranker，支持同步与异步调用）。"""

    def __init__(
        self,
        config: OmniLoomConfig,
        *,
        sync_transport: SyncHTTPTransport | None = None,
        async_transport: AsyncHTTPTransport | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        budget_guard: BudgetGuard | None = None,
        ledger: UsageLedger | None = None,
        pricing: PricingRegistry | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._config = config
        self._sync_transport = sync_transport
        self._async_transport = async_transport
        self._retry = retry_policy
        self._breaker = circuit_breaker
        self._budget = budget_guard
        self._ledger = ledger
        self._pricing = pricing or DEFAULT_PRICING
        self._clock = clock or DEFAULT_CLOCK

    def _headers(self) -> dict[str, str]:
        self._config.require_siliconflow()
        return {
            "Authorization": f"Bearer {self._config.siliconflow_api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    def _record_usage(
        self,
        *,
        call_type: str,
        model: str,
        prompt_tokens: int = 0,
        embedding_tokens: int = 0,
        image_tokens: int = 0,
        latency_ms: float = 0.0,
        request_id: str | None = None,
    ) -> None:
        bill_tokens = embedding_tokens or prompt_tokens
        cost = self._pricing.estimate_cost(model, prompt_tokens=bill_tokens, completion_tokens=0)
        if self._budget is not None and cost > 0:
            self._budget.record_spend(cost)

        ledgers = []
        if self._ledger is not None:
            ledgers.append(self._ledger)
        scoped = active_ledger_var.get()
        if scoped is not None and scoped is not self._ledger:
            ledgers.append(scoped)

        for target in ledgers:
            target.record(
                call_type=call_type,
                model=model,
                prompt_tokens=prompt_tokens,
                embedding_tokens=embedding_tokens,
                image_tokens=image_tokens,
                cost_usd=cost,
                latency_ms=latency_ms,
                request_id=request_id,
            )

    def _run_sync(self, fn: Callable[[], tuple[dict[str, Any], dict[str, str]]]) -> tuple[dict[str, Any], dict[str, str]]:
        if self._budget is not None:
            self._budget.check_budget()

        def _guarded() -> tuple[dict[str, Any], dict[str, str]]:
            if self._breaker is not None:
                return self._breaker.call(fn)
            return fn()

        if self._retry is not None:
            return self._retry.execute(_guarded)
        return _guarded()

    async def _run_async(self, afn: Callable[[], Any]) -> tuple[dict[str, Any], dict[str, str]]:
        if self._budget is not None:
            self._budget.check_budget()

        async def _guarded() -> tuple[dict[str, Any], dict[str, str]]:
            if self._breaker is not None:
                return await self._breaker.acall(afn)
            return await afn()

        if self._retry is not None:
            return await self._retry.aexecute(_guarded)
        return await _guarded()

    @staticmethod
    def _format_texts_with_instruction(texts: list[str], instruction: str | None) -> list[str]:
        if not instruction or not instruction.strip():
            return texts
        inst = instruction.strip()
        return [f"Instruct: {inst}\nQuery:{t}" for t in texts]

    @staticmethod
    def _parse_embedding_batch(
        body: dict[str, Any],
        expected_count: int,
    ) -> tuple[list[list[float]], int, int]:
        raw_data = body.get("data")
        if not isinstance(raw_data, list) or len(raw_data) != expected_count:
            raise InvalidRequestError(
                f"硅基流动 Embedding 返回向量条数异常：期望 {expected_count} 条，实际 {len(raw_data) if isinstance(raw_data, list) else 0} 条。",
                provider="siliconflow",
            )
        # 严格按 index 排序，彻底杜绝服务端乱序返回导致文本与向量错位
        ordered = sorted(raw_data, key=lambda item: int(item.get("index", 0)))
        vectors = [list(item["embedding"]) for item in ordered]
        usage = body.get("usage") or {}
        total_tok = int(usage.get("total_tokens") or usage.get("prompt_tokens") or 0)
        img_tok = int(usage.get("image_tokens") or 0)
        return vectors, total_tok, img_tok

    # ==================== 1. 文本向量化（同步 / 异步） ====================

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
        """同步批量调用硅基流动文本 Embedding（支持 MRL ``dimensions``、指令前缀、index 保序与 float64 L2 归一化）。"""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self._sync_transport is None:
            raise RuntimeError("SiliconFlowAdapter 未注入同步传输层 SyncHTTPTransport")

        headers = self._headers()
        target_model = model or self._config.embedding_model
        url = _join_siliconflow_url(self._config.siliconflow_base_url, "embeddings")
        formatted = self._format_texts_with_instruction(texts, instruction)
        eff_bs = max(int(batch_size), 1)

        all_vectors: list[list[float]] = []
        for start in range(0, len(formatted), eff_bs):
            batch = formatted[start : start + eff_bs]
            payload: dict[str, Any] = {"model": target_model, "input": batch}
            if dimensions is not None:
                payload["dimensions"] = int(dimensions)

            t0 = self._clock.monotonic()
            body, resp_headers = self._run_sync(
                lambda p=payload: self._sync_transport.request_json(  # type: ignore[union-attr]
                    "POST",
                    url,
                    headers=headers,
                    json_body=p,
                    timeout=self._config.timeout,
                    provider="siliconflow",
                )
            )
            latency_ms = (self._clock.monotonic() - t0) * 1000.0
            vecs, total_tok, _ = self._parse_embedding_batch(body, len(batch))
            all_vectors.extend(vecs)
            self._record_usage(
                call_type="embedding",
                model=str(body.get("model") or target_model),
                embedding_tokens=total_tok,
                latency_ms=latency_ms,
                request_id=extract_request_id(resp_headers),
            )

        matrix = np.asarray(all_vectors, dtype=np.float64)
        return l2_normalize_rows(matrix, dtype=np.float32) if normalize else matrix.astype(np.float32)

    async def aembed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 16,
        dimensions: int | None = None,
        normalize: bool = True,
        model: str | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """异步批量调用硅基流动文本 Embedding。"""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self._async_transport is None:
            raise RuntimeError("SiliconFlowAdapter 未注入异步传输层 AsyncHTTPTransport")

        headers = self._headers()
        target_model = model or self._config.embedding_model
        url = _join_siliconflow_url(self._config.siliconflow_base_url, "embeddings")
        formatted = self._format_texts_with_instruction(texts, instruction)
        eff_bs = max(int(batch_size), 1)

        all_vectors: list[list[float]] = []
        for start in range(0, len(formatted), eff_bs):
            batch = formatted[start : start + eff_bs]
            payload: dict[str, Any] = {"model": target_model, "input": batch}
            if dimensions is not None:
                payload["dimensions"] = int(dimensions)

            t0 = self._clock.monotonic()
            body, resp_headers = await self._run_async(
                lambda p=payload: self._async_transport.arequest_json(  # type: ignore[union-attr]
                    "POST",
                    url,
                    headers=headers,
                    json_body=p,
                    timeout=self._config.timeout,
                    provider="siliconflow",
                )
            )
            latency_ms = (self._clock.monotonic() - t0) * 1000.0
            vecs, total_tok, _ = self._parse_embedding_batch(body, len(batch))
            all_vectors.extend(vecs)
            self._record_usage(
                call_type="embedding",
                model=str(body.get("model") or target_model),
                embedding_tokens=total_tok,
                latency_ms=latency_ms,
                request_id=extract_request_id(resp_headers),
            )

        matrix = np.asarray(all_vectors, dtype=np.float64)
        return l2_normalize_rows(matrix, dtype=np.float32) if normalize else matrix.astype(np.float32)

    # ==================== 2. 文本交叉精排（同步 / 异步） ====================

    @staticmethod
    def _parse_rerank_items(
        body: dict[str, Any],
        documents: list[str],
        *,
        return_documents: bool,
    ) -> list[RerankItem]:
        items: list[RerankItem] = []
        for row in body.get("results") or []:
            idx = int(row["index"])
            score = float(row.get("relevance_score", row.get("score", 0.0)))
            doc_text = ""
            if return_documents:
                doc_obj = row.get("document")
                if isinstance(doc_obj, dict) and "text" in doc_obj:
                    doc_text = str(doc_obj["text"])
                elif isinstance(doc_obj, str):
                    doc_text = doc_obj
                elif 0 <= idx < len(documents):
                    doc_text = documents[idx]
            items.append(RerankItem(index=idx, score=score, document=doc_text))
        items.sort(key=lambda item: -item.score)
        return items

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        model: str | None = None,
        return_documents: bool = True,
        instruction: str | None = None,
    ) -> list[RerankItem]:
        """同步调用硅基流动 ``/v1/rerank`` 对候选文档进行交叉编码精排（支持原生 ``instruction`` 业务规则指令）。"""
        if not documents:
            return []
        if self._sync_transport is None:
            raise RuntimeError("SiliconFlowAdapter 未注入同步传输层 SyncHTTPTransport")

        headers = self._headers()
        target_model = model or self._config.reranker_model
        url = _join_siliconflow_url(self._config.siliconflow_base_url, "rerank")
        payload: dict[str, Any] = {
            "model": target_model,
            "query": query,
            "documents": documents,
            "top_n": min(max(int(top_n), 1), len(documents)),
            "return_documents": False,
        }
        if instruction and instruction.strip():
            payload["instruction"] = instruction.strip()

        t0 = self._clock.monotonic()
        body, resp_headers = self._run_sync(
            lambda: self._sync_transport.request_json(  # type: ignore[union-attr]
                "POST",
                url,
                headers=headers,
                json_body=payload,
                timeout=self._config.timeout,
                provider="siliconflow",
            )
        )
        latency_ms = (self._clock.monotonic() - t0) * 1000.0
        meta_tokens = (body.get("meta") or {}).get("tokens") or {}
        in_tok = int(meta_tokens.get("input_tokens") or 0)
        self._record_usage(
            call_type="rerank",
            model=str(body.get("model") or target_model),
            prompt_tokens=in_tok,
            latency_ms=latency_ms,
            request_id=extract_request_id(resp_headers),
        )
        return self._parse_rerank_items(body, documents, return_documents=return_documents)

    async def arerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int = 5,
        model: str | None = None,
        return_documents: bool = True,
        instruction: str | None = None,
    ) -> list[RerankItem]:
        """异步调用硅基流动 ``/v1/rerank`` 对候选文档执行交叉编码精排（支持原生 ``instruction`` 业务规则指令）。"""
        if not documents:
            return []
        if self._async_transport is None:
            raise RuntimeError("SiliconFlowAdapter 未注入异步传输层 AsyncHTTPTransport")

        headers = self._headers()
        target_model = model or self._config.reranker_model
        url = _join_siliconflow_url(self._config.siliconflow_base_url, "rerank")
        payload: dict[str, Any] = {
            "model": target_model,
            "query": query,
            "documents": documents,
            "top_n": min(max(int(top_n), 1), len(documents)),
            "return_documents": False,
        }
        if instruction and instruction.strip():
            payload["instruction"] = instruction.strip()

        t0 = self._clock.monotonic()
        body, resp_headers = await self._run_async(
            lambda: self._async_transport.arequest_json(  # type: ignore[union-attr]
                "POST",
                url,
                headers=headers,
                json_body=payload,
                timeout=self._config.timeout,
                provider="siliconflow",
            )
        )
        latency_ms = (self._clock.monotonic() - t0) * 1000.0
        meta_tokens = (body.get("meta") or {}).get("tokens") or {}
        in_tok = int(meta_tokens.get("input_tokens") or 0)
        self._record_usage(
            call_type="rerank",
            model=str(body.get("model") or target_model),
            prompt_tokens=in_tok,
            latency_ms=latency_ms,
            request_id=extract_request_id(resp_headers),
        )
        return self._parse_rerank_items(body, documents, return_documents=return_documents)

    # ==================== 3. 多模态 VL 图像/跨模态文本嵌入与视觉精排（含 image_tokens > 0 熔断校验） ====================

    def embed_vl_texts(
        self,
        texts: Sequence[str],
        *,
        model: str = DEFAULT_VL_EMBEDDING_MODEL,
        dimensions: int | None = 512,
        normalize: bool = True,
        instruction: str | None = None,
        max_workers: int = 4,
    ) -> np.ndarray:
        """调用硅基流动多模态 VL 模型（如 ``Qwen/Qwen3-VL-Embedding-8B``）编码文本进入图文共享向量空间。

        生产防坑：采用 ``[{"text": ...}]`` 单元素载荷 + 受控线程并发保序，规避服务端大批量多模态文本请求乱序缺陷。
        """
        if not texts:
            return np.zeros((0, int(dimensions or 0)), dtype=np.float32)
        if self._sync_transport is None:
            raise RuntimeError("SiliconFlowAdapter 未注入同步传输层 SyncHTTPTransport")

        headers = self._headers()
        url = _join_siliconflow_url(self._config.siliconflow_base_url, "embeddings")

        def _encode_one(raw_text: str) -> tuple[list[float], int, float, str | None, str]:
            final_text = f"Instruct: {instruction.strip()}\nQuery: {raw_text}" if (instruction and instruction.strip()) else str(raw_text)
            payload: dict[str, Any] = {
                "model": model,
                "input": [{"text": final_text}],
            }
            if dimensions is not None:
                payload["dimensions"] = int(dimensions)
            t0 = self._clock.monotonic()
            body, resp_headers = self._run_sync(
                lambda p=payload: self._sync_transport.request_json(  # type: ignore[union-attr]
                    "POST",
                    url,
                    headers=headers,
                    json_body=p,
                    timeout=self._config.timeout,
                    provider="siliconflow",
                )
            )
            latency_ms = (self._clock.monotonic() - t0) * 1000.0
            vecs, total_tok, _ = self._parse_embedding_batch(body, 1)
            return vecs[0], total_tok, latency_ms, extract_request_id(resp_headers), str(body.get("model") or model)

        workers = max(1, min(int(max_workers), len(texts)))
        if workers == 1:
            results = [_encode_one(t) for t in texts]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_encode_one, texts))

        all_vectors: list[list[float]] = []
        for vec, total_tok, latency_ms, req_id, actual_model in results:
            all_vectors.append(vec)
            self._record_usage(
                call_type="vl_embedding",
                model=actual_model,
                embedding_tokens=total_tok,
                latency_ms=latency_ms,
                request_id=req_id,
            )

        matrix = np.asarray(all_vectors, dtype=np.float64)
        return l2_normalize_rows(matrix, dtype=np.float32) if normalize else matrix.astype(np.float32)

    def embed_images(
        self,
        images: Sequence[Any],
        *,
        model: str = DEFAULT_VL_EMBEDDING_MODEL,
        dimensions: int | None = None,
        normalize: bool = True,
        batch_size: int = 1,
        max_side: int | None = 1280,
        verify_image_tokens: bool = True,
    ) -> tuple[np.ndarray, list[int]]:
        """调用硅基流动多模态 VL 图像嵌入（如 ``Qwen/Qwen3-VL-Embedding-8B``），内置 ``image_tokens > 0`` 熔断校验。

        生产防坑约定：输入项严格构造为纯 ``{"image": data_uri}``，绝不混写 ``text`` 字段；
        若 ``verify_image_tokens=True`` 且服务端返回的 ``usage.image_tokens <= 0``，立刻抛出 ``InvalidRequestError``。
        """
        if not images:
            return np.zeros((0, 0), dtype=np.float32), []
        if self._sync_transport is None:
            raise RuntimeError("SiliconFlowAdapter 未注入同步传输层 SyncHTTPTransport")

        headers = self._headers()
        url = _join_siliconflow_url(self._config.siliconflow_base_url, "embeddings")
        eff_bs = max(int(batch_size), 1)
        all_vectors: list[list[float]] = []
        image_tokens_per_batch: list[int] = []

        for start in range(0, len(images), eff_bs):
            batch = images[start : start + eff_bs]
            # 生产铁律：纯 {"image": data_uri}，混入 text 会被静默吞图（image_tokens=0）
            input_items = [{"image": encode_image_to_data_uri(im, max_side=max_side)} for im in batch]
            payload: dict[str, Any] = {"model": model, "input": input_items}
            if dimensions is not None:
                payload["dimensions"] = int(dimensions)

            t0 = self._clock.monotonic()
            body, resp_headers = self._run_sync(
                lambda p=payload: self._sync_transport.request_json(  # type: ignore[union-attr]
                    "POST",
                    url,
                    headers=headers,
                    json_body=p,
                    timeout=self._config.timeout,
                    provider="siliconflow",
                )
            )
            latency_ms = (self._clock.monotonic() - t0) * 1000.0
            vecs, total_tok, img_tok = self._parse_embedding_batch(body, len(batch))

            # 视觉熔断校验：严防服务端静默忽略像素导致退化为伪多模态向量
            if verify_image_tokens and img_tok <= 0:
                raise InvalidRequestError(
                    f"硅基流动多模态嵌入熔断触发：检测到 image_tokens={img_tok} <= 0，"
                    f"图像可能未被视觉编码器真实读取（model={model}，usage={body.get('usage')}）。",
                    code="zero_image_tokens",
                    provider="siliconflow",
                    request_id=extract_request_id(resp_headers),
                    details={"usage": body.get("usage"), "model": model},
                )

            all_vectors.extend(vecs)
            image_tokens_per_batch.append(img_tok)
            self._record_usage(
                call_type="vl_embedding",
                model=str(body.get("model") or model),
                embedding_tokens=total_tok,
                image_tokens=img_tok,
                latency_ms=latency_ms,
                request_id=extract_request_id(resp_headers),
            )

        matrix = np.asarray(all_vectors, dtype=np.float64)
        out = l2_normalize_rows(matrix, dtype=np.float32) if normalize else matrix.astype(np.float32)
        return out, image_tokens_per_batch

    def rerank_images(
        self,
        query: str,
        images: Sequence[Any],
        *,
        model: str = DEFAULT_VL_RERANKER_MODEL,
        top_n: int | None = None,
        max_side: int | None = 1280,
        verify_image_tokens: bool = True,
        instruction: str | None = None,
    ) -> list[RerankItem]:
        """调用硅基流动多模态 VL 视觉精排（如 ``Qwen/Qwen3-VL-Reranker-8B``），内置 ``image_tokens > 0`` 熔断校验。"""
        if not images:
            return []
        if self._sync_transport is None:
            raise RuntimeError("SiliconFlowAdapter 未注入同步传输层 SyncHTTPTransport")

        headers = self._headers()
        url = _join_siliconflow_url(self._config.siliconflow_base_url, "rerank")
        doc_items = [{"image": encode_image_to_data_uri(im, max_side=max_side)} for im in images]
        payload: dict[str, Any] = {
            "model": model,
            "query": str(query),
            "documents": doc_items,
            "top_n": min(max(int(top_n or len(images)), 1), len(images)),
        }
        if instruction and instruction.strip():
            payload["instruction"] = instruction.strip()

        t0 = self._clock.monotonic()
        body, resp_headers = self._run_sync(
            lambda: self._sync_transport.request_json(  # type: ignore[union-attr]
                "POST",
                url,
                headers=headers,
                json_body=payload,
                timeout=self._config.timeout,
                provider="siliconflow",
            )
        )
        latency_ms = (self._clock.monotonic() - t0) * 1000.0
        meta_tokens = (body.get("meta") or {}).get("tokens") or {}
        usage = body.get("usage") or {}
        img_tok = int(meta_tokens.get("image_tokens") or usage.get("image_tokens") or 0)
        in_tok = int(meta_tokens.get("input_tokens") or usage.get("prompt_tokens") or 0)

        if verify_image_tokens and img_tok <= 0:
            raise InvalidRequestError(
                f"硅基流动多模态视觉精排熔断触发：检测到 image_tokens={img_tok} <= 0，"
                f"候选原图未被视觉精排器真实读取（model={model}，meta={body.get('meta')}）。",
                code="zero_image_tokens",
                provider="siliconflow",
                request_id=extract_request_id(resp_headers),
                details={"meta": body.get("meta"), "usage": usage, "model": model},
            )

        self._record_usage(
            call_type="vl_rerank",
            model=str(body.get("model") or model),
            prompt_tokens=in_tok,
            image_tokens=img_tok,
            latency_ms=latency_ms,
            request_id=extract_request_id(resp_headers),
        )

        items = [
            RerankItem(
                index=int(row["index"]),
                score=float(row.get("relevance_score", row.get("score", 0.0))),
                document=f"<image:{int(row['index'])}>",
            )
            for row in (body.get("results") or [])
        ]
        items.sort(key=lambda item: -item.score)
        return items
