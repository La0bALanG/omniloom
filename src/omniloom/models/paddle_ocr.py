"""百度 PaddleOCR 官方异步作业 API 专属适配器。

核心能力：
1. 完整对接百度 AI Studio PaddleOCR 官方异步解析接口（默认 ``https://paddleocr.aistudio-app.com/api/v2/ocr/jobs``），
   严格遵循官方小写 ``Authorization: bearer <token>`` 鉴权头约定；
2. 同时兼容本地文件（PDF / 图片 multipart 上传）与公网 HTTP(S) URL 提交；
3. 内置高峰期自动平滑降级机制：
   - 当主模型（默认 ``PaddleOCR-VL-1.8``）提交遭遇队列满（HTTP 400 + code ``10010``），或
   - 作业持续处于 ``pending`` 排队状态超过 ``pending_fallback_s`` 时，
   自动无缝降级至备选版面解析模型（默认 ``PP-StructureV3``）并在 ``OCRResult.fallback_triggered`` 中标记；
4. 自动拉取并解析官方 JSONL 结果，提取逐页 Markdown、图片 URL 映射、版面块坐标与页尺寸，
   封装为统一的 ``omniloom.contracts.OCRResult``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omniloom.config import OmniLoomConfig
from omniloom.contracts import OCRResult
from omniloom.errors import OCRJobError
from omniloom.models.clock import DEFAULT_CLOCK, Clock
from omniloom.models.middleware import UsageLedger, active_ledger_var
from omniloom.models.transport import SyncHTTPTransport, map_http_status_to_error

DEFAULT_OPTIONAL_PAYLOAD: dict[str, Any] = {
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "useChartRecognition": False,
}


class PaddleOCRAdapter:
    """百度 PaddleOCR 官方异步作业适配器（全流程基于可注入 Clock，支持队列满/长排队自动降级）。"""

    def __init__(
        self,
        config: OmniLoomConfig,
        *,
        transport: SyncHTTPTransport,
        ledger: UsageLedger | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._config = config
        self._transport = transport
        self._ledger = ledger
        self._clock = clock or DEFAULT_CLOCK

    def parse(
        self,
        file_path_or_url: str | Path,
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        output_dir: str | Path | None = None,
        poll_interval_s: float = 3.0,
        pending_fallback_s: float = 25.0,
        max_wait_s: float = 180.0,
        optional_payload: dict[str, Any] | None = None,
    ) -> OCRResult:
        """提交并轮询百度 PaddleOCR 异步解析作业，返回结构化 ``OCRResult``。"""
        self._config.require_paddle_ocr()
        token = self._config.paddle_ocr_token.get_secret_value()
        job_url = self._config.paddle_ocr_job_url.rstrip("/")

        source_str = str(file_path_or_url).strip()
        is_remote_url = source_str.startswith(("http://", "https://"))
        local_path: Path | None = None
        if not is_remote_url:
            local_path = Path(source_str)
            if not local_path.is_file():
                raise FileNotFoundError(f"待 OCR 解析的本地文件不存在：{local_path}")

        primary_model = (model or self._config.paddle_ocr_vl_model).strip()
        auto_fallback = fallback_model
        if auto_fallback is None and primary_model != self._config.paddle_structure_model:
            auto_fallback = self._config.paddle_structure_model

        candidate_models = [primary_model]
        if auto_fallback and auto_fallback not in candidate_models:
            candidate_models.append(auto_fallback)

        # 按百度 PaddleOCR 官方网关协议使用小写 bearer 前缀
        auth_headers = {"Authorization": f"bearer {token}"}
        opt_payload = dict(DEFAULT_OPTIONAL_PAYLOAD)
        if optional_payload:
            opt_payload.update(optional_payload)

        t0 = self._clock.monotonic()
        jsonl_url = ""
        final_model = primary_model
        job_id = ""
        fallback_triggered = False

        for idx, cand_model in enumerate(candidate_models):
            has_next = idx < len(candidate_models) - 1
            final_model = cand_model

            # 阶段 1：提交异步解析作业（兼容队列满 code=10010 重试与降级）
            submit_resp = None
            for _attempt in range(2):
                if is_remote_url:
                    submit_resp = self._transport.request_raw(
                        "POST",
                        job_url,
                        headers={**auth_headers, "Content-Type": "application/json"},
                        json_body={
                            "fileUrl": source_str,
                            "model": cand_model,
                            "optionalPayload": opt_payload,
                        },
                        timeout=self._config.timeout,
                        provider="paddleocr",
                        raise_for_status=False,
                    )
                else:
                    assert local_path is not None
                    with local_path.open("rb") as fh:
                        submit_resp = self._transport.request_raw(
                            "POST",
                            job_url,
                            headers=auth_headers,
                            data={
                                "model": cand_model,
                                "optionalPayload": json.dumps(opt_payload, ensure_ascii=False),
                            },
                            files={"file": (local_path.name, fh)},
                            timeout=self._config.timeout,
                            provider="paddleocr",
                            raise_for_status=False,
                        )

                if submit_resp.status_code == 200:
                    break
                # 百度平台高峰期常见返回：HTTP 400 + code=10010 表示当前模型队列已满
                if submit_resp.status_code == 400 and "10010" in submit_resp.text:
                    self._clock.sleep(2.0)
                    continue
                raise map_http_status_to_error(
                    submit_resp.status_code,
                    submit_resp.text,
                    submit_resp.headers,
                    provider="paddleocr",
                    clock=self._clock,
                )

            if submit_resp is None or submit_resp.status_code != 200:
                if has_next:
                    fallback_triggered = True
                    continue
                err_text = submit_resp.text if submit_resp is not None else "提交无响应"
                raise OCRJobError(
                    f"PaddleOCR 作业提交失败（模型={cand_model}，队列持续拥堵或返回异常）：{err_text[:300]}",
                    status_code=submit_resp.status_code if submit_resp is not None else None,
                    retryable=True,
                )

            try:
                submit_json = json.loads(submit_resp.text)
                job_id = str(submit_json["data"]["jobId"])
            except Exception as exc:
                raise OCRJobError(
                    f"PaddleOCR 作业提交响应缺少 data.jobId：{submit_resp.text[:300]}",
                    cause=exc,
                ) from exc

            # 阶段 2：轮询作业状态（长排队超时自动触发平滑降级）
            submit_ts = self._clock.monotonic()
            deadline = submit_ts + max(float(max_wait_s), 1.0)
            need_fallback = False

            while self._clock.monotonic() <= deadline:
                poll_json, _ = self._transport.request_json(
                    "GET",
                    f"{job_url}/{job_id}",
                    headers=auth_headers,
                    timeout=self._config.timeout,
                    provider="paddleocr",
                )
                job_data = poll_json.get("data") or {}
                state = str(job_data.get("state") or "").lower()

                if state == "done":
                    result_url_obj = job_data.get("resultUrl") or {}
                    jsonl_url = str(result_url_obj.get("jsonUrl") or "")
                    if not jsonl_url:
                        raise OCRJobError(
                            f"PaddleOCR 作业已完成但未返回 resultUrl.jsonUrl（job_id={job_id}）",
                            job_id=job_id,
                        )
                    break

                if state == "failed":
                    err_msg = job_data.get("errorMsg") or job_data.get("message") or "未知解析失败"
                    raise OCRJobError(
                        f"PaddleOCR 作业执行失败（job_id={job_id}，model={cand_model}）：{err_msg}",
                        job_id=job_id,
                        retryable=False,
                    )

                elapsed_since_submit = self._clock.monotonic() - submit_ts
                if state == "pending" and has_next and elapsed_since_submit >= float(pending_fallback_s):
                    need_fallback = True
                    fallback_triggered = True
                    break

                self._clock.sleep(max(float(poll_interval_s), 0.05))

            if jsonl_url:
                break
            if need_fallback:
                continue
            raise OCRJobError(
                f"PaddleOCR 作业轮询超过 {max_wait_s}s 仍未完成（job_id={job_id}，model={cand_model}）",
                job_id=job_id,
                retryable=True,
            )

        # 阶段 3：下载并解析官方 JSONL 结果文件
        jsonl_raw = self._transport.request_raw(
            "GET",
            jsonl_url,
            timeout=self._config.timeout,
            provider="paddleocr",
            raise_for_status=True,
        )
        pages, pages_markdown, pages_images, pages_blocks, pages_sizes = self._parse_jsonl(
            jsonl_raw.text,
            output_dir=output_dir,
        )

        elapsed_ms = round((self._clock.monotonic() - t0) * 1000.0, 1)
        self._record_ledger(model=final_model, latency_ms=elapsed_ms, job_id=job_id)

        return OCRResult(
            model=final_model,
            full_markdown="\n\n---\n\n".join(pages_markdown),
            pages=pages,
            job_id=job_id,
            elapsed_ms=elapsed_ms,
            fallback_triggered=bool(fallback_triggered and final_model != primary_model),
            raw_jsonl_url=jsonl_url,
            meta={
                "primary_model": primary_model,
                "page_count": len(pages_markdown),
                "latency_ms": elapsed_ms,
                "pages_markdown": pages_markdown,
                "pages_images": pages_images,
                "pages_blocks": pages_blocks,
                "pages_sizes": pages_sizes,
            },
        )

    @staticmethod
    def _parse_jsonl(
        jsonl_text: str,
        *,
        output_dir: str | Path | None = None,
    ) -> tuple[
        list[dict[str, Any]],
        list[str],
        list[dict[str, str]],
        list[list[dict[str, Any]]],
        list[tuple[int, int]],
    ]:
        pages: list[dict[str, Any]] = []
        pages_markdown: list[str] = []
        pages_images: list[dict[str, str]] = []
        pages_blocks: list[list[dict[str, Any]]] = []
        pages_sizes: list[tuple[int, int]] = []

        save_root = Path(output_dir) if output_dir else None
        if save_root is not None:
            save_root.mkdir(parents=True, exist_ok=True)

        page_idx = 0
        for raw_line in jsonl_text.strip().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parsed_line = json.loads(line)
            result_obj = parsed_line.get("result") or {}
            for page_res in result_obj.get("layoutParsingResults") or []:
                md_obj = page_res.get("markdown") or {}
                md_text = str(md_obj.get("text") or "")
                images_map = dict(md_obj.get("images") or {})
                pruned = page_res.get("prunedResult") or {}
                blocks = list(pruned.get("parsing_res_list") or [])
                size = (int(pruned.get("width") or 0), int(pruned.get("height") or 0))

                pages_markdown.append(md_text)
                pages_images.append(images_map)
                pages_blocks.append(blocks)
                pages_sizes.append(size)
                pages.append(
                    {
                        "page_index": page_idx,
                        "markdown": md_text,
                        "images": images_map,
                        "blocks": blocks,
                        "width": size[0],
                        "height": size[1],
                    }
                )
                if save_root is not None:
                    (save_root / f"page_{page_idx}.md").write_text(md_text, encoding="utf-8")
                page_idx += 1

        return pages, pages_markdown, pages_images, pages_blocks, pages_sizes

    def _record_ledger(self, *, model: str, latency_ms: float, job_id: str) -> None:
        ledgers = []
        if self._ledger is not None:
            ledgers.append(self._ledger)
        scoped = active_ledger_var.get()
        if scoped is not None and scoped is not self._ledger:
            ledgers.append(scoped)
        for target in ledgers:
            target.record(
                call_type="ocr",
                model=model,
                latency_ms=latency_ms,
                request_id=job_id,
            )
