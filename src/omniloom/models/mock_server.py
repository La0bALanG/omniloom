"""内置本地故障注入测试服务器（MockOpenAIServer）。

功能说明：
基于 Python 标准库 ``http.server.ThreadingHTTPServer`` 在本机 ``127.0.0.1:0`` 随机端口启动轻量级
多协议模拟服务，专为零 API 密钥、零成本、毫秒级离线自动化单元测试与 CI 门禁打造。

支持端点：
1. OpenAI 兼容对话/VLM/流式：``POST /v1/chat/completions``（及 ``/chat/completions``）
2. 硅基流动 Embedding / VL Embedding：``POST /v1/embeddings``（及 ``/embeddings``）
3. 硅基流动 Rerank / VL Rerank：``POST /v1/rerank``（及 ``/rerank``）
4. 百度 PaddleOCR 官方异步作业：
   - ``POST /api/v2/ocr/jobs``（支持本地 multipart 与公网 fileUrl，支持队列满 400+10010 故障注入）
   - ``GET /api/v2/ocr/jobs/<job_id>``（支持自定义轮询状态序列：pending -> done / failed / 持续 pending）
   - ``GET /api/v2/ocr/results/<job_id>.jsonl``（返回标准多页版面解析 JSONL）

支持故障注入规则（``MockRule``）：
- HTTP 状态码（401 / 400 / 429 / 500 / 503）、``Retry-After`` 响应头、可控延迟；
- SSE 按字节强行拆包（验证跨包 UTF-8 多字节中文无损解码）与中途断流（验证流式中断结账）；
- 思维链 ``reasoning_content``、Prefix Caching 缓存命中 Token、空回复场景；
- Embedding 乱序 ``index`` 注入、VL ``image_tokens=0`` 静默吞图故障注入。
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class MockRule:
    """单次请求故障注入或自定义响应脚本规则（按 FIFO 队列消费）。"""

    path_contains: str = ""  # 为空表示匹配任意路径
    status_code: int = 200
    retry_after: str | None = None
    delay_s: float = 0.0
    error_body: dict[str, Any] | None = None
    raw_text_body: str | None = None
    content: str | None = None
    reasoning_content: str | None = None
    sse_byte_split: int | None = None  # 若 > 0，把完整 SSE 字节流按每 N 字节拆包发送（专测多字节 UTF-8 拆包）
    drop_stream_after_chunks: int | None = None  # 发送 N 个字节块后直接断流
    include_stream_usage: bool = True
    prompt_tokens: int = 24
    completion_tokens: int = 12
    cache_hit_tokens: int = 0
    shuffle_embedding_indices: bool = False
    image_tokens: int = 256  # VL 嵌入/精排返回的视觉 Token 数（设为 0 可测试熔断校验）
    # PaddleOCR 专用脚本：每次 GET 轮询依次返回的状态序列（如 ["pending", "pending", "done"]）
    ocr_poll_states: list[str] | None = None
    ocr_markdown_pages: list[str] | None = None
    ocr_error_msg: str = "模拟 OCR 引擎内部解析失败"


@dataclass
class RecordedRequest:
    """记录到达 MockOpenAIServer 的每条原始请求，便于单元测试精确断言。"""

    method: str
    path: str
    headers: dict[str, str]
    body_bytes: bytes
    json_body: dict[str, Any] | None = None
    timestamp: float = field(default_factory=time.time)


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class MockOpenAIServer:
    """支持全协议模拟与精细故障注入的本地测试服务器（支持 ``with`` 上下文管理）。"""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self._host = host
        self._port = port
        self._lock = threading.Lock()
        self._rules: deque[MockRule] = deque()
        self._recorded: list[RecordedRequest] = []
        self._seen_system_prompts: set[str] = set()
        self._ocr_jobs: dict[str, dict[str, Any]] = {}
        self._default_reply = "OmniLoom Mock 响应正常。"
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        """返回 OpenAI / SiliconFlow 兼容 Base URL（含 ``/v1``）。"""
        if self._server is None:
            raise RuntimeError("MockOpenAIServer 尚未启动，请先调用 start() 或使用 with 语句。")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    @property
    def root_url(self) -> str:
        """返回服务器根 URL（不含 ``/v1``）。"""
        if self._server is None:
            raise RuntimeError("MockOpenAIServer 尚未启动。")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def ocr_job_url(self) -> str:
        """返回模拟百度 PaddleOCR 异步作业提交地址。"""
        return f"{self.root_url}/api/v2/ocr/jobs"

    @property
    def recorded_requests(self) -> list[RecordedRequest]:
        with self._lock:
            return list(self._recorded)

    def clear_recorded(self) -> None:
        with self._lock:
            self._recorded.clear()

    def enqueue_rule(self, rule: MockRule) -> None:
        """压入一条单次生效的故障注入/响应脚本规则（按匹配路径 FIFO 消费）。"""
        with self._lock:
            self._rules.append(rule)

    def enqueue_rules(self, *rules: MockRule) -> None:
        with self._lock:
            for r in rules:
                self._rules.append(r)

    def clear_rules(self) -> None:
        with self._lock:
            self._rules.clear()

    def _pop_matching_rule(self, path: str) -> MockRule | None:
        with self._lock:
            for idx, rule in enumerate(self._rules):
                if not rule.path_contains or rule.path_contains in path:
                    del self._rules[idx]
                    return rule
        return None

    def _record_request(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        body_bytes: bytes,
        json_body: dict[str, Any] | None,
    ) -> None:
        with self._lock:
            self._recorded.append(
                RecordedRequest(
                    method=method,
                    path=path,
                    headers=headers,
                    body_bytes=body_bytes,
                    json_body=json_body,
                )
            )

    def start(self) -> MockOpenAIServer:
        """在后台守护线程启动本地 HTTP 服务器。"""
        if self._server is not None:
            return self
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # 静默标准库访问日志，保持 pytest 输出整洁
                return

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length > 0 else b""

            def _send_json(
                self,
                status: int,
                obj: dict[str, Any],
                *,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("X-Request-Id", f"mock-{uuid.uuid4().hex[:10]}")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def _send_text(
                self,
                status: int,
                text: str,
                *,
                content_type: str = "text/plain; charset=utf-8",
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                raw = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                body_bytes = self._read_body()
                headers_dict = {k: v for k, v in self.headers.items()}
                json_body: dict[str, Any] | None = None
                content_type = headers_dict.get("Content-Type", "")
                if "application/json" in content_type.lower() and body_bytes:
                    try:
                        parsed = json.loads(body_bytes.decode("utf-8"))
                        if isinstance(parsed, dict):
                            json_body = parsed
                    except Exception:
                        json_body = None

                parent._record_request("POST", self.path, headers_dict, body_bytes, json_body)
                rule = parent._pop_matching_rule(self.path)
                if rule and rule.delay_s > 0:
                    time.sleep(rule.delay_s)

                if rule and rule.status_code >= 400:
                    extra = {"Retry-After": rule.retry_after} if rule.retry_after is not None else None
                    if rule.raw_text_body is not None:
                        self._send_text(rule.status_code, rule.raw_text_body, extra_headers=extra)
                        return
                    err_payload = rule.error_body or {
                        "error": {"message": f"Mock injected HTTP {rule.status_code}", "code": rule.status_code}
                    }
                    self._send_json(rule.status_code, err_payload, extra_headers=extra)
                    return

                if self.path.endswith("/chat/completions"):
                    self._handle_chat(json_body or {}, rule)
                elif self.path.endswith("/embeddings"):
                    self._handle_embeddings(json_body or {}, rule)
                elif self.path.endswith("/rerank"):
                    self._handle_rerank(json_body or {}, rule)
                elif self.path.rstrip("/").endswith("/api/v2/ocr/jobs"):
                    self._handle_ocr_submit(json_body, body_bytes, rule)
                else:
                    self._send_json(404, {"error": {"message": f"Unknown path: {self.path}"}})

            def do_GET(self) -> None:
                headers_dict = {k: v for k, v in self.headers.items()}
                parent._record_request("GET", self.path, headers_dict, b"", None)

                if "/api/v2/ocr/results/" in self.path:
                    job_id = self.path.rsplit("/", 1)[-1].removesuffix(".jsonl")
                    with parent._lock:
                        job = parent._ocr_jobs.get(job_id)
                    if not job:
                        self._send_json(404, {"error": {"message": f"OCR result not found: {job_id}"}})
                        return
                    pages = job.get("pages") or ["# 第 1 页解析结果\n\nOmniLoom PaddleOCR Mock 正文。"]
                    lines = []
                    for page_md in pages:
                        lines.append(
                            json.dumps(
                                {
                                    "result": {
                                        "layoutParsingResults": [
                                            {
                                                "markdown": {"text": page_md, "images": {"fig_0.png": "https://example.com/fig_0.png"}},
                                                "prunedResult": {
                                                    "width": 1240,
                                                    "height": 1754,
                                                    "parsing_res_list": [{"block_label": "text", "block_content": page_md}],
                                                },
                                            }
                                        ]
                                    }
                                },
                                ensure_ascii=False,
                            )
                        )
                    self._send_text(200, "\n".join(lines), content_type="application/x-ndjson; charset=utf-8")
                    return

                if "/api/v2/ocr/jobs/" in self.path:
                    job_id = self.path.rsplit("/", 1)[-1]
                    with parent._lock:
                        job = parent._ocr_jobs.get(job_id)
                        if not job:
                            self._send_json(404, {"error": {"message": f"OCR job not found: {job_id}"}})
                            return
                        states: list[str] = job["states"]
                        state = states.pop(0) if len(states) > 1 else states[0]

                    if state == "done":
                        self._send_json(
                            200,
                            {
                                "code": 0,
                                "data": {
                                    "jobId": job_id,
                                    "state": "done",
                                    "resultUrl": {"jsonUrl": f"{parent.root_url}/api/v2/ocr/results/{job_id}.jsonl"},
                                },
                            },
                        )
                    elif state == "failed":
                        self._send_json(
                            200,
                            {"code": 0, "data": {"jobId": job_id, "state": "failed", "errorMsg": job["error_msg"]}},
                        )
                    else:
                        self._send_json(200, {"code": 0, "data": {"jobId": job_id, "state": state}})
                    return

                self._send_json(200, {"status": "ok", "server": "OmniLoom-MockOpenAIServer"})

            def _handle_chat(self, payload: dict[str, Any], rule: MockRule | None) -> None:
                model = str(payload.get("model") or "mock-gpt")
                messages = payload.get("messages") or []
                is_stream = bool(payload.get("stream", False))

                # 自动模拟 Prefix Caching：相同 system prompt 第二次出现即产生缓存命中
                sys_prompt = ""
                for m in messages:
                    if isinstance(m, dict) and m.get("role") == "system":
                        sys_prompt = str(m.get("content", ""))
                        break
                auto_hit = 0
                if sys_prompt:
                    with parent._lock:
                        if sys_prompt in parent._seen_system_prompts:
                            auto_hit = max(min(len(sys_prompt) // 2, 18), 8)
                        else:
                            parent._seen_system_prompts.add(sys_prompt)

                reply_text = (
                    rule.content
                    if (rule is not None and rule.content is not None)
                    else parent._default_reply
                )
                reasoning_text = rule.reasoning_content if rule is not None else None
                if reasoning_text is None and isinstance(payload.get("thinking"), dict):
                    if payload["thinking"].get("type") == "enabled":
                        reasoning_text = "步骤1：分析用户意图。步骤2：给出简洁准确答复。"

                prompt_tok = rule.prompt_tokens if rule is not None else 24
                comp_tok = rule.completion_tokens if rule is not None else 12
                cache_hit = rule.cache_hit_tokens if (rule is not None and rule.cache_hit_tokens > 0) else auto_hit
                cache_hit = min(cache_hit, prompt_tok)
                cache_miss = max(prompt_tok - cache_hit, 0)

                if not is_stream:
                    msg_obj: dict[str, Any] = {"role": "assistant", "content": reply_text}
                    if reasoning_text is not None:
                        msg_obj["reasoning_content"] = reasoning_text
                    resp_obj = {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": prompt_tok,
                            "completion_tokens": comp_tok,
                            "total_tokens": prompt_tok + comp_tok,
                            "prompt_cache_hit_tokens": cache_hit,
                            "prompt_cache_miss_tokens": cache_miss,
                        },
                    }
                    self._send_json(200, resp_obj)
                    return

                # 构造 SSE 流字节序列
                sse_parts: list[str] = []
                if reasoning_text:
                    sse_parts.append(
                        "data: "
                        + json.dumps(
                            {
                                "id": "chatcmpl-stream",
                                "model": model,
                                "choices": [{"index": 0, "delta": {"reasoning_content": reasoning_text}, "finish_reason": None}],
                            },
                            ensure_ascii=False,
                        )
                        + "\n\n"
                    )
                # 按短片段拆分正文，方便测试多块增量接收与提前 break
                step = max(1, len(reply_text) // 4) if len(reply_text) >= 4 else 1
                for i in range(0, len(reply_text), step):
                    seg = reply_text[i : i + step]
                    sse_parts.append(
                        "data: "
                        + json.dumps(
                            {
                                "id": "chatcmpl-stream",
                                "model": model,
                                "choices": [{"index": 0, "delta": {"content": seg}, "finish_reason": None}],
                            },
                            ensure_ascii=False,
                        )
                        + "\n\n"
                    )
                sse_parts.append(
                    "data: "
                    + json.dumps(
                        {
                            "id": "chatcmpl-stream",
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        },
                        ensure_ascii=False,
                    )
                    + "\n\n"
                )
                if rule is None or rule.include_stream_usage:
                    sse_parts.append(
                        "data: "
                        + json.dumps(
                            {
                                "id": "chatcmpl-stream",
                                "model": model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tok,
                                    "completion_tokens": comp_tok,
                                    "total_tokens": prompt_tok + comp_tok,
                                    "prompt_cache_hit_tokens": cache_hit,
                                    "prompt_cache_miss_tokens": cache_miss,
                                },
                            },
                            ensure_ascii=False,
                        )
                        + "\n\n"
                    )
                sse_parts.append("data: [DONE]\n\n")
                full_sse_bytes = "".join(sse_parts).encode("utf-8")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                split_n = rule.sse_byte_split if (rule and rule.sse_byte_split and rule.sse_byte_split > 0) else 0
                drop_after = rule.drop_stream_after_chunks if rule else None

                if split_n > 0:
                    chunks = [full_sse_bytes[i : i + split_n] for i in range(0, len(full_sse_bytes), split_n)]
                else:
                    chunks = [part.encode("utf-8") for part in sse_parts]

                for idx, chunk in enumerate(chunks):
                    if drop_after is not None and idx >= drop_after:
                        # 模拟上游流中途强制断开连接
                        self.close_connection = True
                        return
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                self.close_connection = True

            def _handle_embeddings(self, payload: dict[str, Any], rule: MockRule | None) -> None:
                model = str(payload.get("model") or "Qwen/Qwen3-Embedding-8B")
                raw_input = payload.get("input") or []
                if isinstance(raw_input, str):
                    items: list[Any] = [raw_input]
                else:
                    items = list(raw_input)
                dim = int(payload.get("dimensions") or 64)

                has_image = any(isinstance(it, dict) and "image" in it for it in items)
                data_list: list[dict[str, Any]] = []
                for idx, item in enumerate(items):
                    seed_str = json.dumps(item, sort_keys=True, ensure_ascii=False)
                    digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
                    # 生成确定性且非单位长度的向量，用于验证客户端 L2 归一化逻辑
                    vec = [float((digest[j % len(digest)] + idx * 7 + j) % 97 + 1) for j in range(dim)]
                    data_list.append({"object": "embedding", "index": idx, "embedding": vec})

                if rule and rule.shuffle_embedding_indices and len(data_list) > 1:
                    data_list.reverse()

                usage: dict[str, Any] = {
                    "prompt_tokens": max(len(items) * 8, 1),
                    "total_tokens": max(len(items) * 8, 1),
                }
                if has_image:
                    usage["image_tokens"] = rule.image_tokens if rule is not None else 256

                self._send_json(200, {"object": "list", "model": model, "data": data_list, "usage": usage})

            def _handle_rerank(self, payload: dict[str, Any], rule: MockRule | None) -> None:
                model = str(payload.get("model") or "Qwen/Qwen3-Reranker-8B")
                query = str(payload.get("query") or "")
                docs = list(payload.get("documents") or [])
                top_n = min(int(payload.get("top_n") or len(docs)), len(docs))
                has_image = any(isinstance(d, dict) and "image" in d for d in docs)

                scored: list[tuple[int, float]] = []
                q_tokens = set(query)
                for idx, doc in enumerate(docs):
                    if isinstance(doc, str):
                        overlap = sum(1 for ch in q_tokens if ch in doc)
                        score = round(min(0.99, 0.2 + overlap / max(len(q_tokens), 1) * 0.75), 4)
                    else:
                        score = round(0.95 - idx * 0.1 / max(math.sqrt(len(docs)), 1.0), 4)
                    scored.append((idx, score))
                scored.sort(key=lambda pair: -pair[1])

                results = [{"index": idx, "relevance_score": sc} for idx, sc in scored[:top_n]]
                meta_tokens: dict[str, int] = {"input_tokens": max(len(docs) * 10, 1)}
                if has_image:
                    meta_tokens["image_tokens"] = rule.image_tokens if rule is not None else 320

                self._send_json(
                    200,
                    {
                        "id": f"rerank-{uuid.uuid4().hex[:8]}",
                        "model": model,
                        "results": results,
                        "meta": {"tokens": meta_tokens},
                    },
                )

            def _handle_ocr_submit(
                self,
                json_body: dict[str, Any] | None,
                body_bytes: bytes,
                rule: MockRule | None,
            ) -> None:
                job_id = f"ocr-{uuid.uuid4().hex[:8]}"
                states = list(rule.ocr_poll_states) if (rule and rule.ocr_poll_states) else ["pending", "done"]
                pages = rule.ocr_markdown_pages if (rule and rule.ocr_markdown_pages) else None
                err_msg = rule.ocr_error_msg if rule else "模拟 OCR 失败"
                model_name = ""
                if json_body and "model" in json_body:
                    model_name = str(json_body["model"])
                elif b"PP-StructureV3" in body_bytes:
                    model_name = "PP-StructureV3"
                else:
                    model_name = "PaddleOCR-VL-1.8"

                with parent._lock:
                    parent._ocr_jobs[job_id] = {
                        "model": model_name,
                        "states": states,
                        "pages": pages,
                        "error_msg": err_msg,
                    }
                self._send_json(200, {"code": 0, "data": {"jobId": job_id}})

        self._server = _ReusableThreadingHTTPServer((self._host, self._port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """优雅关闭测试服务器并释放监听端口。"""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> MockOpenAIServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
