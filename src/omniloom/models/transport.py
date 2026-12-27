"""同步与异步 HTTP 传输层（连接池复用 + 严格 TLS 校验 + 精确异常映射 + 两阶段流式支持）。

设计要点：
1. 同步传输层基于 ``requests.Session`` + ``HTTPAdapter`` 池化复用 TCP/TLS 连接；
2. 异步传输层基于 ``httpx.AsyncClient``，原生支持高并发协程与异步字节流；
3. 严禁禁用 TLS 证书校验（始终保持 ``verify=True``，支持可选 CA 证书路径）；
4. 统一将所有 HTTP 状态码（400/401/403/404/408/422/429/5xx）与底层网络/超时异常
   精确映射为 ``omniloom.errors`` 结构化异常，并解析 429 响应头的 ``Retry-After``；
5. ``stream_bytes`` / ``astream_bytes`` 在阶段一立即完成建连与状态码校验，保证外层可在
   进入流消费前对 429/5xx/超时执行透明重试。
"""

from __future__ import annotations

import email.utils
import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx
import requests
from requests.adapters import HTTPAdapter

from omniloom.errors import (
    AuthenticationError,
    ConnectionAPIError,
    InvalidRequestError,
    ModelAPIError,
    ModelTimeoutError,
    RateLimitError,
    ServerAPIError,
)
from omniloom.models.clock import DEFAULT_CLOCK, Clock


def parse_retry_after(headers: Mapping[str, str] | None, *, clock: Clock | None = None) -> float | None:
    """解析 HTTP 响应头中的 ``Retry-After``（同时支持纯数字秒数与 HTTP-date 格式）。"""
    if not headers:
        return None
    raw_val: str | None = None
    for k, v in headers.items():
        if k.lower() == "retry-after":
            raw_val = str(v).strip()
            break
    if not raw_val:
        return None
    # 1. 纯数字秒数（最常见，如 "1.5" 或 "3"）
    try:
        return max(float(raw_val), 0.0)
    except ValueError:
        pass
    # 2. RFC 7231 / 2822 HTTP-date（如 "Wed, 21 Oct 2026 07:28:00 GMT"）
    try:
        dt = email.utils.parsedate_to_datetime(raw_val)
        now = (clock or DEFAULT_CLOCK).wall_time()
        return max(dt.timestamp() - now, 0.0)
    except Exception:
        return None


def extract_request_id(headers: Mapping[str, str] | None) -> str | None:
    """从响应头中提取常见请求追踪 ID（兼容 x-request-id / request-id / x-ds-trace-id）。"""
    if not headers:
        return None
    target_keys = ("x-request-id", "request-id", "x-ds-trace-id", "x-siliconcloud-trace-id", "x-amzn-requestid")
    lowered = {k.lower(): str(v) for k, v in headers.items()}
    for key in target_keys:
        if key in lowered and lowered[key].strip():
            return lowered[key].strip()
    return None


def _extract_error_message(body_text: str, status_code: int) -> tuple[str, dict[str, Any]]:
    """尽量从服务端 JSON 响应体中提取人类可读错误描述与附加详情。"""
    snippet = (body_text or "").strip()
    if not snippet:
        return f"HTTP {status_code} 空响应错误", {}
    try:
        parsed = json.loads(snippet)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("msg") or snippet[:300])
                return f"HTTP {status_code}: {msg}", {"error_body": err}
            if isinstance(err, str):
                return f"HTTP {status_code}: {err}", {"error_body": parsed}
            if "message" in parsed:
                return f"HTTP {status_code}: {parsed['message']}", {"error_body": parsed}
            if "msg" in parsed:
                return f"HTTP {status_code}: {parsed['msg']}", {"error_body": parsed}
    except Exception:
        pass
    return f"HTTP {status_code}: {snippet[:300]}", {"raw_body_preview": snippet[:300]}


def map_http_status_to_error(
    status_code: int,
    body_text: str,
    headers: Mapping[str, str] | None = None,
    *,
    provider: str | None = None,
    clock: Clock | None = None,
) -> ModelAPIError:
    """将非 2xx HTTP 状态码精确映射为 ``omniloom.errors`` 对应子类异常。"""
    msg, details = _extract_error_message(body_text, status_code)
    req_id = extract_request_id(headers)

    if status_code in (401, 403):
        return AuthenticationError(
            msg,
            status_code=status_code,
            provider=provider,
            request_id=req_id,
            details=details,
        )
    if status_code == 429:
        retry_after = parse_retry_after(headers, clock=clock)
        return RateLimitError(
            msg,
            retry_after=retry_after,
            status_code=429,
            provider=provider,
            request_id=req_id,
            details=details,
        )
    if status_code == 408:
        return ModelTimeoutError(
            msg,
            status_code=408,
            provider=provider,
            request_id=req_id,
            details=details,
        )
    if status_code >= 500:
        return ServerAPIError(
            msg,
            status_code=status_code,
            provider=provider,
            request_id=req_id,
            details=details,
        )
    # 其余 4xx（400 / 404 / 422 等）均视为调用方请求非法，不可重试
    return InvalidRequestError(
        msg,
        status_code=status_code,
        provider=provider,
        request_id=req_id,
        details=details,
    )


def inspect_json_business_error(
    data: Any,
    *,
    headers: Mapping[str, str] | None = None,
    provider: str | None = None,
) -> None:
    """防御部分兼容网关返回 HTTP 200 却把错误塞进 JSON 业务体（如 ``{"error": {...}}``）的陷阱。"""
    if not isinstance(data, dict):
        return
    if "error" not in data:
        return
    # 若同时包含合法业务结果字段则忽略（避免误伤）
    if any(k in data for k in ("choices", "data", "results")):
        return

    err = data["error"]
    code_raw = err.get("code") if isinstance(err, dict) else None
    msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
    req_id = extract_request_id(headers)

    # 若业务错误码是标准 HTTP 状态码（如 429/401/500），复用状态码精确映射
    try:
        numeric_code = int(str(code_raw))
    except (TypeError, ValueError):
        numeric_code = None

    if numeric_code in (400, 401, 403, 404, 408, 422, 429) or (numeric_code is not None and numeric_code >= 500):
        raise map_http_status_to_error(numeric_code, json.dumps(data, ensure_ascii=False), headers, provider=provider)

    raise ModelAPIError(
        f"服务端返回业务错误：{msg}",
        code=str(code_raw or "business_error"),
        status_code=200,
        retryable=False,
        provider=provider,
        request_id=req_id,
        details={"error_body": err},
    )


@dataclass(slots=True)
class RawHTTPResponse:
    """统一 HTTP 响应封装（用于 JSON 或文本接口返回体、状态码与响应头）。"""

    status_code: int
    headers: dict[str, str]
    text: str
    content: bytes
    json_data: Any = None


class SyncHTTPTransport:
    """基于 ``requests.Session`` 连接池的同步 HTTP 传输层（始终开启 TLS 校验）。"""

    def __init__(
        self,
        *,
        connect_timeout: float = 15.0,
        read_timeout: float = 120.0,
        pool_connections: int = 32,
        pool_maxsize: int = 64,
        ca_bundle: str | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        # 始终开启 TLS 校验：未指定私有 CA 证书路径时固定使用 True
        self._verify: bool | str = ca_bundle if ca_bundle else True
        self._clock = clock or DEFAULT_CLOCK
        self._lock = threading.Lock()
        self._closed = False

        self._session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=pool_connections,
            pool_maxsize=pool_maxsize,
            max_retries=0,  # 重试由上层 RetryPolicy 统一接管（含 Retry-After 与重试预算）
        )
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _timeout_tuple(self, timeout: float | tuple[float, float] | None) -> tuple[float, float]:
        if timeout is None:
            return (self.connect_timeout, self.read_timeout)
        if isinstance(timeout, tuple):
            return timeout
        return (min(self.connect_timeout, float(timeout)), float(timeout))

    def request_raw(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
        params: Mapping[str, Any] | None = None,
        timeout: float | tuple[float, float] | None = None,
        provider: str | None = None,
        raise_for_status: bool = True,
    ) -> RawHTTPResponse:
        """发起同步 HTTP 请求并返回 ``RawHTTPResponse``。"""
        if self._closed:
            raise ConnectionAPIError("SyncHTTPTransport 已关闭，无法继续发起请求。", retryable=False, provider=provider)
        try:
            resp = self._session.request(
                method=method.upper(),
                url=url,
                headers=dict(headers) if headers else None,
                json=json_body,
                data=data,
                files=files,
                params=params,
                timeout=self._timeout_tuple(timeout),
                verify=self._verify,
            )
        except requests.exceptions.Timeout as exc:
            raise ModelTimeoutError(
                f"请求超时（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise ConnectionAPIError(
                f"网络连接异常（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc

        resp_headers = dict(resp.headers)
        if raise_for_status and resp.status_code >= 400:
            raise map_http_status_to_error(
                resp.status_code,
                resp.text,
                resp_headers,
                provider=provider,
                clock=self._clock,
            )
        return RawHTTPResponse(
            status_code=resp.status_code,
            headers=resp_headers,
            text=resp.text,
            content=resp.content,
        )

    def request_json(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: Any = None,
        params: Mapping[str, Any] | None = None,
        timeout: float | tuple[float, float] | None = None,
        provider: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """发起同步 HTTP 请求并解析 JSON 响应，自动执行状态码与业务体错误校验。"""
        raw = self.request_raw(
            method,
            url,
            headers=headers,
            json_body=json_body,
            data=data,
            files=files,
            params=params,
            timeout=timeout,
            provider=provider,
            raise_for_status=True,
        )
        try:
            parsed = json.loads(raw.text)
        except json.JSONDecodeError as exc:
            raise ServerAPIError(
                f"服务端返回了非合法 JSON 响应（前 200 字符：{raw.text[:200]!r}）",
                status_code=raw.status_code,
                provider=provider,
                request_id=extract_request_id(raw.headers),
                cause=exc,
            ) from exc
        inspect_json_business_error(parsed, headers=raw.headers, provider=provider)
        if not isinstance(parsed, dict):
            raise ServerAPIError(
                f"期望服务端返回 JSON 对象，实际得到：{type(parsed).__name__}",
                status_code=raw.status_code,
                provider=provider,
                request_id=extract_request_id(raw.headers),
            )
        return parsed, raw.headers

    def stream_bytes(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float | tuple[float, float] | None = None,
        provider: str | None = None,
        chunk_size: int = 1024,
    ) -> tuple[Iterator[bytes], Callable[[], None], dict[str, str]]:
        """流式阶段一：立刻建立 HTTP 连接并验证状态码，返回 ``(字节迭代器, 关闭回调, 响应头)``。

        若上游在建连阶段返回 429/5xx/超时，立刻关闭连接并抛出对应可重试异常，
        保证外层 ``RetryPolicy`` 能够透明重试而不会漏掉生成器异常。
        """
        if self._closed:
            raise ConnectionAPIError("SyncHTTPTransport 已关闭，无法发起流式请求。", retryable=False, provider=provider)
        try:
            resp = self._session.request(
                method=method.upper(),
                url=url,
                headers=dict(headers) if headers else None,
                json=json_body,
                timeout=self._timeout_tuple(timeout),
                verify=self._verify,
                stream=True,
            )
        except requests.exceptions.Timeout as exc:
            raise ModelTimeoutError(
                f"流式建连超时（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise ConnectionAPIError(
                f"流式建连网络异常（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc

        resp_headers = dict(resp.headers)
        if resp.status_code >= 400:
            body_text = ""
            try:
                body_text = resp.text
            finally:
                resp.close()
            raise map_http_status_to_error(
                resp.status_code,
                body_text,
                resp_headers,
                provider=provider,
                clock=self._clock,
            )

        def _iter_chunks() -> Iterator[bytes]:
            try:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        yield chunk
            except requests.exceptions.Timeout as exc:
                raise ModelTimeoutError(f"流式读取超时：{exc}", provider=provider, cause=exc) from exc
            except requests.exceptions.RequestException as exc:
                raise ConnectionAPIError(f"流式读取中断：{exc}", provider=provider, cause=exc) from exc
            finally:
                resp.close()

        return _iter_chunks(), resp.close, resp_headers

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._session.close()

    def __enter__(self) -> SyncHTTPTransport:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class AsyncHTTPTransport:
    """基于 ``httpx.AsyncClient`` 连接池的异步 HTTP 传输层（始终开启 TLS 校验）。"""

    def __init__(
        self,
        *,
        connect_timeout: float = 15.0,
        read_timeout: float = 120.0,
        max_connections: int = 64,
        max_keepalive_connections: int = 32,
        ca_bundle: str | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.connect_timeout = float(connect_timeout)
        self.read_timeout = float(read_timeout)
        self._verify: bool | str = ca_bundle if ca_bundle else True
        self._clock = clock or DEFAULT_CLOCK
        self._closed = False
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=self.connect_timeout,
                read=self.read_timeout,
                write=self.read_timeout,
                pool=self.connect_timeout,
            ),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
            ),
            verify=self._verify,
            follow_redirects=True,
        )

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _httpx_timeout(self, timeout: float | None) -> httpx.Timeout | None:
        if timeout is None:
            return None
        t = float(timeout)
        return httpx.Timeout(connect=min(self.connect_timeout, t), read=t, write=t, pool=min(self.connect_timeout, t))

    async def arequest_json(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float | None = None,
        provider: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """发起异步 HTTP 请求并解析 JSON 响应。"""
        if self._closed:
            raise ConnectionAPIError("AsyncHTTPTransport 已关闭，无法继续发起请求。", retryable=False, provider=provider)
        try:
            resp = await self._client.request(
                method=method.upper(),
                url=url,
                headers=dict(headers) if headers else None,
                json=json_body,
                timeout=self._httpx_timeout(timeout),
            )
        except httpx.TimeoutException as exc:
            raise ModelTimeoutError(
                f"异步请求超时（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc
        except httpx.HTTPError as exc:
            raise ConnectionAPIError(
                f"异步网络连接异常（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc

        resp_headers = dict(resp.headers)
        if resp.status_code >= 400:
            raise map_http_status_to_error(
                resp.status_code,
                resp.text,
                resp_headers,
                provider=provider,
                clock=self._clock,
            )
        try:
            parsed = resp.json()
        except Exception as exc:
            raise ServerAPIError(
                f"服务端返回非合法 JSON 响应（前 200 字符：{resp.text[:200]!r}）",
                status_code=resp.status_code,
                provider=provider,
                request_id=extract_request_id(resp_headers),
                cause=exc,
            ) from exc
        inspect_json_business_error(parsed, headers=resp_headers, provider=provider)
        if not isinstance(parsed, dict):
            raise ServerAPIError(
                f"期望服务端返回 JSON 对象，实际得到：{type(parsed).__name__}",
                status_code=resp.status_code,
                provider=provider,
                request_id=extract_request_id(resp_headers),
            )
        return parsed, resp_headers

    async def astream_bytes(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float | None = None,
        provider: str | None = None,
    ) -> tuple[AsyncIterator[bytes], Callable[[], Any], dict[str, str]]:
        """异步流式阶段一：完成建连与 HTTP 状态码校验，返回 ``(异步字节迭代器, 异步关闭回调, 响应头)``。"""
        if self._closed:
            raise ConnectionAPIError("AsyncHTTPTransport 已关闭，无法发起流式请求。", retryable=False, provider=provider)
        req = self._client.build_request(
            method=method.upper(),
            url=url,
            headers=dict(headers) if headers else None,
            json=json_body,
            timeout=self._httpx_timeout(timeout),
        )
        try:
            resp = await self._client.send(req, stream=True)
        except httpx.TimeoutException as exc:
            raise ModelTimeoutError(
                f"异步流式建连超时（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc
        except httpx.HTTPError as exc:
            raise ConnectionAPIError(
                f"异步流式建连异常（{method.upper()} {url}）：{exc}",
                provider=provider,
                cause=exc,
            ) from exc

        resp_headers = dict(resp.headers)
        if resp.status_code >= 400:
            body_bytes = await resp.aread()
            await resp.aclose()
            raise map_http_status_to_error(
                resp.status_code,
                body_bytes.decode("utf-8", errors="replace"),
                resp_headers,
                provider=provider,
                clock=self._clock,
            )

        async def _aiter_chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        yield chunk
            except httpx.TimeoutException as exc:
                raise ModelTimeoutError(f"异步流式读取超时：{exc}", provider=provider, cause=exc) from exc
            except httpx.HTTPError as exc:
                raise ConnectionAPIError(f"异步流式读取中断：{exc}", provider=provider, cause=exc) from exc
            finally:
                await resp.aclose()

        return _aiter_chunks(), resp.aclose, resp_headers

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.aclose()

    async def __aenter__(self) -> AsyncHTTPTransport:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
