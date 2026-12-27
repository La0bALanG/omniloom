"""bytes 级增量 UTF-8 安全 SSE（Server-Sent Events）解析器。

核心防坑（对应生产流式高频故障）：
1. TCP 网络分片可能在任意字节边界切开一个多字节 UTF-8 中文字符（如 3 字节汉字被切成 1+2 字节），
   若直接对单个 chunk 调用 ``chunk.decode("utf-8")`` 将抛出 ``UnicodeDecodeError`` 或产生乱码；
2. 一个 SSE ``data: {...}\\n\\n`` 事件也可能跨越多个 TCP 包，或一个 TCP 包内粘连多个事件。

本模块采用 ``codecs.getincrementaldecoder("utf-8")`` 增量解码器 + 行缓冲状态机，
保证任意字节切分（哪怕每次只喂 1 字节）均能 100% 无损还原每个完整 SSE 事件。
"""

from __future__ import annotations

import codecs
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from dataclasses import dataclass


@dataclass(slots=True)
class SSEEvent:
    """单条解析完成的 SSE 事件。"""

    event: str = "message"  # 事件类型名（默认 message）
    data: str = ""  # 事件负载（多行 data 字段按规范以 \n 拼接）
    id: str | None = None  # 可选事件 ID
    retry: int | None = None  # 可选重连建议毫秒数


class IncrementalSSEParser:
    """bytes 级增量 SSE 流解析器（支持任意跨包 UTF-8 拆分与粘包）。"""

    def __init__(self, *, errors: str = "replace") -> None:
        # 增量 UTF-8 解码器：自动暂存末尾尚未收齐的多字节序列，等待下一个 chunk 拼齐再解码
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors=errors)
        self._text_buf: str = ""
        self._pending_cr: bool = False  # 处理 \r\n 恰好被拆在两个 chunk 边界的情况
        self._event_name: str | None = None
        self._data_lines: list[str] = []
        self._event_id: str | None = None
        self._retry: int | None = None

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        """喂入一段原始网络字节流，返回目前已完整收齐的全部 SSE 事件。"""
        if not chunk:
            return []
        decoded = self._decoder.decode(chunk, final=False)
        if not decoded:
            return []
        return self._consume_text(decoded)

    def finish(self) -> list[SSEEvent]:
        """通知底层流已结束（EOF），冲刷残留字节与最后一条未带尾空行的事件。"""
        events: list[SSEEvent] = []
        tail = self._decoder.decode(b"", final=True)
        if tail:
            events.extend(self._consume_text(tail))
        if self._pending_cr:
            self._pending_cr = False
            events.extend(self._process_line(self._text_buf))
            self._text_buf = ""
        elif self._text_buf:
            # 兼容流结尾未补最后一个 \n 的情况
            events.extend(self._process_line(self._text_buf))
            self._text_buf = ""
        flushed = self._dispatch_event()
        if flushed is not None:
            events.append(flushed)
        return events

    def _consume_text(self, text: str) -> list[SSEEvent]:
        """按 WHATWG SSE 规范安全切分行（兼容 \\r\\n、\\n、\\r 及跨包 \\r|\\n）。"""
        events: list[SSEEvent] = []
        if self._pending_cr:
            self._pending_cr = False
            # 上一 chunk 末尾是 \r，如果本次开头是 \n 则合并为同一换行，否则先结算上一行
            if text.startswith("\n"):
                events.extend(self._process_line(self._text_buf))
                self._text_buf = ""
                text = text[1:]
            else:
                events.extend(self._process_line(self._text_buf))
                self._text_buf = ""

        if not text:
            return events

        # 若末尾是孤立的 \r，先暂存待下一个 chunk 确认是否紧跟 \n
        if text.endswith("\r"):
            self._pending_cr = True
            text = text[:-1]

        combined = self._text_buf + text
        # 统一将 \r\n 和孤立 \r 规范化为 \n
        normalized = combined.replace("\r\n", "\n").replace("\r", "\n")
        if "\n" not in normalized:
            self._text_buf = normalized
            return events

        lines = normalized.split("\n")
        self._text_buf = lines.pop()  # 最后一段是不完整行，保留在缓冲中
        for line in lines:
            events.extend(self._process_line(line))
        return events

    def _process_line(self, line: str) -> list[SSEEvent]:
        """处理单行 SSE 字段或空行事件派发。"""
        if line == "":
            ev = self._dispatch_event()
            return [ev] if ev is not None else []

        # 以冒号开头为注释/心跳行，按规范直接忽略
        if line.startswith(":"):
            return []

        if ":" in line:
            field_name, raw_value = line.split(":", 1)
            # 按 SSE 规范，仅去除冒号后的单个前导空格
            value = raw_value[1:] if raw_value.startswith(" ") else raw_value
        else:
            field_name, value = line, ""

        if field_name == "data":
            self._data_lines.append(value)
        elif field_name == "event":
            self._event_name = value
        elif field_name == "id":
            if "\x00" not in value:
                self._event_id = value
        elif field_name == "retry":
            if value.isdigit():
                self._retry = int(value)
        return []

    def _dispatch_event(self) -> SSEEvent | None:
        """若当前缓存有 data 内容，构造并重置事件状态。"""
        if not self._data_lines:
            # 空事件只重置临时字段名，不派发空消息
            self._event_name = None
            return None
        ev = SSEEvent(
            event=self._event_name or "message",
            data="\n".join(self._data_lines),
            id=self._event_id,
            retry=self._retry,
        )
        self._event_name = None
        self._data_lines = []
        self._retry = None
        return ev


def iter_sse_events(byte_chunks: Iterable[bytes]) -> Iterator[SSEEvent]:
    """同步迭代原始字节分片并逐条产出完整 SSE 事件。"""
    parser = IncrementalSSEParser()
    for chunk in byte_chunks:
        yield from parser.feed(chunk)
    yield from parser.finish()


async def aiter_sse_events(byte_chunks: AsyncIterable[bytes]) -> AsyncIterator[SSEEvent]:
    """异步迭代原始字节分片并逐条产出完整 SSE 事件。"""
    parser = IncrementalSSEParser()
    async for chunk in byte_chunks:
        for ev in parser.feed(chunk):
            yield ev
    for ev in parser.finish():
        yield ev
