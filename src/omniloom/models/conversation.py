"""多轮对话管理器（Conversation）：支持系统提示词、滑窗自动截断、空回复防御与历史序列化。

设计要点：
1. 始终将 ``system_prompt`` 钉在对话列表首条，滑窗裁剪时永不丢失系统指令；
2. 同时支持按最大对话轮次（``max_turns``）和按估算 Token 预算（``max_tokens_budget``）
   从最早的历史消息起安全滑窗截断，确保上下文窗口可控且不会把最新一条用户消息裁掉；
3. 空回复防御（对应真实联调中思维链模型被短 ``max_tokens`` 耗尽后正文为空的常见坑）：
   默认不把空白损坏的助手消息写入对话历史（避免后续多轮对话被空 assistant 轮次污染），
   若配置 ``strict_empty_reply=True`` 则直接抛出 ``ModelAPIError`` 提醒调用方增大 ``max_tokens``；
4. 支持 ``send()`` 同步多轮、``stream_send()`` 流式多轮（流结束自动回写助手历史）及 JSON 持久化恢复。
"""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING, Any

from omniloom.contracts import ChatResponse
from omniloom.errors import ModelAPIError
from omniloom.models.pricing import estimate_tokens_approx
from omniloom.models.stream import StreamHandle, StreamOutcome

if TYPE_CHECKING:
    from omniloom.models.client import OmniModelClient


class Conversation:
    """支持自动滑窗截断、空回复防御与序列化的多轮对话管理器。"""

    def __init__(
        self,
        client: OmniModelClient | None = None,
        *,
        system_prompt: str | None = None,
        max_turns: int | None = None,
        max_tokens_budget: int | None = None,
        model: str | None = None,
        strict_empty_reply: bool = False,
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        if max_turns is not None and max_turns < 1:
            raise ValueError("max_turns 必须 >= 1")
        if max_tokens_budget is not None and max_tokens_budget < 16:
            raise ValueError("max_tokens_budget 必须 >= 16")

        self._client = client
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.max_tokens_budget = max_tokens_budget
        self.model = model
        self.strict_empty_reply = strict_empty_reply
        self._history: list[dict[str, Any]] = []
        if history:
            for msg in history:
                role = str(msg.get("role", "")).strip()
                if role == "system" and self.system_prompt is None:
                    self.system_prompt = str(msg.get("content", ""))
                elif role:
                    self._history.append(copy.deepcopy(msg))
            self.trim()

    @property
    def history(self) -> list[dict[str, Any]]:
        """返回不含系统提示词的历史对话消息浅拷贝。"""
        return copy.deepcopy(self._history)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """返回可直接送入 OpenAI 兼容 ``chat`` 接口的完整消息列表（含系统提示词）。"""
        msgs: list[dict[str, Any]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.extend(copy.deepcopy(self._history))
        return msgs

    def __len__(self) -> int:
        return len(self._history)

    def add_message(self, role: str, content: Any) -> None:
        """向历史记录追加一条消息，并按配置自动触发滑窗裁剪。"""
        role_norm = role.strip()
        if role_norm not in ("user", "assistant", "tool", "system"):
            raise ValueError(f"不支持的消息角色：{role!r}")
        if role_norm == "system":
            self.system_prompt = str(content)
            self.trim()
            return
        self._history.append({"role": role_norm, "content": content})
        self.trim()

    def add_user(self, content: Any) -> None:
        """追加一条用户消息。"""
        self.add_message("user", content)

    def add_assistant(self, content: str) -> None:
        """追加一条助手消息（内置空回复防御）。"""
        if not content or not content.strip():
            if self.strict_empty_reply:
                raise ModelAPIError(
                    "模型返回空回复内容（可能是深度思考消耗了全部 max_tokens），已拦截写入对话历史。",
                    code="empty_assistant_reply",
                    retryable=False,
                )
            return
        self.add_message("assistant", content)

    def trim(self) -> int:
        """执行滑窗截断（始终保留 system 提示词与最新一条消息），返回本次被移除的消息数。"""
        removed = 0

        # 1. 按最大轮次截断（1 轮 = user + assistant 2 条；若末尾是刚加入的 user，允许保留 2*max_turns + 1）
        if self.max_turns is not None:
            limit_msgs = self.max_turns * 2 + (1 if self._history and self._history[-1].get("role") == "user" else 0)
            while len(self._history) > limit_msgs and len(self._history) > 1:
                self._history.pop(0)
                removed += 1
                # 若裁剪后队首变成孤立的 assistant 消息，顺带清理保持角色配对整洁
                if len(self._history) > 1 and self._history[0].get("role") == "assistant":
                    self._history.pop(0)
                    removed += 1

        # 2. 按估算 Token 预算截断（至少保留最后一条消息避免发空列表）
        if self.max_tokens_budget is not None:
            while len(self._history) > 1 and estimate_tokens_approx(self.messages) > self.max_tokens_budget:
                self._history.pop(0)
                removed += 1
                if len(self._history) > 1 and self._history[0].get("role") == "assistant":
                    self._history.pop(0)
                    removed += 1

        return removed

    def send(self, user_message: str, **chat_kwargs: Any) -> ChatResponse:
        """发送一条用户消息，自动维护多轮上下文历史并返回 ``ChatResponse``。"""
        if self._client is None:
            raise RuntimeError("Conversation 未绑定 OmniModelClient，无法直接调用 send()。")
        snapshot = copy.deepcopy(self._history)
        self.add_user(user_message)
        try:
            call_kwargs = dict(chat_kwargs)
            if self.model is not None and "model" not in call_kwargs:
                call_kwargs["model"] = self.model
            resp = self._client.chat(self.messages, **call_kwargs)
        except Exception:
            # 本轮请求失败时回滚未得到响应的用户消息，防止历史残留脏数据
            self._history = snapshot
            raise

        if not resp.content or not resp.content.strip():
            if self.strict_empty_reply:
                self._history = snapshot
                raise ModelAPIError(
                    "模型返回空回复（若开启了思考模式请适当增大 max_tokens 或关闭 enable_thinking）。",
                    code="empty_assistant_reply",
                    retryable=False,
                    request_id=resp.request_id,
                )
            # 非严格模式：不把空助手消息塞入历史，同时回滚配对保持对话结构合法
            self._history = snapshot
            return resp

        self.add_assistant(resp.content)
        return resp

    def stream_send(self, user_message: str, **stream_kwargs: Any) -> StreamHandle:
        """以流式方式发送用户消息；流正常结束后自动将完整助手回复写入对话历史。"""
        if self._client is None:
            raise RuntimeError("Conversation 未绑定 OmniModelClient，无法直接调用 stream_send()。")
        snapshot = copy.deepcopy(self._history)
        self.add_user(user_message)

        call_kwargs = dict(stream_kwargs)
        if self.model is not None and "model" not in call_kwargs:
            call_kwargs["model"] = self.model

        try:
            handle = self._client.stream_chat(self.messages, **call_kwargs)
        except Exception:
            self._history = snapshot
            raise

        orig_finalize = handle._on_finalize

        def _wrapped_finalize(outcome: StreamOutcome) -> None:
            if orig_finalize is not None:
                orig_finalize(outcome)
            if outcome.error is not None or not outcome.content.strip():
                self._history = snapshot
            else:
                self.add_assistant(outcome.content)

        handle._on_finalize = _wrapped_finalize
        return handle

    def clear(self, *, keep_system: bool = True) -> None:
        """清空对话历史（默认保留系统提示词）。"""
        self._history.clear()
        if not keep_system:
            self.system_prompt = None

    def fork(self) -> Conversation:
        """深拷贝当前对话上下文以开启独立实验分支。"""
        return Conversation(
            client=self._client,
            system_prompt=self.system_prompt,
            max_turns=self.max_turns,
            max_tokens_budget=self.max_tokens_budget,
            model=self.model,
            strict_empty_reply=self.strict_empty_reply,
            history=copy.deepcopy(self._history),
        )

    def to_dict(self) -> dict[str, Any]:
        """将多轮对话状态导出为可持久化字典。"""
        return {
            "system_prompt": self.system_prompt,
            "max_turns": self.max_turns,
            "max_tokens_budget": self.max_tokens_budget,
            "model": self.model,
            "strict_empty_reply": self.strict_empty_reply,
            "history": copy.deepcopy(self._history),
        }

    def to_json(self) -> str:
        """将多轮对话状态序列化为 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, client: OmniModelClient | None = None) -> Conversation:
        """从字典恢复多轮对话实例。"""
        return cls(
            client=client,
            system_prompt=data.get("system_prompt"),
            max_turns=data.get("max_turns"),
            max_tokens_budget=data.get("max_tokens_budget"),
            model=data.get("model"),
            strict_empty_reply=bool(data.get("strict_empty_reply", False)),
            history=list(data.get("history") or []),
        )

    @classmethod
    def from_json(cls, raw_json: str, *, client: OmniModelClient | None = None) -> Conversation:
        """从 JSON 字符串反序列化恢复多轮对话实例。"""
        return cls.from_dict(json.loads(raw_json), client=client)
