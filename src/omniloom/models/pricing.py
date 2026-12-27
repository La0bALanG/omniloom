"""模型单价表与高精度成本估算模块（支持 Prefix Caching 缓存命中折价）。

核心能力：
1. 内置常见 DeepSeek、OpenAI、Qwen 及硅基流动 Embedding/Reranker 公开参考单价（USD / 1M Tokens）；
2. 使用 ``Decimal`` 完成成本结算，避免长周期累计计费中的二进制浮点精度漂移；
3. 支持 ``PricingRegistry`` 动态覆盖或注册私有中转站/自建模型单价；
4. 提供离线安全的 Token 估算器，用于请求前 TPM 预扣、预算预检与流式提前中断兜底结账。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

_ONE_MILLION = Decimal("1000000")
_COST_QUANT = Decimal("0.00000001")


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """单个模型的每百万 Token 计费单价（美元）。"""

    input_per_1m: float  # 未命中缓存的输入单价（USD / 1M tokens）
    output_per_1m: float  # 生成输出单价（USD / 1M tokens）
    cached_input_per_1m: float | None = None  # 命中前缀缓存的输入单价（None 表示无折价，按原输入价计费）

    def effective_cached_input_per_1m(self) -> float:
        """返回生效的缓存命中输入单价。"""
        return self.input_per_1m if self.cached_input_per_1m is None else self.cached_input_per_1m


# 常见 OpenAI / DeepSeek / Qwen / SiliconFlow 参考公开单价表（键统一小写）
DEFAULT_PRICING_TABLE: dict[str, ModelPrice] = {
    # DeepSeek 系列（支持 Prompt Prefix Caching 折价）
    "deepseek-chat": ModelPrice(input_per_1m=0.27, output_per_1m=1.10, cached_input_per_1m=0.07),
    "deepseek-v3": ModelPrice(input_per_1m=0.27, output_per_1m=1.10, cached_input_per_1m=0.07),
    "deepseek-v4-pro": ModelPrice(input_per_1m=0.28, output_per_1m=1.12, cached_input_per_1m=0.07),
    "deepseek-flash": ModelPrice(input_per_1m=0.14, output_per_1m=0.56, cached_input_per_1m=0.035),
    "deepseek-reasoner": ModelPrice(input_per_1m=0.55, output_per_1m=2.19, cached_input_per_1m=0.14),
    "deepseek-r1": ModelPrice(input_per_1m=0.55, output_per_1m=2.19, cached_input_per_1m=0.14),
    # OpenAI 系列
    "gpt-4o": ModelPrice(input_per_1m=2.50, output_per_1m=10.00, cached_input_per_1m=1.25),
    "gpt-4o-mini": ModelPrice(input_per_1m=0.15, output_per_1m=0.60, cached_input_per_1m=0.075),
    "gpt-4.1": ModelPrice(input_per_1m=2.00, output_per_1m=8.00, cached_input_per_1m=0.50),
    "gpt-4.1-mini": ModelPrice(input_per_1m=0.40, output_per_1m=1.60, cached_input_per_1m=0.10),
    "gpt-4.1-nano": ModelPrice(input_per_1m=0.10, output_per_1m=0.40, cached_input_per_1m=0.025),
    "o3-mini": ModelPrice(input_per_1m=1.10, output_per_1m=4.40, cached_input_per_1m=0.55),
    "o4-mini": ModelPrice(input_per_1m=1.10, output_per_1m=4.40, cached_input_per_1m=0.275),
    # Qwen 通义千问系列
    "qwen-max": ModelPrice(input_per_1m=1.60, output_per_1m=6.40, cached_input_per_1m=0.40),
    "qwen-plus": ModelPrice(input_per_1m=0.40, output_per_1m=1.20, cached_input_per_1m=0.10),
    "qwen-turbo": ModelPrice(input_per_1m=0.05, output_per_1m=0.20, cached_input_per_1m=0.02),
    "qwen2.5-72b-instruct": ModelPrice(input_per_1m=0.35, output_per_1m=0.40, cached_input_per_1m=0.10),
    # 硅基流动 Embedding / Reranker / VL 系列
    "qwen/qwen3-embedding-8b": ModelPrice(input_per_1m=0.04, output_per_1m=0.0),
    "qwen/qwen3-embedding-4b": ModelPrice(input_per_1m=0.02, output_per_1m=0.0),
    "qwen/qwen3-reranker-8b": ModelPrice(input_per_1m=0.04, output_per_1m=0.0),
    "qwen/qwen3-vl-embedding-8b": ModelPrice(input_per_1m=0.06, output_per_1m=0.0),
    "qwen/qwen3-vl-reranker-8b": ModelPrice(input_per_1m=0.06, output_per_1m=0.0),
    "baai/bge-m3": ModelPrice(input_per_1m=0.01, output_per_1m=0.0),
}


class PricingRegistry:
    """线程安全的模型单价注册与高精度计费估算器。"""

    def __init__(self, initial: dict[str, ModelPrice] | None = None) -> None:
        self._lock = threading.RLock()
        self._table: dict[str, ModelPrice] = dict(DEFAULT_PRICING_TABLE)
        if initial:
            for k, v in initial.items():
                self._table[k.strip().lower()] = v

    def register(self, model: str, price: ModelPrice) -> None:
        """注册或覆盖指定模型的单价（大小写不敏感）。"""
        key = model.strip().lower()
        if not key:
            raise ValueError("模型名称不能为空")
        with self._lock:
            self._table[key] = price

    def lookup(self, model: str) -> ModelPrice | None:
        """按精确名 -> 去除斜杠组织前缀 -> 最长前缀的顺序查找模型单价。"""
        if not model:
            return None
        norm = model.strip().lower()
        with self._lock:
            if norm in self._table:
                return self._table[norm]
            # 去除中转站常见组织前缀（如 openai/gpt-4o-mini -> gpt-4o-mini）
            tail = norm.rsplit("/", 1)[-1]
            if tail in self._table:
                return self._table[tail]
            # 最长前缀匹配（适配带日期版本号的模型名，如 gpt-4o-2024-08-06）
            best_key = ""
            best_price: ModelPrice | None = None
            for cand_key, cand_price in self._table.items():
                if (norm.startswith(cand_key) or tail.startswith(cand_key)) and len(cand_key) > len(best_key):
                    best_key = cand_key
                    best_price = cand_price
            return best_price

    def estimate_cost_decimal(
        self,
        model: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cache_hit_tokens: int = 0,
    ) -> Decimal:
        """使用 Decimal 计算精确调用费用（美元），未知模型返回 Decimal('0')。"""
        price = self.lookup(model)
        if price is None:
            return Decimal("0")

        total_prompt = max(int(prompt_tokens), 0)
        hit = min(max(int(cache_hit_tokens), 0), total_prompt)
        miss = max(total_prompt - hit, 0)
        comp = max(int(completion_tokens), 0)

        miss_cost = (Decimal(miss) * Decimal(str(price.input_per_1m))) / _ONE_MILLION
        hit_cost = (Decimal(hit) * Decimal(str(price.effective_cached_input_per_1m()))) / _ONE_MILLION
        out_cost = (Decimal(comp) * Decimal(str(price.output_per_1m))) / _ONE_MILLION
        return (miss_cost + hit_cost + out_cost).quantize(_COST_QUANT, rounding=ROUND_HALF_UP)

    def estimate_cost(
        self,
        model: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cache_hit_tokens: int = 0,
    ) -> float:
        """返回浮点美元费用，便于 JSON 序列化与对外展示。"""
        return float(
            self.estimate_cost_decimal(
                model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cache_hit_tokens=cache_hit_tokens,
            )
        )


DEFAULT_PRICING = PricingRegistry()


def estimate_cost_usd(
    model: str,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cache_hit_tokens: int = 0,
) -> float:
    """使用全局默认单价表快速估算单次请求费用（USD）。"""
    return DEFAULT_PRICING.estimate_cost(
        model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_hit_tokens=cache_hit_tokens,
    )


def estimate_tokens_approx(text_or_messages: str | list[dict[str, Any]]) -> int:
    """零网络阻塞的快速 Token 近似估算器（用于 TPM 预扣、历史滑窗截断与提前中断兜底）。

    说明：不强依赖联网下载 ``tiktoken`` BPE 词表，按中英文字符占比做保守上界估算：
    - 非 ASCII 字符（汉字、全角标点等）：约 1.5 字符 / token（向上取整）
    - ASCII 字符（英文单词、代码、数字）：约 3.8 字符 / token
    - 多模态图片块：按保守估算 256 tokens / 图计入
    """
    if isinstance(text_or_messages, str):
        return _estimate_text_tokens(text_or_messages)

    total = 0
    for msg in text_or_messages:
        # 每条 OpenAI 消息角色与结构开销约 4 tokens
        total += 4
        content = msg.get("content")
        if isinstance(content, str):
            total += _estimate_text_tokens(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    total += _estimate_text_tokens(str(part.get("text", "")))
                elif ptype in {"image_url", "image"}:
                    # 图像块采用保守固定预估，避免 TPM 预扣过小
                    total += 256
    return max(total, 1)


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_cnt = len(text) - non_ascii
    est = int(non_ascii * 0.75 + ascii_cnt / 3.8 + 0.999)
    return max(est, 1)
