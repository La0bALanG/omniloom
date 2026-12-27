# ==============================================================================
# tests/unit/test_chunking.py
# OmniLoom 智能文档切片子 SDK 全面离线单元测试套件
# 覆盖：
#   - 16 种内置切片策略全覆盖（含确定性 stub 回调与 ModelClientProtocol 注入）
#   - 8 项自动化结构质量门禁 + ValidationFailedError / StrategyNotFoundError / OptionalDependencyError
#   - IRRechunker 双轨入口（content_list 参考文献隔离、表格分级、双 SourceMap + Markdown AST）
#   - Layer 1 HybridModalChunker 五模态块级异构路由与正交增强层
#   - Layer 2 DocumentProfiler 多体裁白盒配方推荐、单次 LLM 复核与 recipe.json 往返
#   - Layer 3 ChunkStrategyBenchmarker 离线双层选型
#   - MultiIndexChunkRouter 四通道多索引分流
#   - IngestionPipeline（基于内存 VectorStoreProtocol / DocStore stub 测通幂等覆盖、父块回查与溯源）
#   - omniloom-chunk CLI（list / profile / benchmark --structural-only / chunk）
# ==============================================================================

from __future__ import annotations

import ast
import builtins
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from omniloom.chunking import (
    DEFAULT_REGISTRY,
    SUPPORTED_BACKENDS,
    ASTCodeChunker,
    BaseChunker,
    BlockRoutingPolicy,
    Chunk,
    ChunkDocument,
    ChunkingRecipe,
    ChunkStrategyBenchmarker,
    ContentBlock,
    DocSummaryChunker,
    DocumentProfiler,
    HybridModalChunker,
    IngestionPipeline,
    IRRechunker,
    LateChunkingApproximator,
    MultiIndexChunkRouter,
    ParentChildChunker,
    SimpleSemanticTextSplitter,
    classify_table_complexity,
    create_chunker,
    evaluate_python_code_ast_ratio,
    list_chunkers,
    register_chunker,
    validate_chunks,
)
from omniloom.chunking.cli import main as cli_main
from omniloom.chunking.strategies.frontier_llm import _parse_llm_json
from omniloom.contracts import (
    ChatResponse,
    ModelClientProtocol,
    OCRResult,
    RerankItem,
    VectorRecord,
    VectorSearchHit,
    VectorStoreProtocol,
)
from omniloom.errors import (
    OptionalDependencyError,
    StrategyNotFoundError,
    ValidationFailedError,
)

# ==================== 1. 离线确定性测试夹具与协议 Stub ====================

SAMPLE_GOVERNED_MD = """---
doc_id: test_sla_001
file_name: novatech_sla_guide.md
doc_type: md
---

<!-- rag:page {"page_num": 1} -->
<!-- rag:section {"level": 1, "title": "推理网关运维规范"} -->
# 推理网关运维规范

本规范定义星辰智造推理网关的限流算法、超长 SLA 赔偿表与热重启步骤。

## 1. 排队延迟模型

单实例平均排队延迟公式如下：

$$W_q = \\frac{\\rho}{\\mu (1 - \\rho)}$$

## 2. 核心服务 SLA 表

<!-- rag:block {"block_id": "tbl_01", "type": "table"} -->
| 服务编号 | 服务名称 | 可用性SLA | P1响应 | 赔付比例 |
| --- | --- | --- | --- | --- |
| SVC-01 | 边缘网关遥测接入服务 | 99.95% | 15分钟 | 月费10% |
| SVC-02 | 设备故障实时告警总线 | 99.99% | 5分钟 | 月费25% |
| SVC-03 | 企业知识库检索中台 | 99.90% | 30分钟 | 月费10% |
| SVC-04 | 推理网关多卡算力路由 | 99.95% | 10分钟 | 月费15% |
| SVC-05 | 产线视觉质检检测平台 | 99.99% | 5分钟 | 月费30% |
| SVC-06 | 供应链风险合规审计库 | 99.50% | 60分钟 | 月费5% |
| SVC-07 | 工业时序数仓归档引擎 | 99.90% | 20分钟 | 月费8% |

## 3. 快速重启脚本

```bash
# 这行 bash 注释绝对不能被误识别为 Markdown 一级标题！
export GATEWAY_PORT=8080
systemctl restart novatech-gateway
```
"""

SAMPLE_PYTHON_CODE = '''
from __future__ import annotations
from dataclasses import dataclass
import math

DEFAULT_TIMEOUT_MS = 1500
MAX_RETRY_ATTEMPTS = 3


@dataclass
class RouteRule:
    """推理网关路由规则定义。"""
    tenant_tier: str
    max_qps: int
    cooldown_sec: int


class TokenBucketLimiter:
    """高并发令牌桶限流器，支持突发流量放行与熔断保护。"""

    def __init__(self, rate_per_sec: float, capacity: float) -> None:
        self.rate = rate_per_sec
        self.capacity = capacity
        self.tokens = capacity

    def refill(self, elapsed_sec: float) -> float:
        """按经过时间补充可用令牌并封顶。"""
        added = max(0.0, elapsed_sec) * self.rate
        self.tokens = min(self.capacity, self.tokens + added)
        return self.tokens

    def allow(self, cost: float = 1.0) -> bool:
        """扣减请求令牌并返回是否放行。"""
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


def compute_queue_wait(rho: float, mu: float) -> float:
    """根据 M/M/1 排队模型计算平均等待时间。"""
    if rho >= 1.0 or mu <= 0.0:
        return math.inf
    return rho / (mu * (1.0 - rho))
'''

SAMPLE_MULTIMODAL_MIXED_MD = """---
doc_id: mm_handbook_001
file_name: novatech_multimodal_demo.md
doc_type: md
dept: Platform
version: v4.2
---

# NovaTech 多模态推理网关技术白皮书

本手册覆盖网关架构原理、核心令牌桶与熔断器源码、排队延迟多步推导、性能指标表及架构拓扑图。

## 1. 架构拓扑图与视觉说明

![双活液冷推理架构](assets/dual_active_topology.png)

> **[视觉理解摘要]** 架构图展示了双活网关集群通过 RDMA 互联调度 8 卡推理节点，P99 故障切换耗时 38ms。

## 2. 核心限流与熔断实现（Python 源码）

快速健康检查命令如下（短代码块应整块保留）：

```bash
curl -s http://127.0.0.1:8080/healthz
```

核心 Python 令牌桶与自适应熔断器完整实现如下（超长代码块必须走 tree-sitter AST 函数/类级切分）：

```python
from __future__ import annotations
from dataclasses import dataclass
import math
import time


@dataclass
class LimiterConfig:
    tenant_id: str
    qps_limit: float
    burst_capacity: float
    circuit_error_threshold: float = 0.08


class AdaptiveGatewayGuard:
    \"\"\"企业级推理网关自适应限流与熔断控制器。\"\"\"

    def __init__(self, cfg: LimiterConfig) -> None:
        self.cfg = cfg
        self.tokens = cfg.burst_capacity
        self.last_refill_ts = time.monotonic()
        self.total_calls = 0
        self.error_calls = 0
        self.circuit_open_until = 0.0

    def refill_tokens(self, now_ts: float) -> float:
        \"\"\"按时间增量向令牌桶补充配额并截断至突发容量上限。\"\"\"
        elapsed = max(0.0, now_ts - self.last_refill_ts)
        added = elapsed * self.cfg.qps_limit
        self.tokens = min(self.cfg.burst_capacity, self.tokens + added)
        self.last_refill_ts = now_ts
        return self.tokens

    def acquire_permit(self, cost: float = 1.0, now_ts: float | None = None) -> tuple[bool, str]:
        \"\"\"同时校验熔断状态与令牌余额，返回放行结果与拒绝原因码。\"\"\"
        ts = time.monotonic() if now_ts is None else now_ts
        if ts < self.circuit_open_until:
            return False, "CIRCUIT_OPEN_REJECTED"
        self.refill_tokens(ts)
        if self.tokens >= cost:
            self.tokens -= cost
            return True, "ALLOWED"
        return False, "RATE_LIMIT_EXCEEDED"

    def record_outcome(self, is_error: bool, cooldown_sec: float = 15.0) -> bool:
        \"\"\"统计窗口错误率并在超阈值时自动跳闸熔断。\"\"\"
        self.total_calls += 1
        if is_error:
            self.error_calls += 1
        err_rate = self.error_calls / max(self.total_calls, 1)
        if self.total_calls >= 20 and err_rate >= self.cfg.circuit_error_threshold:
            self.circuit_open_until = time.monotonic() + cooldown_sec
            return True
        return False


def estimate_tail_latency_ms(arrival_rate: float, service_rate: float, base_ms: float = 12.0) -> float:
    \"\"\"根据 M/M/1 排队模型估算高负载下的 P99 尾部延迟毫秒数。\"\"\"
    if service_rate <= arrival_rate or service_rate <= 0:
        return math.inf
    rho = arrival_rate / service_rate
    mean_wait_sec = rho / (service_rate * (1.0 - rho))
    return round(base_ms + mean_wait_sec * 1000.0 * 3.2, 2)
```

## 3. 审计日志建表与汇总查询（非 Python SQL 长代码）

```sql
CREATE TABLE gateway_audit_events (
    event_id BIGINT PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    model_name VARCHAR(128) NOT NULL,
    prompt_tokens INT NOT NULL,
    completion_tokens INT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    status_code VARCHAR(32) NOT NULL,
    created_at TIMESTAMP NOT NULL
);

CREATE INDEX idx_audit_tenant_time ON gateway_audit_events (tenant_id, created_at DESC);

SELECT
    tenant_id,
    model_name,
    COUNT(*) AS total_requests,
    SUM(prompt_tokens) AS sum_prompt_tokens,
    SUM(completion_tokens) AS sum_completion_tokens,
    PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99_latency_ms
FROM gateway_audit_events
WHERE created_at >= NOW() - INTERVAL '24 hours'
  AND status_code = 'ALLOWED'
GROUP BY tenant_id, model_name
ORDER BY p99_latency_ms DESC
LIMIT 50;

CREATE VIEW tenant_circuit_breaker_health AS
SELECT
    tenant_id,
    DATE_TRUNC('hour', created_at) AS bucket_hour,
    COUNT(*) FILTER (WHERE status_code = 'CIRCUIT_OPEN_REJECTED') AS circuit_open_cnt,
    COUNT(*) FILTER (WHERE status_code = 'RATE_LIMIT_EXCEEDED') AS rate_limit_cnt,
    ROUND(AVG(latency_ms)::NUMERIC, 2) AS avg_latency_ms
FROM gateway_audit_events
WHERE created_at >= NOW() - INTERVAL '7 days'
GROUP BY tenant_id, DATE_TRUNC('hour', created_at)
HAVING COUNT(*) >= 100
ORDER BY bucket_hour DESC;
```

## 4. 排队论与损失函数多步推导

短公式及其变量说明（必须原地绑定绝不拆散）：

$$
\\rho = \\frac{\\lambda}{\\mu}, \\quad W_q = \\frac{\\rho}{\\mu (1 - \\rho)}
$$

其中 $\\lambda$ 表示单位时间平均请求到达率，$\\mu$ 表示单卡推理服务率，$\\rho$ 表示系统负载利用率，$W_q$ 为稳态平均排队等待时长。

超长多步变分下界与加权去噪目标推导（超预算时应按 `\\\\` 安全拆步并每片完整重包 `$$` 与 `aligned` 环境）：

$$
\\begin{aligned}
\\mathcal{L}_{\\text{VLB}} &= \\mathbb{E}_{q} \\left[ D_{\\text{KL}}(q(x_T | x_0) \\| p(x_T)) + \\sum_{t=2}^{T} D_{\\text{KL}}(q(x_{t-1} | x_t, x_0) \\| p_{\\theta}(x_{t-1} | x_t)) - \\log p_{\\theta}(x_0 | x_1) \\right] \\\\
q(x_t | x_0) &= \\mathcal{N}\\left(x_t; \\sqrt{\\bar{\\alpha}_t} x_0, (1 - \\bar{\\alpha}_t)\\mathbf{I}\\right), \\quad \\bar{\\alpha}_t = \\prod_{s=1}^{t} (1 - \\beta_s) \\\\
\\tilde{\\mu}_t(x_t, x_0) &= \\frac{\\sqrt{\\bar{\\alpha}_{t-1}}\\beta_t}{1 - \\bar{\\alpha}_t} x_0 + \\frac{\\sqrt{\\alpha_t}(1 - \\bar{\\alpha}_{t-1})}{1 - \\bar{\\alpha}_t} x_t \\\\
\\mu_{\\theta}(x_t, t) &= \\frac{1}{\\sqrt{\\alpha_t}} \\left( x_t - \\frac{\\beta_t}{\\sqrt{1 - \\bar{\\alpha}_t}} \\epsilon_{\\theta}(x_t, t) \\right) \\\\
\\mathcal{L}_{\\text{simple}}(\\theta) &= \\mathbb{E}_{t, x_0, \\epsilon} \\left[ \\left\\| \\epsilon - \\epsilon_{\\theta}\\left(\\sqrt{\\bar{\\alpha}_t} x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\epsilon, t\\right) \\right\\|^2 \\right] \\\\
\\nabla_{\\theta} \\mathcal{L}_{\\text{weighted}}(\\theta) &= \\mathbb{E}_{t, x_0, \\epsilon} \\left[ w_t \\cdot \\nabla_{\\theta} \\left\\| \\epsilon - \\epsilon_{\\theta}(x_t, t) \\right\\|^2 \\right]
\\end{aligned}
$$

其中 $\\bar{\\alpha}_t$ 为累计信噪比衰减系数，$w_t$ 为时间步重加权因子，$\\epsilon_{\\theta}$ 为噪声预测网络。

## 5. 各型号节点压测指标对比表

| 节点型号 | 显存规格 | 最大QPS | P99延迟 | 功耗上限 | 单价档位 |
| --- | --- | --- | --- | --- | --- |
| NT-L40S-4X | 192GB | 142 | 84ms | 1400W | 标准档 |
| NT-H100-8X | 640GB | 480 | 36ms | 5600W | 旗舰档 |
| NT-A100-4X | 320GB | 215 | 62ms | 1600W | 均衡档 |

## References

[1] Ho et al., Denoising Diffusion Probabilistic Models, NeurIPS 2020.
[2] NovaTech Internal Gateway Benchmark Spec v4.2.
"""


def _mock_embed_fn(texts: list[str]) -> np.ndarray:
    """确定性离线 Mock 向量器：让同主题关键词映射到接近方向，不同主题映射到正交方向。"""
    vecs = []
    for t in texts:
        v = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
        if any(k in t for k in ("限流", "排队", "公式", "延迟", "DDPM", "FID")):
            v[0] += 1.0
        if any(k in t for k in ("SLA", "SVC-", "赔付", "表格")):
            v[1] += 1.0
        if any(k in t for k in ("重启", "bash", "GATEWAY_PORT", "systemctl")):
            v[2] += 1.0
        if any(k in t for k in ("星辰", "规范", "运维")):
            v[3] += 0.6
        v = v / np.linalg.norm(v)
        vecs.append(v)
    return np.vstack(vecs)


def _mm_mock_embed(texts: list[str]) -> np.ndarray:
    """多模态五主题确定性 Mock 向量器。"""
    vecs = []
    for t in texts:
        v = np.full(6, 0.05, dtype=np.float32)
        if any(
            k in t
            for k in (
                "AdaptiveGatewayGuard",
                "refill_tokens",
                "acquire_permit",
                "record_outcome",
                "estimate_tail_latency_ms",
            )
        ):
            v[0] += 1.0
        if "acquire_permit" in t or "CIRCUIT_OPEN_REJECTED" in t:
            v[5] += 1.2
        if any(k in t for k in ("gateway_audit_events", "PERCENTILE_CONT", "SQL", "CREATE TABLE")):
            v[1] += 1.0
        if any(k in t for k in ("\\mathcal{L}", "\\bar{\\alpha}", "W_q", "排队", "推导", "公式")):
            v[2] += 1.0
        if any(k in t for k in ("NT-H100-8X", "NT-L40S-4X", "显存规格", "P99延迟", "节点型号")):
            v[3] += 1.0
        if any(k in t for k in ("dual_active_topology", "视觉理解摘要", "RDMA", "38ms")):
            v[4] += 1.0
        v = v / np.linalg.norm(v)
        vecs.append(v)
    return np.vstack(vecs)


class InMemoryVectorStoreStub:
    """纯内存向量库 Stub：严格满足 omniloom.contracts.VectorStoreProtocol，供纯离线单测独立验收。"""

    def __init__(self, collection_name: str = "omniloom_kb", engine_name: str = "memory_stub") -> None:
        self.engine_name = engine_name
        self.collection_name = collection_name
        self._collections: dict[str, dict[str, VectorRecord]] = {}
        self.closed = False

    def create_collection(
        self,
        name: str | None = None,
        dimension: int | None = None,
        *,
        metric: str = "cosine",
        recreate: bool = False,
        **kwargs: Any,
    ) -> None:
        col = name or self.collection_name
        if recreate or col not in self._collections:
            self._collections[col] = {}

    def has_collection(self, name: str | None = None) -> bool:
        return (name or self.collection_name) in self._collections

    def drop_collection(self, name: str | None = None) -> None:
        self._collections.pop(name or self.collection_name, None)

    def upsert(
        self,
        records: Sequence[VectorRecord],
        *,
        collection: str | None = None,
        batch_size: int = 256,
    ) -> int:
        col = collection or self.collection_name
        if col not in self._collections:
            self._collections[col] = {}
        bucket = self._collections[col]
        for r in records:
            bucket[r.id] = r
        return len(records)

    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        top_k: int = 5,
        filters: Any = None,
        collection: str | None = None,
        **kwargs: Any,
    ) -> list[VectorSearchHit]:
        col = collection or self.collection_name
        bucket = self._collections.get(col, {})
        if not bucket:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q = q / q_norm
        scored: list[VectorSearchHit] = []
        for rec in bucket.values():
            v = np.asarray(rec.vector, dtype=np.float32)
            v_norm = float(np.linalg.norm(v))
            if v_norm > 1e-12:
                v = v / v_norm
            score = float(np.dot(q, v))
            scored.append(VectorSearchHit(id=rec.id, score=score, text=rec.text, metadata=dict(rec.metadata)))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        filters: Any = None,
        doc_id: str | None = None,
        collection: str | None = None,
    ) -> int:
        col = collection or self.collection_name
        bucket = self._collections.get(col, {})
        removed = 0
        if ids:
            for i in ids:
                if i in bucket:
                    del bucket[i]
                    removed += 1
        if doc_id is not None:
            to_del = [k for k, r in bucket.items() if r.metadata.get("doc_id") == doc_id]
            for k in to_del:
                del bucket[k]
                removed += 1
        return removed

    def get(
        self,
        ids: Sequence[str],
        *,
        collection: str | None = None,
    ) -> list[VectorRecord]:
        col = collection or self.collection_name
        bucket = self._collections.get(col, {})
        return [bucket[i] for i in ids if i in bucket]

    def count(
        self,
        *,
        filters: Any = None,
        collection: str | None = None,
    ) -> int:
        col = collection or self.collection_name
        return len(self._collections.get(col, {}))

    def health_check(self) -> dict[str, Any]:
        return {"status": "ok", "engine": self.engine_name, "collections": list(self._collections)}

    def close(self) -> None:
        self.closed = True


class InMemoryDocStoreStub:
    """纯内存父块与入库台账 DocStore Stub，解耦测试对外部 SQLite/stores 的依赖。"""

    def __init__(self) -> None:
        self.parents: dict[str, Chunk] = {}
        self.vision_assets: dict[str, list[dict[str, Any]]] = {}
        self.docs: dict[str, dict[str, Any]] = {}
        self.closed = False

    def delete_document(self, doc_id: str) -> None:
        self.parents = {k: v for k, v in self.parents.items() if v.metadata.doc_id != doc_id}
        self.vision_assets.pop(doc_id, None)
        self.docs.pop(doc_id, None)

    def upsert_parents(self, parents: list[Chunk]) -> int:
        for p in parents:
            self.parents[p.chunk_id] = p
        return len(parents)

    def upsert_vision_assets(self, doc_id: str, assets: list[dict[str, Any]]) -> int:
        self.vision_assets[doc_id] = list(assets)
        return len(assets)

    def record_document(self, **kwargs: Any) -> None:
        self.docs[kwargs["doc_id"]] = dict(kwargs)

    def get_parent(self, parent_id: str) -> Chunk | None:
        return self.parents.get(parent_id)

    def list_documents(self) -> list[dict[str, Any]]:
        return list(self.docs.values())

    def close(self) -> None:
        self.closed = True


class MockModelClient:
    """严格实现 ModelClientProtocol 的纯离线确定性 Stub，用于验证 model_client 依赖注入全链路。"""

    def __init__(self, embed_fn: Any = _mock_embed_fn) -> None:
        self._embed_fn = embed_fn
        self.cached_calls = 0

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResponse:
        return ChatResponse(content="mock-chat", model="mock-llm", latency_ms=10.0)

    def chat_with_image(self, prompt: str, image: str | Path | bytes, **kwargs: Any) -> ChatResponse:
        return ChatResponse(content="mock-vlm", model="mock-vlm", latency_ms=12.0)

    def chat_with_images(self, prompt: str, images: Sequence[str | Path | bytes], **kwargs: Any) -> ChatResponse:
        return ChatResponse(content="mock-vlm-batch", model="mock-vlm", latency_ms=15.0)

    def llm_text(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        if "假设" in system_prompt or "questions" in system_prompt:
            return json.dumps(
                {
                    "summary": "推理网关 SLA 与运维规范摘要。",
                    "questions": ["SVC-05 的赔付比例是多少？", "如何重启网关？"],
                },
                ensure_ascii=False,
            )
        if "原子命题" in system_prompt:
            return json.dumps(
                [
                    "星辰智造产线视觉质检平台（SVC-05）的可用性 SLA 为 99.99%。",
                    "星辰智造产线视觉质检平台（SVC-05）的赔付比例为月费 30%。",
                ],
                ensure_ascii=False,
            )
        if "Meta-Chunking" in system_prompt:
            return json.dumps({"split_before": [2, 5], "reasons": {"2": "进入SLA表", "5": "进入脚本"}}, ensure_ascii=False)
        return "全篇宏观核心摘要：覆盖推理网关排队模型、核心服务 SLA 与运维重启步骤。"

    def llm_cached_chat(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> dict[str, Any]:
        self.cached_calls += 1
        is_cold = self.cached_calls == 1
        return {
            "content": "该片段出自星辰智造推理网关运维规范，描述核心服务 SLA 指标或运维操作。",
            "prompt_tokens": 500,
            "completion_tokens": 30,
            "cache_hit_tokens": 0 if is_cold else 450,
            "cache_miss_tokens": 500 if is_cold else 50,
            "latency_ms": 80.0,
        }

    def embed_texts(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        return self._embed_fn(texts)

    def rerank(self, query: str, documents: list[str], **kwargs: Any) -> list[RerankItem]:
        return [RerankItem(index=i, score=1.0 / (i + 1), document=d) for i, d in enumerate(documents)]

    def parse_with_paddle_ocr(self, file_path_or_url: str | Path, **kwargs: Any) -> OCRResult:
        return OCRResult(model="mock-ocr", full_markdown="")

    def ledger_summary(self) -> dict[str, Any]:
        return {"calls": self.cached_calls}


# ==================== 2. 协议、注册中心与异常层级测试 ====================


def test_protocols_and_registry_16_strategies() -> None:
    """验证 Stub 严格满足冻结 Protocol、全部 16 种内置策略自动注册、7 后端声明及 StrategyNotFoundError。"""
    assert isinstance(InMemoryVectorStoreStub(), VectorStoreProtocol)
    assert isinstance(MockModelClient(), ModelClientProtocol)
    assert set(SUPPORTED_BACKENDS) == {"qdrant", "milvus", "chroma", "lancedb", "faiss", "redis", "numpy"}

    registered = set(DEFAULT_REGISTRY.names())
    expected = {
        "fixed_token",
        "recursive_char",
        "sentence_window",
        "markdown_hierarchy",
        "ir_rechunk",
        "hybrid_modal",
        "ast_code",
        "semantic_breakpoint",
        "sdpm",
        "parent_child",
        "multi_representation",
        "doc_summary",
        "contextual_retrieval",
        "proposition",
        "agentic_meta",
        "late_chunking_approx",
    }
    assert expected.issubset(registered)
    assert len(list_chunkers()) >= 16

    with pytest.raises(StrategyNotFoundError) as exc_info:
        DEFAULT_REGISTRY.get("non_existent_strategy_xyz")
    assert exc_info.value.code == "strategy_not_found"


# ==================== 3. 第一代规则基线与第二代结构感知策略 ====================


def test_rule_based_strategies_and_quote_aware_splitter() -> None:
    """验证 fixed_token / recursive_char / sentence_window 及 11 级引号感知与二分重叠收敛。"""
    c_fixed = create_chunker("fixed_token", chunk_size=80, chunk_overlap=15)
    out_fixed = c_fixed.chunk(SAMPLE_GOVERNED_MD)
    assert len(out_fixed) >= 2
    assert all("<!-- rag:" not in c.index_text for c in out_fixed)

    c_rec = create_chunker("recursive_char", max_tokens=90, overlap_tokens=15)
    out_rec = c_rec.chunk(SAMPLE_GOVERNED_MD)
    assert len(out_rec) >= 2
    assert out_rec[0].metadata.next_chunk_id == out_rec[1].chunk_id
    assert out_rec[1].metadata.prev_chunk_id == out_rec[0].chunk_id

    c_sw = create_chunker("sentence_window", window_size=2)
    out_sw = c_sw.chunk(SAMPLE_GOVERNED_MD)
    assert len(out_sw) >= 5
    assert any(len(c.generation_text()) > len(c.index_text) for c in out_sw)

    splitter = SimpleSemanticTextSplitter()
    quoted_text = (
        '规范指出：“所有生产推理节点必须启用双冗余液冷与静压复检。”'
        '运维手册强调：“发生告警后应在 15 分钟内切换至备用集群。”'
        'SLA 补充条款规定：“核心视觉质检服务月度可用性不得低于 99.99%。”'
    )
    pieces = splitter.split(quoted_text, chunk_size=36, chunk_overlap=6)
    assert len(pieces) >= 2
    assert all(not p.startswith(("”", "」", '"', "》", "）")) for p in pieces)

    token_blob = "ABCDEF0123456789" * 40
    hard_pieces = splitter.split(token_blob, chunk_size=35, chunk_overlap=8)
    assert len(hard_pieces) >= 3


def test_markdown_hierarchy_and_ast_code_with_optional_dependency_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 MarkdownHierarchyChunker 保护围栏/表头，ASTCodeChunker 真实语法树与缺失扩展时的 OptionalDependencyError。"""
    chunker = create_chunker("markdown_hierarchy", max_tokens=95, inject_breadcrumb=True)
    chunks = chunker.chunk(SAMPLE_GOVERNED_MD)
    report = validate_chunks(chunks, strict_table_header=True)
    assert report.passed, f"质检失败: {report.issues}"
    assert report.unbalanced_code_fences == 0
    assert report.leaked_rag_comments == 0
    assert report.broken_table_headers == 0
    assert all("bash 注释" not in c.metadata.section_path for c in chunks)
    assert chunks[0].metadata.doc_id == "test_sla_001"
    table_chunks = [c for c in chunks if "table" in c.metadata.block_types]
    assert len(table_chunks) >= 2
    assert all("| 服务编号 |" in tc.index_text and "| --- |" in tc.index_text for tc in table_chunks)

    # ASTCodeChunker 真实 tree-sitter 解析
    ast_chunker = create_chunker("ast_code", max_non_ws_chars=260, language="python")
    py_chunks = ast_chunker.chunk(SAMPLE_PYTHON_CODE, doc_id="py01", source_name="limiter.py", doc_type="py")
    assert len(py_chunks) >= 2
    assert all(c.metadata.extra.get("ast_backend") == "tree_sitter_python" for c in py_chunks)
    for c in py_chunks:
        ast.parse(c.index_text)
    assert validate_chunks(py_chunks).passed

    # 模拟缺失 tree_sitter 扩展：require_ast=False 优雅降级并附带安装提示；require_ast=True 抛 OptionalDependencyError
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tree_sitter", "tree_sitter_python"):
            raise ImportError(f"Simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    fallback_chunker = ASTCodeChunker(max_non_ws_chars=260, language="python", require_ast=False)
    fb_chunks = fallback_chunker.chunk(SAMPLE_PYTHON_CODE, doc_id="py02", source_name="limiter.py", doc_type="py")
    assert len(fb_chunks) >= 1
    assert fb_chunks[0].metadata.extra.get("ast_backend") == "regex_fallback"
    assert "omniloom[ast]" in fb_chunks[0].metadata.extra.get("optional_dependency_hint", "")

    with pytest.raises(OptionalDependencyError) as opt_exc:
        ASTCodeChunker(max_non_ws_chars=260, language="python", require_ast=True)
    assert opt_exc.value.extra == "ast"


# ==================== 4. IRRechunker 双轨不变量测试 ====================


def test_ir_rechunker_content_list_and_markdown_ast_invariants() -> None:
    """验证 IRRechunker 参考文献隔离、噪声过滤、复杂表格分级、图文绑定、双 SourceMap 与 Markdown AST。"""
    blocks = [
        ContentBlock(block_id="b0", type="page_header", text="星辰智造机密文件 - 第 1 页", page_num=1),
        ContentBlock(
            block_id="b1",
            type="heading",
            heading_level=1,
            text="# 第 1 章 系统架构",
            page_num=1,
            md_source_map=[5, 5],
            pdf_source_map=[{"page_idx": 0, "bbox": [50.0, 40.0, 300.0, 60.0]}],
        ),
        ContentBlock(
            block_id="b2",
            type="heading",
            heading_level=2,
            text="## 1.1 视觉拓扑图",
            page_num=1,
            md_source_map=[7, 7],
            pdf_source_map=[{"page_idx": 0, "bbox": [50.0, 70.0, 260.0, 90.0]}],
        ),
        ContentBlock(
            block_id="b3",
            type="chart",
            text="![架构图](assets/arch.png)",
            page_num=1,
            asset_uri="asset://deadbeef1234?mime_type=image/png",
            md_source_map=[9, 10],
            pdf_source_map=[{"page_idx": 0, "bbox": [60.0, 100.0, 480.0, 280.0]}],
            metadata={"vlm_description": "展示双冗余液冷网关与主备节点切换路径。"},
        ),
        ContentBlock(
            block_id="b4",
            type="caption",
            text="图 1-1：双冗余网关拓扑",
            page_num=1,
            md_source_map=[11, 11],
            pdf_source_map=[{"page_idx": 0, "bbox": [120.0, 285.0, 340.0, 300.0]}],
        ),
        ContentBlock(
            block_id="b4b",
            type="heading",
            heading_level=1,
            text="# 第 2 章 型号规格表",
            page_num=2,
            md_source_map=[14, 14],
            pdf_source_map=[{"page_idx": 1, "bbox": [40.0, 40.0, 260.0, 55.0]}],
        ),
        ContentBlock(
            block_id="b5",
            type="table",
            text="<table><tr><th rowspan='2'>指标</th><th colspan='2'>型号</th></tr><tr><th>X800</th><th>E300</th></tr><tr><td>质保</td><td>36个月</td><td>18个月</td></tr></table>",
            page_num=2,
            md_source_map=[15, 22],
            pdf_source_map=[{"page_idx": 1, "bbox": [40.0, 60.0, 500.0, 220.0]}],
        ),
        ContentBlock(block_id="b6", type="heading", heading_level=2, text="## References", page_num=3, md_source_map=[30, 30]),
        ContentBlock(
            block_id="b7",
            type="reference_list",
            text="[1] Ho et al., DDPM, NeurIPS 2020. [2] Vaswani et al., Attention Is All You Need.",
            page_num=3,
            md_source_map=[31, 33],
        ),
        ContentBlock(block_id="b8", type="page_footer", text="Copyright 2025 NovaTech", page_num=3),
    ]
    ir_doc = ChunkDocument(
        doc_id="ir_demo_001",
        content="# 第 1 章 系统架构\n\n## 1.1 视觉拓扑图",
        source_name="novatech_arch.pdf",
        doc_type="pdf",
        labels={"dept": "RD", "version": "2025Q3"},
        content_list=blocks,
    )
    rechunker = IRRechunker(max_tokens=140, reference_mode="isolate", prefix_style="aperag")
    chunks = rechunker.chunk(ir_doc)
    report = validate_chunks(chunks, strict_orphan_heading=True, strict_visual_binding=True)

    assert report.passed, f"IRRechunker 严格质检未通过: {report.issues}"
    assert report.orphan_headings == 0
    assert report.broken_visual_bindings == 0
    assert rechunker.last_stats["skipped_noise_blocks"] == 2
    assert rechunker.last_stats["complex_html_tables"] == 1
    assert any(c.metadata.chunk_role == "reference" for c in chunks)
    assert any("> Hierarchy:" in c.index_text and "> Labels: dept=RD version=2025Q3" in c.index_text for c in chunks)
    vis_chunks = [c for c in chunks if "visual_compound" in c.metadata.block_types]
    assert len(vis_chunks) == 1 and "图 1-1" in vis_chunks[0].display_text and "双冗余液冷网关" in vis_chunks[0].display_text
    assert vis_chunks[0].metadata.md_source_map == [5, 11]
    assert len(vis_chunks[0].metadata.pdf_source_map) >= 3
    assert "asset://deadbeef1234?mime_type=image/png" in vis_chunks[0].metadata.asset_uris

    assert classify_table_complexity(blocks[6].text)["is_complex"] is True
    assert classify_table_complexity("| a | b |\n| --- | --- |\n| 1 | 2 |")["is_complex"] is False

    # 轨道 B：Markdown AST 引用块嵌套保护与仅向下合并
    md_text = (
        "# 第一章 提示词工程\n\n"
        "## 1.1 模板示例\n\n"
        "> ## Prompt 内部二级标题（引用块内绝不能误切大纲）\n"
        "> 请严格按 JSON 格式回答。\n\n"
        "### 1.1.1 极短子节 A\n\n"
        "参数 alpha=0.5。\n\n"
        "### 1.1.2 极短子节 B\n\n"
        "参数 beta=0.8。\n\n"
        "## 1.2 新大章禁止向上合并\n\n"
        "这是新大章的独立正文内容。\n"
    )
    ast_chunks = IRRechunker(max_tokens=220).chunk(md_text, doc_id="md_ast_01", source_name="prompt.md")
    assert all("Prompt 内部二级标题" not in c.metadata.section_path for c in ast_chunks)
    assert any("参数 alpha=0.5" in c.display_text and "参数 beta=0.8" in c.display_text for c in ast_chunks)
    assert all(not ("参数 beta=0.8" in c.display_text and "新大章的独立正文内容" in c.display_text) for c in ast_chunks)


# ==================== 5. 第三/四/五代语义、层次与前沿 LLM 策略（含 model_client 注入） ====================


def test_semantic_hierarchical_and_frontier_strategies_via_model_client() -> None:
    """验证 semantic / sdpm / parent_child / multi_rep / doc_summary / contextual / proposition / agentic / late。"""
    client = MockModelClient(embed_fn=_mock_embed_fn)

    # 第三代：通过 model_client 注入驱动 SemanticBreakpointChunker & SDPMChunker
    out_sem = create_chunker("semantic_breakpoint", model_client=client, min_tokens=20, max_tokens=160).chunk(SAMPLE_GOVERNED_MD)
    assert len(out_sem) >= 2
    out_sdpm = create_chunker("sdpm", model_client=client, skip_window=2, min_tokens=20, max_tokens=180).chunk(SAMPLE_GOVERNED_MD)
    assert len(out_sdpm) >= 1 and all(c.metadata.strategy == "sdpm" for c in out_sdpm)

    # 第四代：ParentChild / MultiRepresentation / DocSummary（短文直出 + 长文 Map-Reduce + 无密钥离线抽提）
    pc_res = ParentChildChunker(parent_max_tokens=200, child_max_tokens=70).chunk_with_parents(SAMPLE_GOVERNED_MD)
    assert len(pc_res.parents) >= 2 and len(pc_res.children) >= len(pc_res.parents)
    assert validate_chunks(pc_res.children, parent_chunks=pc_res.parents, strict_table_header=False).passed

    mr_res = create_chunker("multi_representation", model_client=client, parent_max_tokens=240).chunk_with_parents(SAMPLE_GOVERNED_MD)
    assert any(c.metadata.chunk_role == "summary" for c in mr_res.index_chunks)
    assert any(c.metadata.chunk_role == "hypothetical_question" for c in mr_res.index_chunks)

    res_short = DocSummaryChunker(model_client=client, short_doc_chars=4000).chunk_with_summary(SAMPLE_GOVERNED_MD)
    assert res_short.used_map_reduce is False and res_short.doc_summary.metadata.chunk_role == "doc_summary"
    res_long = DocSummaryChunker(model_client=client, short_doc_chars=400, section_max_tokens=120).chunk_with_summary(SAMPLE_GOVERNED_MD)
    assert res_long.used_map_reduce is True and len(res_long.map_summaries) >= 2
    res_offline = DocSummaryChunker(allow_extractive_fallback=True).chunk_with_summary(SAMPLE_GOVERNED_MD)
    assert res_offline.doc_summary.display_text

    # 第五代：ContextualRetrieval（Prefix Caching 计量）/ Proposition / AgenticMeta / LateChunking
    ctx = create_chunker("contextual_retrieval", model_client=client, base_max_tokens=120)
    out_ctx = ctx.chunk(SAMPLE_GOVERNED_MD)
    assert len(out_ctx) >= 2 and "[上下文语境]" in out_ctx[0].index_text
    assert ctx.last_cache_ledger["overall_cache_hit_rate_pct"] > 40.0

    out_prop = create_chunker("proposition", model_client=client, parent_max_tokens=260).chunk(SAMPLE_GOVERNED_MD)
    assert len(out_prop) >= 2 and all(c.metadata.chunk_role == "proposition" for c in out_prop)

    # _parse_llm_json 回归测试 + AgenticMeta
    sample_resp = '说明：\n```json\n{"split_before": [2, 4], "reasons": {"2": "进入性能指标", "4": "切换至故障处理"}}\n```'
    parsed = _parse_llm_json(sample_resp, expected_type=dict)
    assert isinstance(parsed, dict) and parsed["split_before"] == [2, 4]
    six_sents = "第一句介绍背景。第二句说明架构。第三句公布吞吐指标。第四句补充延迟数据。第五句说明故障切换。第六句总结验收标准。"
    out_meta = create_chunker("agentic_meta", llm_fn=lambda s, u: sample_resp, max_tokens=200).chunk(six_sents)
    assert len(out_meta) == 3 and out_meta[1].metadata.extra["boundary_reason"] == "进入性能指标"

    # LateChunking 双路径（API 上下文融合 + 原生 Token 隐状态后池化）
    late = LateChunkingApproximator(max_tokens=110, model_client=client)
    out_late = late.chunk(SAMPLE_GOVERNED_MD)
    vecs_api, mode_api = late.encode_late_vectors(SAMPLE_GOVERNED_MD, out_late)
    assert mode_api == "api_contextual_pooling" and vecs_api.shape == (len(out_late), 4)

    def mock_token_hidden_states(full_text: str) -> tuple[list[tuple[int, int]], np.ndarray]:
        spans = [(i, i + 1) for i in range(len(full_text))]
        return spans, np.ones((len(full_text), 8), dtype=np.float64)

    vecs_native, mode_native = late.encode_late_vectors(
        SAMPLE_GOVERNED_MD, out_late, token_hidden_states_fn=mock_token_hidden_states
    )
    assert mode_native == "native_token_pooling" and vecs_native.shape == (len(out_late), 8)


# ==================== 6. 8 项自动化质检门禁 + 自定义插件热注册 ====================


def test_validator_8_gates_and_custom_plugin() -> None:
    """验证 8 项自动化结构门禁能精准拦截每类缺陷，以及 @register_chunker 热注册插件。"""
    assert not validate_chunks([]).passed

    bad_chunks = [
        Chunk(
            chunk_id="bad_001",
            index_text='```python\nprint("broken")\n$$\nx=1\n<!-- rag:page {"page_num": 1} -->\n| a | b |\n| 1 | 2 |',
            display_text="# 仅含孤儿标题",
            token_count=20,
            char_count=90,
            non_ws_chars=65,
            metadata={
                "doc_id": "d1",
                "strategy": "naive",
                "chunk_index": 0,
                "next_chunk_id": "missing_next_id",
            },
        ),
        Chunk(
            chunk_id="bad_002",
            index_text="a",
            display_text="> **[视觉理解摘要]** 没有图片主体的孤立摘要",
            token_count=2,
            char_count=1,
            non_ws_chars=1,
            metadata={"doc_id": "d1", "strategy": "naive", "chunk_index": 1},
        ),
    ]
    report = validate_chunks(
        bad_chunks,
        strict_table_header=True,
        strict_orphan_heading=True,
        strict_visual_binding=True,
    )
    assert not report.passed
    assert report.empty_chunks == 1
    assert report.unbalanced_code_fences == 1
    assert report.unbalanced_math_blocks == 1
    assert report.leaked_rag_comments == 1
    assert report.broken_table_headers == 1
    assert report.broken_links == 1
    assert report.orphan_headings == 1
    assert report.broken_visual_bindings == 1

    @register_chunker("test_qa_plugin_unit", overwrite=True)
    class CustomQAChunker(BaseChunker):
        strategy_family = "custom"
        description = "按 Q:/A: 问答对切分的业务插件示例"

        def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:
            blocks = [b.strip() for b in doc.content.split("\n\n") if b.strip()]
            return [
                self.build_chunk(doc=doc, chunk_index=i, index_text=b, display_text=b, block_types=["qa"])
                for i, b in enumerate(blocks)
            ]

    plugin = create_chunker("test_qa_plugin_unit")
    res = plugin.chunk("Q: 报销上限？\nA: 800元。\n\nQ: 审批时效？\nA: 3个工作日。")
    assert len(res) == 2 and res[0].metadata.strategy == "test_qa_plugin_unit"


# ==================== 7. Layer 1 / 2 / 3 三层架构与 MultiIndex 测试 ====================


def test_layer1_hybrid_modal_five_modalities_and_enhancements() -> None:
    """验证 Layer 1 HybridModalChunker 五模态异构路由、AST 100% 合法率、残码回退、row_kv 与 parent_child。"""
    chunker = HybridModalChunker(
        max_tokens=230,
        overlap_tokens=20,
        block_policy=BlockRoutingPolicy(code_max_tokens=230),
    )
    chunks = chunker.chunk(SAMPLE_MULTIMODAL_MIXED_MD)
    decisions = chunker.last_stats["routing_decisions"]

    report = validate_chunks(chunks, strict_table_header=True, strict_orphan_heading=True, strict_visual_binding=True)
    assert report.passed, f"HybridModal 严格门禁失败: {report.issues}"
    assert decisions.get("code_atomic_keep", 0) >= 1
    assert decisions.get("code_ast_split", 0) >= 1
    assert decisions.get("code_fallback_split", 0) >= 1
    ast_ratio, ast_valid, ast_total = evaluate_python_code_ast_ratio(chunks)
    assert ast_total >= 2 and ast_ratio == 1.0, f"Python AST 合法率未达 100%: {ast_valid}/{ast_total}"
    assert decisions.get("formula_context_bound", 0) >= 1
    assert decisions.get("formula_aligned_split", 0) >= 1
    assert any("其中 $\\lambda$" in c.display_text and "W_q" in c.display_text for c in chunks)

    ir_baseline = IRRechunker(max_tokens=230).chunk(SAMPLE_MULTIMODAL_MIXED_MD)
    assert max(c.token_count for c in chunks) < max(c.token_count for c in ir_baseline)

    # 残缺 Python 代码触发 AST 门禁回退到 code_fallback 且保持围栏闭合
    broken_py_md = "# 残缺代码测试\n\n```python\n" + "\n".join(f"def broken_fn_{i}(x:\n    return x + {i}" for i in range(25)) + "\n```\n"
    fb_chunker = HybridModalChunker(max_tokens=140)
    fb_chunks = fb_chunker.chunk(broken_py_md)
    assert fb_chunker.last_stats["routing_decisions"].get("code_ast_fallback_triggered", 0) >= 1
    assert validate_chunks(fb_chunks).passed

    # 宽表 row_kv 模式
    kv_chunks = HybridModalChunker(max_tokens=200, table_strategy="row_kv").chunk(SAMPLE_MULTIMODAL_MIXED_MD)
    assert any("节点型号: NT-H100-8X" in c.display_text and "P99延迟: 36ms" in c.display_text for c in kv_chunks)
    assert validate_chunks(kv_chunks, strict_table_header=True).passed

    # 正交增强层 parent_child
    pc_res = HybridModalChunker(max_tokens=200, enhancement_mode="parent_child", parent_max_tokens=480).chunk_with_parents(
        SAMPLE_MULTIMODAL_MIXED_MD
    )
    assert len(pc_res.parents) >= 3 and len(pc_res.children) >= len(pc_res.parents)
    assert validate_chunks(pc_res.children, parent_chunks=pc_res.parents).passed


def test_layer2_document_profiler_multi_archetypes_and_recipe_roundtrip(tmp_path: Path) -> None:
    """验证 Layer 2 DocumentProfiler 对多体裁文档的白盒判定、单次 LLM 复核与 recipe.json 往返。"""
    profiler = DocumentProfiler(default_max_tokens=200)

    # 1. 全模态混排文档
    prof_mm = profiler.profile(SAMPLE_MULTIMODAL_MIXED_MD)
    assert prof_mm.detected_archetype == "multimodal_hybrid"
    assert prof_mm.oversized_code_blocks >= 1
    assert "python" in prof_mm.code_languages and "sql" in prof_mm.code_languages
    assert len(prof_mm.rationale) >= 2

    # 2. 纯代码密集型技术文档
    code_only_md = "# API 源码手册\n\n```python\n" + SAMPLE_PYTHON_CODE * 2 + "\n```\n"
    prof_code = profiler.profile(code_only_md)
    assert prof_code.detected_archetype == "tech_code_doc"

    # 3. 表格密集型规范文档（>= 2 张标准宽表，触发 table_heavy_spec 与 row_kv）
    rows_a = "\n".join(f"| K-{i:02d} | 规格参数项 {i} | 99.{i % 9}% | 10ms |" for i in range(1, 12))
    rows_b = "\n".join(f"| S-{i:02d} | 节点型号 {i} | 640GB | 480QPS |" for i in range(1, 12))
    table_heavy_md = (
        f"# 设备规格参数总表\n\n## 1. 服务 SLA 指标\n\n"
        f"| 编号 | 指标项 | 目标值 | 延迟 |\n| --- | --- | --- | --- |\n{rows_a}\n\n"
        f"## 2. 算力硬件配置\n\n"
        f"| 编号 | 节点 | 显存 | 吞吐 |\n| --- | --- | --- | --- |\n{rows_b}\n"
    )
    prof_tbl = profiler.profile(table_heavy_md)
    assert prof_tbl.detected_archetype == "table_heavy_spec"

    # 3b. 学术论文体裁（含多步公式与参考文献）
    academic_md = (
        "# Diffusion Models Study\n\n## 1. Method\n\n"
        "$$\\mathcal{L}(\\theta) = \\mathbb{E}[\\|\\epsilon - \\epsilon_\\theta(x_t, t)\\|^2]$$\n\n"
        "## References\n\n[1] Ho et al. DDPM.\n\n[2] Song et al. DDIM.\n\n[3] Nichol et al. Improved DDPM.\n"
    )
    prof_paper = profiler.profile(academic_md)
    assert prof_paper.detected_archetype == "academic_paper"

    # 4. 无标题长段叙述文档
    prose_md = ("星辰智造在华东与华南数据中心完成了液冷推理网关集群扩容，它显著降低了高峰期的排队抖动，该方案同时支持灰度回滚。" * 25)
    prof_prose = profiler.profile(prose_md)
    assert prof_prose.detected_archetype == "unstructured_prose"

    # 5. recipe.json 往返等价
    recipe_file = tmp_path / "best_recipe.json"
    prof_mm.recommended_recipe.to_json_file(recipe_file)
    assert ChunkingRecipe.from_json_file(recipe_file) == prof_mm.recommended_recipe

    # 6. 可选单次文档级 LLM 复核
    llm_calls = {"n": 0}

    def mock_doc_llm(sys_p: str, usr_p: str) -> str:
        llm_calls["n"] += 1
        return json.dumps(
            {
                "archetype": "multimodal_hybrid",
                "table_strategy": "row_kv",
                "enhancement_mode": "parent_child",
                "reason": "文档兼具代码、宽表与公式",
            },
            ensure_ascii=False,
        )

    prof_llm = profiler.profile(SAMPLE_MULTIMODAL_MIXED_MD, use_llm=True, llm_fn=mock_doc_llm)
    assert llm_calls["n"] == 1
    assert prof_llm.diagnosis_source == "llm_refined"
    assert prof_llm.recommended_recipe.block_policy.table_strategy == "row_kv"
    assert prof_llm.recommended_recipe.enhancement_mode == "parent_child"


def test_layer3_benchmarker_and_multi_index_router(tmp_path: Path) -> None:
    """验证 Layer 3 ChunkStrategyBenchmarker 离线双层选型与 MultiIndexChunkRouter 四通道分流。"""
    doc_file = tmp_path / "novatech_mm.md"
    doc_file.write_text(SAMPLE_MULTIMODAL_MIXED_MD, encoding="utf-8")

    bench = ChunkStrategyBenchmarker(embed_fn=_mm_mock_embed, max_embed_tokens=512)
    report = bench.benchmark(
        docs_or_paths=[doc_file],
        candidate_recipes=["baseline_ir_atomic", "multimodal_hybrid", "table_heavy_spec"],
        max_queries_per_modality=1,
        synthesize_with_llm=False,
    )
    assert len(report.results) == 3
    assert len(report.queries) >= 4
    assert report.dataset_summary["retrieval_evaluated"] is True
    by_name = {r.recipe_name: r for r in report.results}
    assert by_name["multimodal_hybrid"].ast_valid_code_ratio == 1.0
    assert by_name["multimodal_hybrid"].structural_score > by_name["baseline_ir_atomic"].structural_score

    # 四通道多索引分流
    router = MultiIndexChunkRouter(vector_max_tokens=140, graph_max_tokens=512, graph_overlap_tokens=64)
    views = router.route(SAMPLE_MULTIMODAL_MIXED_MD)
    assert len(views.vector_bm25_chunks) >= 3
    assert len(views.graph_chunks) >= 1 and all(c.metadata.chunk_role == "graph_window" for c in views.graph_chunks)
    assert views.doc_summary_chunk is not None and views.doc_summary_chunk.metadata.chunk_role == "doc_summary"
    assert len(views.vision_assets) >= 1


# ==================== 8. IngestionPipeline 端到端闭环（纯内存 Stub Store）与 CLI ====================


def test_ingestion_pipeline_idempotency_parent_resolve_strict_gate_and_cli(tmp_path: Path) -> None:
    """使用内存 VectorStoreProtocol + DocStore Stub 测通幂等覆盖、参考文献隔离、父块回查、严格门禁与 CLI。"""
    md_file = tmp_path / "demo_paper.md"
    cl_file = tmp_path / "demo_paper.content_list.json"
    md_file.write_text(
        "---\ndoc_id: paper_ddpm_01\nfile_name: demo_paper.pdf\ndoc_type: pdf\nversion: v2\n---\n\n"
        "# 1. 扩散模型原理\n\nDDPM 通过前向加噪与反向去噪学习数据分布，核心指标 FID 达到 3.17。\n\n"
        "## References\n\n[1] DDPM FID 3.17 参考文献列表干扰条目。\n",
        encoding="utf-8",
    )
    cl_file.write_text(
        json.dumps(
            {
                "doc_id": "paper_ddpm_01",
                "file_name": "demo_paper.pdf",
                "doc_type": "pdf",
                "blocks": [
                    {
                        "block_id": "p1_h1",
                        "type": "heading",
                        "heading_level": 1,
                        "page_num": 1,
                        "md_source_map": [8, 8],
                        "pdf_source_map": [{"page_idx": 0, "bbox": [50.0, 50.0, 300.0, 70.0]}],
                        "text": "# 1. 扩散模型原理",
                    },
                    {
                        "block_id": "p1_t1",
                        "type": "text",
                        "page_num": 1,
                        "md_source_map": [10, 10],
                        "pdf_source_map": [{"page_idx": 0, "bbox": [50.0, 80.0, 480.0, 130.0]}],
                        "text": "DDPM 通过前向加噪与反向去噪学习数据分布，核心指标 FID 达到 3.17。",
                    },
                    {"block_id": "p2_ref_h", "type": "heading", "heading_level": 2, "page_num": 2, "md_source_map": [12, 12], "text": "## References"},
                    {"block_id": "p2_ref_1", "type": "reference_list", "page_num": 2, "md_source_map": [14, 14], "text": "[1] DDPM FID 3.17 参考文献列表干扰条目。"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1. 文档级幂等覆盖 + 参考文献隔离 + 业务标签过滤 + PDF bbox 溯源
    vec_store = InMemoryVectorStoreStub()
    doc_store = InMemoryDocStoreStub()
    model_cli = MockModelClient(embed_fn=_mock_embed_fn)
    pipe = IngestionPipeline(vector_store=vec_store, doc_store=doc_store, model_client=model_cli)
    try:
        r1 = pipe.ingest_document(md_file, strategy="ir_rechunk", labels={"dept": "AI"})
        first_cnt = vec_store.count()
        r2 = pipe.ingest_document(md_file, strategy="ir_rechunk", labels={"dept": "AI"})
        assert vec_store.count() == first_cnt
        assert r1["isolated_aux_chunks"] >= 1 and r2["pdf_bbox_chunks"] >= 1
        assert len(pipe.list_documents()) == 1

        hits_clean = pipe.search("DDPM 核心指标 FID", top_k=5, labels_filter={"dept": "AI"})
        assert len(hits_clean) >= 1 and all(h.chunk_role != "reference" for h in hits_clean)
        assert len(hits_clean[0].pdf_source_map) >= 1
        assert pipe.search("DDPM 核心指标 FID", top_k=5, labels_filter={"dept": "Finance"}) == []

        hits_with_ref = pipe.search("DDPM 核心指标 FID", top_k=5, exclude_roles=())
        assert any(h.chunk_role == "reference" for h in hits_with_ref)
    finally:
        pipe.close()
    assert vec_store.closed and doc_store.closed

    # 2. ParentChild 双库自动分流 + DocStore 父块回查
    pc_pipe = IngestionPipeline(
        vector_store=InMemoryVectorStoreStub(),
        doc_store=InMemoryDocStoreStub(),
        embed_fn=_mock_embed_fn,
    )
    pc_receipt = pc_pipe.ingest_document(
        SAMPLE_GOVERNED_MD,
        strategy="parent_child",
        strategy_kwargs={"parent_max_tokens": 220, "child_max_tokens": 70},
    )
    assert pc_receipt["docstore_parents"] >= 2 and pc_receipt["vector_chunks"] >= pc_receipt["docstore_parents"]
    pc_hits = pc_pipe.search("SVC-05 赔付比例是多少", top_k=3)
    assert len(pc_hits) >= 1 and pc_hits[0].resolved_from_docstore is True

    # 3. LateChunking 后池化自动路由 + auto_profile 自动画像驱动入库
    late_pipe = IngestionPipeline(
        vector_store=InMemoryVectorStoreStub(),
        doc_store=InMemoryDocStoreStub(),
        embed_fn=_mock_embed_fn,
    )
    late_receipt = late_pipe.ingest_document(md_file, strategy="late_chunking_approx")
    assert late_receipt["encoding_mode"] == "api_contextual_pooling"

    auto_pipe = IngestionPipeline(
        vector_store=InMemoryVectorStoreStub(),
        doc_store=InMemoryDocStoreStub(),
        embed_fn=_mm_mock_embed,
    )
    mm_file = tmp_path / "mm_doc.md"
    mm_file.write_text(SAMPLE_MULTIMODAL_MIXED_MD, encoding="utf-8")
    auto_receipt = auto_pipe.ingest_document(mm_file, auto_profile=True, strict_gate=True)
    assert auto_receipt["validation"]["passed"] is True
    assert "hybrid_modal:" in auto_receipt["strategy"]

    # 4. 严格门禁失败必须抛出 ValidationFailedError（构造未闭合围栏的强制损坏输入，用 fixed_token 切开）
    broken_fence_doc = "```python\n" + "\n".join(f"x_{i} = {i} * 2" for i in range(120)) + "\n```"
    with pytest.raises(ValidationFailedError) as gate_exc:
        auto_pipe.prepare_bundle(broken_fence_doc, strategy="fixed_token", strategy_kwargs={"max_tokens": 40}, strict_gate=True)
    assert gate_exc.value.code == "chunk_validation_failed"

    # 5. CLI 离线子命令验证（list / profile / benchmark --structural-only / chunk）
    cli_recipe_out = tmp_path / "cli_profile_recipe.json"
    cli_bench_out = tmp_path / "cli_bench_winner.json"
    cli_chunk_out = tmp_path / "cli_chunk_bundle.json"
    assert cli_main(["list"]) == 0
    assert cli_main(["profile", "--input", str(mm_file), "--output", str(cli_recipe_out)]) == 0
    assert cli_recipe_out.is_file()
    assert cli_main(["benchmark", "--input", str(mm_file), "--structural-only", "--output", str(cli_bench_out)]) == 0
    assert cli_bench_out.is_file()
    assert cli_main(["chunk", "--recipe", str(cli_bench_out), "--input", str(mm_file), "--output", str(cli_chunk_out)]) == 0
    assert cli_chunk_out.is_file()
    assert cli_main(["chunk", "--auto-profile", "--input", str(mm_file)]) == 0
    assert cli_main(["chunk", "--strategy", "ir_rechunk", "--input", str(md_file)]) == 0
