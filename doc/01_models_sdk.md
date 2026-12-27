# OmniLoom 大模型通用 API 高可用调用 SDK（`omniloom.models`）开发手册

`omniloom.models` 是 OmniLoom 的模型调用基础设施层，面向真实生产环境的 RAG 与 Agent 系统提供统一、高可用、可观测、可离线测试的同步与异步客户端，以及独立命令行工具 `omniloom-llm`。

## 1. 定位与架构总览

本模块围绕三类主流接口做边界清晰、零私有协议污染的工程封装：

1. **大语言模型（LLM）与多模态视觉模型（VLM）**：严格遵循 **OpenAI 兼容协议**（`POST /chat/completions`），天然支持 DeepSeek、OpenAI、OneAPI、NewAPI、vLLM、SGLang 等任意兼容网关与中转站，**不兼容 Anthropic 私有协议**。
2. **向量化（Embedding）与精排（Reranker）**：专属适配 **硅基流动（SiliconFlow）** 平台（`POST /v1/embeddings` 与 `POST /v1/rerank`），完整支持 MRL 变维输出、检索指令前缀、分批 `index` 严格保序、`float64` 精确 L2 归一化，以及原生视觉多模态检索（内置 `image_tokens > 0` 熔断校验）。
3. **文档版面与 OCR 解析**：专属适配 **百度 PaddleOCR 官方异步作业 API**（`/api/v2/ocr/jobs`），支持本地 PDF/图片上传与公网 URL 提交，内置队列满（`code=10010`）或长排队超时自动平滑降级至 `PP-StructureV3`。

### 高可用请求处理链路

```mermaid
flowchart LR
    A["调用方 / CLI"] --> B["脱敏日志 RedactingLogger"]
    B --> C["原子磁盘缓存 DiskResponseCache"]
    C -->|未命中| D["预算保险丝 BudgetGuard"]
    D --> E["双令牌桶限流 DualTokenBucketRateLimiter"]
    E --> F["多端点故障转移池 EndpointPool"]
    F --> G["智能重试+预算 RetryPolicy / RetryBudget"]
    G --> H["三态单探针熔断器 CircuitBreaker"]
    H --> I["连接池传输层 Sync/Async HTTPTransport"]
    I --> J["OpenAI 兼容 / SiliconFlow / PaddleOCR"]
    I -.->|流式阶段二| K["IncrementalSSEParser + StreamHandle 自动结账"]
```

---

## 2. 环境准备与 `.env` 配置指南

### 2.1 生成与校验 `.env`

安装 `omniloom` 后，可以在项目根目录直接执行脚手架命令生成配置模板（若 `.env` 已存在，默认不会覆盖，避免误删现有密钥）：

```bash
# 在当前工作目录生成 .env 配置模板（默认跳过已存在文件）
omniloom-llm init-env

# 脱敏诊断当前环境变量和 .env 加载状态（绝不输出明文密钥）
omniloom-llm doctor

# 可选：向当前配置的 LLM 端点发起一次最小连通性探针
omniloom-llm doctor --ping
```

> 安全提醒：请务必将 `.env` 加入 `.gitignore`，严禁把真实 API Key 提交至代码仓库。SDK 内部所有密钥均封装在 `SecretStr` 容器中，打印、`repr` 与日志输出永远自动脱敏（如 `sk-a****9f`）。

### 2.2 环境变量完整说明

`OmniLoomConfig.from_env()` 按「**系统环境变量 > 显式 `env_file` 或当前目录 `.env` > 内置默认值**」的优先级加载配置，并支持延迟按需校验（例如只调用硅基流动时，无需配置 LLM 或 PaddleOCR 密钥）。

| 分组 | 环境变量名 | 兼容别名 | 说明与默认值 |
| --- | --- | --- | --- |
| LLM | `OMNILOOM_LLM_API_KEY` | `DEEPSEEK_API_KEY`, `OPENAI_API_KEY` | OpenAI 兼容语言模型密钥 |
| LLM | `OMNILOOM_LLM_BASE_URL` | `DEEPSEEK_BASE_URL`, `OPENAI_BASE_URL` | 网关 Base URL（如 `https://api.deepseek.com` 或 `https://api.openai.com/v1`） |
| LLM | `OMNILOOM_LLM_MODEL` | `DEEPSEEK_LLM_MODEL`, `LLM_MODEL` | 默认主力语言模型名 |
| LLM 多端点 | `OMNILOOM_LLM_FALLBACK_URLS` | — | 逗号分隔的备用端点 Base URL 列表 |
| LLM 多端点 | `OMNILOOM_LLM_FALLBACK_KEYS` | — | 逗号分隔的备用端点密钥（缺省复用主密钥） |
| LLM 多端点 | `OMNILOOM_LLM_FALLBACK_MODELS` | — | 逗号分隔的备用端点模型名（缺省复用主模型） |
| VLM | `OMNILOOM_VLM_API_KEY` | 未设则复用 LLM 密钥 | 多模态视觉模型密钥 |
| VLM | `OMNILOOM_VLM_BASE_URL` | 未设则复用 LLM 地址 | 多模态视觉模型 Base URL |
| VLM | `OMNILOOM_VLM_MODEL` | `DEEPSEEK_VLM_MODEL`, `VLM_MODEL` | 默认视觉模型名（如 `deepseek-flash`） |
| SiliconFlow | `SILICONFLOW_API_KEY` | `OMNILOOM_SILICONFLOW_API_KEY` | 硅基流动平台 API Key |
| SiliconFlow | `SILICONFLOW_BASE_URL` | `OMNILOOM_SILICONFLOW_BASE_URL` | 默认 `https://api.siliconflow.cn/v1` |
| SiliconFlow | `EMBEDDING_MODEL` | `OMNILOOM_EMBEDDING_MODEL` | 默认 `Qwen/Qwen3-Embedding-8B` |
| SiliconFlow | `RERANKER_MODEL` | `OMNILOOM_RERANKER_MODEL` | 默认 `Qwen/Qwen3-Reranker-8B` |
| PaddleOCR | `PADDLE_OCR_TOKEN` | `OMNILOOM_PADDLE_OCR_TOKEN` | 百度 PaddleOCR 官方访问令牌 |
| PaddleOCR | `PADDLE_OCR_JOB_URL` | `OMNILOOM_PADDLE_OCR_JOB_URL` | 默认 `https://paddleocr.aistudio-app.com/api/v2/ocr/jobs` |
| PaddleOCR | `PADDLE_OCR_VL_MODEL` | — | 默认主解析模型 `PaddleOCR-VL-1.8` |
| PaddleOCR | `PADDLE_STRUCTURE_MODEL` | — | 默认降级版面模型 `PP-StructureV3` |
| 高可用治理 | `OMNILOOM_TIMEOUT` | — | 单次请求读取超时秒数，默认 `120.0` |
| 高可用治理 | `OMNILOOM_CONNECT_TIMEOUT` | — | TCP/TLS 建连超时秒数，默认 `15.0` |
| 高可用治理 | `OMNILOOM_MAX_RETRIES` | — | 可重试故障最大重试次数，默认 `3` |
| 高可用治理 | `OMNILOOM_RPM_LIMIT` | — | 每分钟请求数上限，`0` 表示不限制 |
| 高可用治理 | `OMNILOOM_TPM_LIMIT` | — | 每分钟 Token 上限，`0` 表示不限制 |
| 高可用治理 | `OMNILOOM_BUDGET_USD` | — | 成本预算保险丝上限（美元），未设表示不限制 |
| 高可用治理 | `OMNILOOM_CACHE_DIR` | — | 开启原子磁盘响应缓存的目录路径 |

若当前工程尚未创建 `.env` 且未设置对应环境变量，调用相关方法时会立即抛出 `omniloom.errors.ConfigurationError`，并给出可直接执行的中文修复引导。

---

## 3. 快速上手示例

### 3.1 同步对话、流式输出（含提前 `break` 自动结账）与 Prefix Caching

```python
from omniloom.models import OmniModelClient

# 使用 with 上下文管理器确保退出时自动释放内部 HTTP 连接池
with OmniModelClient() as client:
    # 1. 普通同步对话（DeepSeek 模型默认关闭思考模式，按需 enable_thinking=True 开启）
    resp = client.chat(
        messages=[{"role": "user", "content": "用一句话说明什么是混合检索？"}],
        temperature=0.0,
        max_tokens=256,
        enable_thinking=False,
    )
    print(f"[{resp.model}] {resp.content}")
    print(f"Token={resp.total_tokens}, 费用=${resp.cost_usd:.6f}, 耗时={resp.latency_ms:.1f}ms")

    # 2. 两阶段高可用流式输出：建连失败自动重试，中途 break 退出 with 依然准确结账与校正 TPM
    with client.stream_chat(
        messages=[{"role": "user", "content": "请分点介绍向量检索的优化方向。"}],
        max_tokens=512,
    ) as stream:
        for idx, chunk in enumerate(stream):
            print(chunk.content, end="", flush=True)
            if idx >= 10:
                break  # 提前中止也保证关闭连接、估算已消费 Token 并记录到账本
    print("\n流式结账摘要：", stream.outcome.cancelled, stream.outcome.completion_tokens)

    # 3. DeepSeek Prefix Caching 观测（自动绕过本地磁盘缓存以观测上游真实前缀命中率）
    long_system = "你是企业研发助手。" + "规则条目示例。" * 300
    r1 = client.llm_cached_chat(long_system, "请复述你的角色定位。")
    r2 = client.llm_cached_chat(long_system, "你的回答应该遵循什么风格？")
    print("第二次缓存命中率(%)：", r2["cache_hit_rate_pct"])

    # 查看完整会话账本
    print("累计账本：", client.ledger_summary())
```

### 3.2 多模态视觉理解（VLM 单图与多图联合推理）

```python
from omniloom.models import OmniModelClient

with OmniModelClient() as client:
    # 单张本地图片（也支持公网 URL、data URI 或原始 bytes）
    res = client.chat_with_image(
        prompt="提取图表中的峰值指标和对应年份。",
        image="assets/revenue_chart.png",
        max_tokens=512,
    )
    print(res.content)

    # 多图跨页联合推理（自动为每张图插入【图像 1】【图像 2】索引标签防混淆）
    multi = client.chat_with_images(
        prompt="对比两页表格中的研发费用变化趋势。",
        images=["assets/page_1.png", "assets/page_2.png"],
        system_prompt="你是一位财务分析师，请只依据图片中可见的数字作答。",
    )
    print(multi.content)
```

### 3.3 硅基流动 Embedding / Reranker 与原生 VL 视觉检索

```python
from omniloom.models import OmniModelClient, cosine_similarity

with OmniModelClient() as client:
    # 1. 文本向量化（MRL 512 维 + 检索指令前缀 + 严格 index 保序 + float64 L2 归一化）
    docs = [
        "NT-X800-Pro 故障码 ERR-4092 代表冷却液温度传感器断路，需检查 J4 线束。",
        "公司差旅住宿标准为一线城市每晚不超过 600 元。",
    ]
    vecs = client.embed_texts(
        docs,
        dimensions=512,
        normalize=True,
        instruction="为工业设备故障检索生成语义向量",
    )
    print("向量矩阵形状：", vecs.shape, vecs.dtype)
    print("两条文本余弦相似度：", float(cosine_similarity(vecs[0], vecs[1:2])[0]))

    # 2. 文本交叉精排
    ranked = client.rerank(
        query="ERR-4092 报错怎么排查？",
        documents=docs,
        top_n=2,
    )
    for item in ranked:
        print(f"idx={item.index} score={item.score:.4f} text={item.document}")

    # 3. 原生多模态 VL 图像嵌入与视觉精排（内置 image_tokens > 0 熔断校验，严防静默吞图）
    img_vecs, img_tokens = client.embed_images(
        ["assets/page_1.png", "assets/page_2.png"],
        model="Qwen/Qwen3-VL-Embedding-8B",
        dimensions=512,
        verify_image_tokens=True,
    )
    vl_ranked = client.rerank_images(
        query="哪一页包含柱状图？",
        images=["assets/page_1.png", "assets/page_2.png"],
        model="Qwen/Qwen3-VL-Reranker-8B",
        verify_image_tokens=True,
    )
    print("图像视觉 Token 消耗：", img_tokens, "视觉精排 Top1：", vl_ranked[0])
```

### 3.4 百度 PaddleOCR 官方异步作业解析

```python
from omniloom.models import OmniModelClient

with OmniModelClient() as client:
    # 主模型默认 PaddleOCR-VL-1.8；遇队列满(10010)或 pending 超 25 秒自动平滑降级 PP-StructureV3
    ocr_res = client.parse_with_paddle_ocr(
        "docs/scan_report.pdf",
        output_dir="./ocr_pages",
        poll_interval_s=3.0,
        pending_fallback_s=25.0,
        max_wait_s=180.0,
    )
    print(f"实际模型={ocr_res.model}, 是否触发降级={ocr_res.fallback_triggered}, 页数={len(ocr_res.pages)}")
    print(ocr_res.full_markdown[:500])
```

### 3.5 多轮对话管理（滑窗自动截断 + 空回复防御 + JSON 持久化）

```python
from omniloom.models import Conversation, OmniModelClient

with OmniModelClient() as client:
    conv = client.conversation(
        system_prompt="你是简洁的技术顾问。",
        max_turns=5,              # 最多保留最近 5 轮（始终钉住 system_prompt）
        max_tokens_budget=4000,   # 同时约束估算 Token 预算
        strict_empty_reply=True,  # 遇到空回复主动报错并回滚未配对 user 消息
    )
    r1 = conv.send("Python 里的 contextvars 用来解决什么问题？")
    r2 = conv.send("它和 threading.local 的核心区别是什么？")
    print(r2.content)

    # 持久化与跨进程恢复
    saved_json = conv.to_json()
    restored = Conversation.from_json(saved_json, client=client)
```

---

## 4. 核心 API 详细参考

### 4.1 `OmniModelClient`（同步主门面）

严格实现 `omniloom.contracts.ModelClientProtocol`，可直接注入到 OmniLoom 的 `governance`、`chunking`、`pipeline` 等上层子模块。

#### 构造函数

```python
OmniModelClient(
    config: OmniLoomConfig | None = None,
    *,
    env_file: str | Path | None = None,
    clock: Clock | None = None,
    transport: SyncHTTPTransport | None = None,
    pricing: PricingRegistry | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: DualTokenBucketRateLimiter | None = None,
    budget_guard: BudgetGuard | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    retry_policy: RetryPolicy | None = None,
    ledger: UsageLedger | None = None,
    logger: RedactingLogger | None = None,
    endpoint_strategy: str = "priority",
    **config_overrides: Any,
)
```

> 连接池复用说明：如果通过 `transport=shared_transport` 注入了外部连接池，调用 `client.close()` 或退出 `with client:` 时**不会**误关该外部连接池，保障多客户端安全复用。

#### 公开方法清单

| 方法 | 核心参数 | 返回值 | 说明 |
| --- | --- | --- | --- |
| `chat(...)` | `messages`, `model=None`, `temperature=0.0`, `max_tokens=1024`, `enable_thinking=False`, `response_format=None`, `tools=None`, `extra_body=None`, `use_cache=True` | `ChatResponse` | OpenAI 兼容同步对话 |
| `stream_chat(...)` | `messages`, `model=None`, `temperature=0.0`, `max_tokens=1024`, `enable_thinking=False`, `tools=None`, `extra_body=None` | `StreamHandle` | 两阶段高可用流式对话，支持 `with` 自动结账 |
| `chat_with_image(...)` | `prompt`, `image` (`str \| Path \| bytes`), `model=None`, `temperature=0.0`, `max_tokens=1024`, `enable_thinking=False`, `system_prompt=None` | `ChatResponse` | 单图多模态视觉理解 |
| `chat_with_images(...)` | `prompt`, `images`, `model=None`, `temperature=0.0`, `max_tokens=1024`, `enable_thinking=False`, `system_prompt=None`, `max_side=None` | `ChatResponse` | 多图跨页联合视觉理解 |
| `llm_text(...)` | `system_prompt`, `user_prompt`, `temperature=0.0`, `max_tokens=768`, `model=None` | `str` | 单轮问答快捷返回纯文本 |
| `llm_cached_chat(...)` | `system_prompt`, `user_prompt`, `temperature=0.0`, `max_tokens=512`, `model=None` | `dict[str, Any]` | Prefix Caching 观测便捷接口 |
| `embed_texts(...)` | `texts`, `batch_size=16`, `dimensions=None`, `normalize=True`, `model=None`, `instruction=None` | `np.ndarray` (`float32`) | 硅基流动文本向量化 |
| `embed_images(...)` | `images`, `model="Qwen/Qwen3-VL-Embedding-8B"`, `dimensions=None`, `normalize=True`, `batch_size=1`, `max_side=1280`, `verify_image_tokens=True` | `tuple[np.ndarray, list[int]]` | 硅基流动原生视觉向量化（含 `image_tokens > 0` 校验） |
| `rerank(...)` | `query`, `documents`, `top_n=5`, `model=None`, `return_documents=True` | `list[RerankItem]` | 硅基流动文本交叉精排 |
| `rerank_images(...)` | `query`, `images`, `model="Qwen/Qwen3-VL-Reranker-8B"`, `top_n=None`, `max_side=1280`, `verify_image_tokens=True` | `list[RerankItem]` | 硅基流动原生视觉精排（含 `image_tokens > 0` 校验） |
| `parse_with_paddle_ocr(...)` | `file_path_or_url`, `model=None`, `fallback_model=None`, `output_dir=None`, `poll_interval_s=3.0`, `pending_fallback_s=25.0`, `max_wait_s=180.0` | `OCRResult` | 百度 PaddleOCR 异步解析与自动降级 |
| `batch_chat(...)` | `message_batches`, `max_workers=4`, `raise_on_error=False`, `**chat_kwargs` | `list[BatchItemResult[ChatResponse]]` | 线程池并发批量对话（传播 `contextvars`、保序、不吞异常） |
| `conversation(...)` | `system_prompt=None`, `max_turns=None`, `max_tokens_budget=None`, `model=None`, `strict_empty_reply=False` | `Conversation` | 创建绑定的多轮对话管理器 |
| `ledger_summary()` | 无 | `dict[str, Any]` | 返回调用次数、缓存命中率、视觉 Token 与 USD 总费用 |
| `close()` | 无 | `None` | 释放自持 HTTP 连接池 |

### 4.2 `AsyncOmniModelClient`（异步主门面）

基于 `httpx.AsyncClient` 连接池，推荐在 FastAPI、高并发批量评测与 Agent 并行工具调用中使用：

| 异步方法 | 返回值 | 说明 |
| --- | --- | --- |
| `await achat(...)` | `ChatResponse` | 异步对话（完整复用重试、熔断、限流、预算与缓存） |
| `await astream_chat(...)` | `AsyncStreamHandle` | 异步两阶段流式对话（支持 `async with` 提前 `break` 结账） |
| `await achat_with_image(...)` / `achat_with_images(...)` | `ChatResponse` | 异步单图 / 多图视觉理解 |
| `await aembed_texts(...)` | `np.ndarray` | 异步硅基流动文本向量化 |
| `await arerank(...)` | `list[RerankItem]` | 异步硅基流动交叉精排 |
| `await abatch_chat(message_batches, max_concurrency=8, raise_on_error=False, **chat_kwargs)` | `list[BatchItemResult[ChatResponse]]` | 基于 `asyncio.Semaphore` 信号量限流的保序批量并发 |
| `await aclose()` | `None` | 关闭底层异步连接池（建议使用 `async with`） |

### 4.3 共享返回值对象

- **`ChatResponse`**：`content`, `model`, `latency_ms`, `reasoning_content`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_hit_tokens`, `cache_miss_tokens`, `cost_usd`, `finish_reason`, `request_id`, `cached`, `raw`
- **`StreamChunk`**：`content`, `reasoning_content`, `model`, `finish_reason`, `index`, `usage`, `request_id`, `raw`
- **`StreamOutcome`**：`content`, `reasoning_content`, `model`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_hit_tokens`, `cache_miss_tokens`, `cost_usd`, `latency_ms`, `ttft_ms`, `completed`, `cancelled`, `error`, `chunk_count`, `request_id`, `usage_estimated`，提供 `.to_chat_response()`
- **`RerankItem`**：`index`, `score`, `document`（同时支持属性 `.score` 与字典 `item["score"]` 访问）
- **`OCRResult`**：`model`, `full_markdown`, `pages`, `job_id`, `elapsed_ms`, `fallback_triggered`, `raw_jsonl_url`, `meta`（同时支持属性与字典风格读取）
- **`BatchItemResult[R]`**：`index`, `ok`, `value`, `error`, `latency_ms`，提供 `.unwrap()`

### 4.4 异常体系与捕获指南

所有异常均继承自 `omniloom.errors.OmniLoomError`，携带结构化属性（`code` / `status_code` / `retryable` / `provider` / `request_id` / `details`）并提供 `.to_dict()`。

| 异常类 | HTTP/触发场景 | `retryable` | 处理建议 |
| --- | --- | --- | --- |
| `ConfigurationError` | 缺少 `.env` 或必填密钥 | `False` | 运行 `omniloom-llm init-env` 并补齐密钥 |
| `OptionalDependencyError` | 缺少可选扩展（如 `pillow`） | `False` | 按报错提示执行 `pip install "omniloom[<extra>]"` |
| `AuthenticationError` | HTTP 401 / 403 | `False` | 检查 API Key 有效性或账号模型权限 |
| `InvalidRequestError` | HTTP 400 / 404 / 422 / `zero_image_tokens` | `False` | 检查模型名、参数格式或 VL 图像载荷 |
| `RateLimitError` | HTTP 429（携带 `.retry_after`） | `True` | SDK 自动按 `Retry-After` 退避重试，可适当降低并发或配置 `rpm_limit` |
| `ModelTimeoutError` | 建连或读取超时 / HTTP 408 | `True` | SDK 自动重试，可适当调大 `OMNILOOM_TIMEOUT` |
| `ConnectionAPIError` | DNS / TCP / TLS 断开 | `True` | SDK 自动重试或切换备用端点 |
| `ServerAPIError` | HTTP 5xx | `True` | SDK 自动重试、触发熔断或故障转移 |
| `CircuitOpenError` | 熔断器处于 `OPEN` 或 `HALF_OPEN` 已有探针 | `False` | 快速失败保护上游，等待冷却或切换到备用节点 |
| `BudgetExceededError` | 累计消费达到 `budget_limit_usd` | `False` | 检查 `.spent_usd` / `.limit_usd` 并评估预算策略 |
| `AllEndpointsFailedError` | 多端点故障转移池全部失败 | `False` | 查看 `.errors` 列表中每个端点的独立失败原因 |
| `OCRJobError` | PaddleOCR 作业失败或超时 | 视情况 | 检查 `.job_id` 与源文件格式是否损坏 |

---

## 5. 生产级高可用进阶实践

### 5.1 全套高可用配置：多端点故障转移 + 双令牌桶 + 成本保险丝 + 原子磁盘缓存

```python
from omniloom.config import EndpointConfig, OmniLoomConfig, SecretStr
from omniloom.errors import AllEndpointsFailedError, BudgetExceededError
from omniloom.models import ModelPrice, OmniModelClient, PricingRegistry

cfg = OmniLoomConfig.from_env(
    max_retries=3,
    rpm_limit=60,
    tpm_limit=120_000,
    budget_limit_usd=5.0,
    cache_dir=".omniloom_cache",
    circuit_failure_threshold=5,
    circuit_recovery_timeout=30.0,
    llm_fallbacks=[
        EndpointConfig(
            name="backup-gateway",
            base_url="https://backup.example.com/v1",
            api_key=SecretStr("sk-backup-key"),
            model="deepseek-v4-pro",
        )
    ],
)

# 按需覆盖私有中转站或自建模型单价
pricing = PricingRegistry()
pricing.register("deepseek-v4-pro", ModelPrice(input_per_1m=0.28, output_per_1m=1.12, cached_input_per_1m=0.07))

with OmniModelClient(config=cfg, pricing=pricing, endpoint_strategy="priority") as client:
    try:
        resp = client.chat([{"role": "user", "content": "输出生产上线检查清单"}], temperature=0.0)
        print(resp.content)
        print("端点健康快照：", client.endpoint_pool.health_snapshot())
    except BudgetExceededError as exc:
        print(f"已触发预算上限：已花 ${exc.spent_usd:.4f} / 上限 ${exc.limit_usd:.4f}")
    except AllEndpointsFailedError as exc:
        print("所有端点均失败：", [type(e).__name__ for e in exc.errors])
```

### 5.2 并发批量执行与 `contextvars` 跨线程作用域账本

使用 `ledger_scope()` 可以在并发多线程任务中独立统计某一次业务请求（或单个评测实验）消耗的精确 Token 与费用，不受全局共享客户端上其他并发任务的干扰：

```python
from omniloom.models import OmniModelClient, ledger_scope

with OmniModelClient() as client:
    prompts = [
        [{"role": "user", "content": "用一句话解释 BM25"}],
        [{"role": "user", "content": "用一句话解释 HNSW"}],
        [{"role": "user", "content": "用一句话解释 RRF 融合"}],
    ]
    # BatchExecutor 会自动通过 contextvars.copy_context() 将作用域账本传播到所有工作线程
    with ledger_scope() as task_ledger:
        results = client.batch_chat(prompts, max_workers=3, raise_on_error=False)

    for item in results:
        if item.ok:
            print(f"[#{item.index} OK] {item.value.content[:60]}")
        else:
            print(f"[#{item.index} ERR] {type(item.error).__name__}: {item.error}")

    print("本次批量任务独立账本：", task_ledger.summary())
```

### 5.3 异步高并发批量（`AsyncOmniModelClient`）

```python
import asyncio
from omniloom.models import AsyncOmniModelClient


async def main() -> None:
    async with AsyncOmniModelClient() as aclient:
        batches = [[{"role": "user", "content": f"简述 RAG 模块 #{i}"}] for i in range(6)]
        # 使用 asyncio.Semaphore 严格限制最大并发数为 3，返回结果严格按输入顺序排列
        results = await aclient.abatch_chat(batches, max_concurrency=3, max_tokens=128)
        for item in results:
            if item.ok and item.value is not None:
                print(item.index, item.value.content[:40])
        print("异步账本：", aclient.ledger_summary())


asyncio.run(main())
```

### 5.4 零成本毫秒级离线单测（`MockOpenAIServer` + `FakeClock`）

在编写业务代码或 CI 自动化测试时，可直接组合 `MockOpenAIServer` 故障注入与 `FakeClock` 虚拟时钟，无需消耗任何真实 API 费用，也无需真实等待退避休眠：

```python
from omniloom.config import OmniLoomConfig, SecretStr
from omniloom.models import FakeClock, MockOpenAIServer, MockRule, OmniModelClient

with MockOpenAIServer() as srv:
    # 注入故障脚本：第 1 次返回 429 并要求等待 3 秒，第 2 次返回 200
    srv.enqueue_rules(
        MockRule(path_contains="/chat/completions", status_code=429, retry_after="3.0"),
        MockRule(path_contains="/chat/completions", status_code=200, content="离线单测通过"),
    )
    clock = FakeClock()
    cfg = OmniLoomConfig(
        llm_api_key=SecretStr("sk-mock-000000"),
        llm_base_url=srv.base_url,
        llm_model="deepseek-v4-pro",
        max_retries=2,
    )
    with OmniModelClient(config=cfg, clock=clock) as client:
        resp = client.chat([{"role": "user", "content": "测试重试"}])
        assert resp.content == "离线单测通过"
        assert clock.sleep_calls == [3.0]  # 0 毫秒真实等待，100% 确定性断言！
```

---

## 6. 命令行工具 `omniloom-llm` 完整参考

安装后自动注册 `omniloom-llm` 入口，所有子命令均支持 `--env-file <path>` 显式指定环境文件以及 `--json` 机器可读输出。

### 6.1 初始化与诊断

```bash
# 生成 .env 模板（已存在时默认跳过；传入 --force 才会覆盖）
omniloom-llm init-env

# 生成到指定路径
omniloom-llm init-env --output .env.local

# 脱敏诊断当前配置（含 JSON 输出与真实连通性探针）
omniloom-llm doctor
omniloom-llm doctor --json
omniloom-llm doctor --env-file ./.env --ping
```

### 6.2 对话与流式思考（`chat`）

```bash
# 普通问答
omniloom-llm chat "请用三句话介绍 HNSW 向量索引原理。"

# 开启流式增量输出与深度思考模式
omniloom-llm chat "比较 IVF-PQ 与 HNSW 在千万级向量下的内存占用" --stream --thinking

# 附带系统提示词并以 JSON 结构化输出（包含 Token 与成本统计）
omniloom-llm chat "给出 Python 连接池最佳实践" --system "你是资深后端架构师" --max-tokens 512 --json
```

### 6.3 多模态读图（`vlm`）

```bash
# 单图提问
omniloom-llm vlm "总结图中的架构组件" --image ./arch.png

# 多图联合对比（重复传入 --image）
omniloom-llm vlm "比较两张基准测试图表的吞吐变化" -i ./bench_v1.png -i ./bench_v2.png --json
```

### 6.4 硅基流动文本向量化（`embed`）与交叉精排（`rerank`）

```bash
# 文本向量化并启用 MRL 512 维降维与指令前缀，输出维度、L2 范数与余弦相似度
omniloom-llm embed "工业设备 ERR-4092 故障排查" "冷却液传感器断路检修" --dimensions 512 --instruction "为技术文档检索生成向量"

# 交叉精排候选文档
omniloom-llm rerank \
  --query "设备报错 ERR-4092 怎么处理？" \
  --doc "员工出差高铁二等座按实报销。" \
  --doc "ERR-4092 表示冷却液温度传感器断路，需停机检修 J4 线束。" \
  --doc "2025 年华东区营收同比增长 28%。" \
  --top-n 2
```

### 6.5 百度 PaddleOCR 异步解析（`ocr`）

```bash
# 解析本地 PDF 或扫描图，自动支持拥堵降级 PP-StructureV3，并导出合并 Markdown 及逐页文件
omniloom-llm ocr ./scan.pdf --output ./parsed.md --output-dir ./parsed_pages

# 直接解析公网文件 URL 并以 JSON 输出摘要
omniloom-llm ocr "https://example.com/report.pdf" --pending-fallback 20 --json
```
