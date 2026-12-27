<div align="center">

# OmniLoom

**面向生产级 RAG 与 Agent 应用的一体化 Python 基础设施 SDK**

高可用 OpenAI 兼容模型网关 · 七大异构向量库统一封装 · 16+ 格式文档知识治理 · 16 种多模态切片策略 · 5 个开箱即用 CLI

[![PyPI version](https://img.shields.io/pypi/v/omniloom.svg?color=2563eb)](https://pypi.org/project/omniloom/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a.svg)](./LICENSE)
[![CI](https://github.com/La0bALanG/omniloom/actions/workflows/ci.yml/badge.svg)](https://github.com/La0bALanG/omniloom/actions/workflows/ci.yml)

[快速开始](#-快速开始) · [架构总览](#-架构总览) · [四大子 SDK](#-四大子-sdk-核心能力) · [五大命令行工具](#-五大命令行工具) · [开发手册](#-完整开发文档)

</div>

---

## 为什么做 OmniLoom？

在企业级 RAG 与 Agent 落地中，研发团队往往需要自行拼装四套割裂的底层代码：模型重试与熔断封装、不同向量库彼此不兼容的建表与过滤接口、面对真实科研论文/大体积 PPT/复杂报表频频崩溃的解析脚本，以及缺乏结构保护和质量门禁的文档切片逻辑。

**OmniLoom** 将这四层核心基础设施沉淀为一套**契约统一、模块解耦、可按需安装、可独立调用**的生产级 Python SDK：

- **单一模型调用源**：`governance` 与 `chunking` 直接复用 `omniloom.models`，零重复客户端代码，零密钥硬编码；
- **严格协议边界**：LLM 与 VLM 默认全面兼容 **OpenAI 协议**（DeepSeek / OpenAI / OneAPI / vLLM / 任意中转站），Embedding 与 Reranker 深度适配 **硅基流动（SiliconFlow）**（含 MRL 弹性降维），云端文档 OCR 深度适配 **百度 PaddleOCR 官方异步 API**；
- **引擎一行切换**：统一工厂 `create_vector_store(engine=...)` 覆盖 **Qdrant / Milvus Lite / ChromaDB / LanceDB / FAISS / Redis / NumPy** 七大向量引擎，自带声明式预过滤与 Filtered-ANN 过滤坍塌防护；
- **Python API 与 CLI 对等**：既支持代码集成，也提供总入口 `omniloom` 及四个独立子命令行工具（`omniloom-llm`、`omniloom-vdb`、`omniloom-govern`、`omniloom-chunk`）。

---

## 架构总览

```mermaid
flowchart TB
    Raw["原始异构文档<br/>PDF / DOCX / PPTX / XLSX / HTML / XML / MD / CSV / EPUB / IMG"] --> Gov["omniloom.governance<br/>六阶段全格式知识治理 · omniloom-govern"]
    Gov -->|"同构 Markdown + content_list.json + vision_index.json"| Chunk["omniloom.chunking<br/>5 大家族 16 种切片策略 + 8 项质检门禁 · omniloom-chunk"]
    Models["omniloom.models<br/>高可用 OpenAI 兼容 LLM/VLM + SiliconFlow Emb/Rerank + PaddleOCR<br/>熔断 · 限流 · 预算 · 前缀缓存 · 故障转移 · omniloom-llm"]
    Models -.->|"云端 OCR / VLM / LLM 净化（按需开启）"| Gov
    Models -.->|"Embedding / 语义切分 / Contextual / 命题"| Chunk
    Chunk -->|"VectorRecord + 父块/视觉资产"| Stores["omniloom.stores & omniloom.vectors<br/>Qdrant · Milvus · Chroma · LanceDB · FAISS · Redis · NumPy<br/>SQ8/1-bit BQ 量化 + SQLiteDocStore · omniloom-vdb"]
    Stores -->|"标量预过滤 + Small-to-Big 父块回查"| QA["SiliconFlow Reranker 精排 + OpenAI 兼容 LLM 溯源问答"]
    Models -.->|"Rerank / Chat"| QA
    Master["OmniLoomPipeline & omniloom 总 CLI"] === Gov
    Master === Chunk
    Master === Stores
    Master === Models
```

---

## 安装

要求 **Python >= 3.11**，支持按需轻量化安装或全量安装：

```bash
# 1. 核心基础安装（高可用模型客户端 + NumPy 持久化向量库 + 基础切分）
pip install omniloom

# 2. 按需组合可选扩展（可自由拼接）
pip install "omniloom[gov]"                  # + 16+ 格式全量文档知识治理
pip install "omniloom[qdrant,faiss]"         # + 指定向量库（支持 qdrant/milvus/chroma/lancedb/faiss/redis）
pip install "omniloom[stores]"               # + 全部 7 套向量库驱动
pip install "omniloom[ast,bm25]"             # + Tree-sitter AST 代码切分与中文 BM25

# 3. 全家桶一键安装（国内环境推荐附加清华镜像）
pip install "omniloom[all]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **提示**：如需解析旧版 `.doc/.ppt/.xls` 或使用 PPTX 路线 B 渲染，请确保宿主机已安装 LibreOffice（`soffice` 在 `PATH` 中），可通过 `omniloom doctor` 自动检测。

---

## 快速开始

### 第一步：在你的项目目录初始化 `.env` 环境变量

OmniLoom 不内置任何 API Key。安装后请在**你的工程根目录**运行：

```bash
omniloom init-env
```

编辑生成的 `.env` 文件，填入你自己的模型凭据（请务必将 `.env` 写入 `.gitignore`）：

```dotenv
# OpenAI 兼容协议大语言模型（支持 DeepSeek / OpenAI / OneAPI / vLLM 等任意中转站）
OMNILOOM_LLM_API_KEY=your_openai_compatible_llm_api_key
OMNILOOM_LLM_BASE_URL=https://api.deepseek.com
OMNILOOM_LLM_MODEL=deepseek-v4-pro

# OpenAI 兼容协议多模态视觉模型（留空时自动复用 LLM Key 与 Base URL）
OMNILOOM_VLM_API_KEY=your_openai_compatible_vlm_api_key
OMNILOOM_VLM_BASE_URL=https://api.deepseek.com
OMNILOOM_VLM_MODEL=deepseek-flash

# 硅基流动 SiliconFlow（专属适配 Embedding 与 Reranker）
SILICONFLOW_API_KEY=your_siliconflow_api_key
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
RERANKER_MODEL=Qwen/Qwen3-Reranker-8B

# 百度 PaddleOCR 官方异步 API（专属适配云端 PDF/扫描件版面识别）
PADDLE_OCR_TOKEN=your_paddle_ocr_token
PADDLE_OCR_JOB_URL=https://paddleocr.aistudio-app.com/api/v2/ocr/jobs
PADDLE_OCR_VL_MODEL=PaddleOCR-VL-1.8
```

执行环境体检，确认配置与 7 大向量库驱动均已就绪：

```bash
omniloom doctor
```

### 第二步：5 行代码跑通全栈端到端 RAG

```python
from omniloom.pipeline import OmniLoomPipeline

# 一行切换引擎：qdrant | milvus | faiss | chroma | lancedb | redis | numpy
with OmniLoomPipeline(workspace_dir="./my_kb", vector_engine="qdrant") as pipe:
    # 1. 全格式治理 → 结构感知切分与 8 项质检 → 硅基流动向量化 → 持久化入库
    res = pipe.ingest_file("./docs/paper.pdf", strategy="ir_rechunk", labels={"dept": "research"})
    print(f"入库成功：{res.indexed_vectors} 条向量，质检门禁={'PASS' if res.validation_passed else 'WARN'}")

    # 2. 标签预过滤检索 + 硅基流动 Reranker 交叉精排 + OpenAI 兼容 LLM 溯源问答
    ans = pipe.ask("这篇论文的核心方法与关键结论是什么？", top_k=4, filters={"dept": "research"}, rerank=True)
    print(ans.answer)
    for i, hit in enumerate(ans.hits, 1):
        print(f"  [{i}] {hit.source_name} (p.{hit.page_num}) {hit.section_path} | score={hit.score:.4f}")
```

零密钥快速离线体验（直接运行内置示例脚本）：

```bash
python examples/quickstart_e2e.py
```

---

## 四大子 SDK 核心能力

### 1. 大模型通用高可用 API 客户端（`omniloom.models`）

- **同步与异步双栈**：`OmniModelClient` / `AsyncOmniModelClient` 全面覆盖 Chat（同步/流式/结构化 JSON/Tool Calling）、VLM 多图视觉理解、硅基流动 Embedding（支持 MRL 弹性降维）与 Reranker、百度 PaddleOCR 异步作业轮询与结果解析。
- **生产级高可用内核**：内置 `CircuitBreaker` 滑动窗口熔断、RPM/TPM 双令牌桶限流、指数退避与 `Retry-After` 感知重试、多上游主备自动故障转移（`UpstreamPool`）、SSE 跨包残帧健壮解析、Prefix Caching 命中计量与美元预算守卫（`BudgetGuard`）、中间件链以及本地离线 `MockLLMServer`。

```python
from omniloom.models import OmniModelClient

with OmniModelClient() as client:
    resp = client.chat("用一句话解释 Matryoshka 嵌套降维", temperature=0.0)
    vecs = client.embed(["向量检索", "知识治理"], dimensions=512)
    ranked = client.rerank("什么是缩放点积注意力", ["Softmax(QK^T / sqrt(d_k))V", "Redis 持久化机制"], top_n=1)
```

### 2. 异构向量库统一封装与向量计算（`omniloom.stores` + `omniloom.vectors`）

一套标准契约（`create_collection` / `upsert` / `search` / `delete` / `get` / `collection_info`）横跨七大存储后端：

| 引擎标识 | 底层驱动 | 核心特性 |
| :--- | :--- | :--- |
| `qdrant` | `qdrant-client` | 本地嵌入式与分布式集群，UUID5 稳定主键、Filterable HNSW、可选 1-bit BQ |
| `milvus` | `pymilvus` + `milvus-lite` | 单文件嵌入式与集群兼容，动态 JSON 字段与原生布尔表达式预过滤 |
| `chroma` | `chromadb` | 轻量嵌入式与 HTTP 服务，原生 `where` + `where_document` 双过滤 |
| `lancedb` | `lancedb` | 列式 Arrow/Lance 磁盘原生存储，SQL 预过滤与零拷贝持久化 |
| `faiss` | `faiss-cpu` | Flat / HNSW / IVF 索引 + **Filtered-ANN 过滤坍塌自适应路由防线** |
| `redis` | `redis` | RediSearch 内存低延迟 HNSW/FLAT 向量检索 + TAG/NUMERIC 过滤与 TTL |
| `numpy` | 核心内置 | 零重依赖纯 NumPy + JSON/NPZ 本地持久化引擎，随时开箱兜底 |

配套提供 `MetadataFilter` 声明式组合过滤（`eq`/`ne`/`gt`/`gte`/`lt`/`lte`/`in`/`contains` + `AND`/`OR`）、`omniloom.vectors` 度量与 SQ8 / 1-bit BQ + 过采样重打分算法，以及 `SQLiteDocStore` 父块与视觉资产台账。

### 3. 全格式文档资产知识治理（`omniloom.governance`）

- **16+ 格式全覆盖**：PDF、DOCX/DOC、PPTX/PPT、XLSX/XLS、HTML/HTM、XML、Markdown、CSV/TSV、EPUB、TXT、RTF、图像（PNG/JPG/WebP 等）。
- **六阶段工业流水线**：二进制魔数探测（识破扩展名伪装、拦截 Office 锁文件与零字节损坏件）→ 带超时租约的级联解析路由 → 统一资产池 MD5 去重（含 480 MB+ 超大 PPTX 流式剥离内嵌音视频防 OOM）→ 可选云端 PaddleOCR-VL / VLM 图表增强 / LLM 跨页合表与网页正文净化 → SHA256 精确去重 + SimHash 近重复检测 → 统一收敛为**同构 Markdown + `content_list.json`（双向行号/PDF `bbox` 溯源）+ 可选全页 `vision_index.json`**，并执行自动化质量门禁审计。

### 4. 多模态文档切片与入库（`omniloom.chunking`）

- **5 大家族 16 种完整实现策略**：
  - **规则基线（3）**：`fixed_token`、`recursive_char`（11 级引号感知 + $O(\log L)$ 精确重叠）、`sentence_window`
  - **结构与多模态（4）**：`markdown_hierarchy`、`ast_code`（Tree-sitter cAST）、`ir_rechunk`（双轨 IR 直通 + 零孤儿标题树 + 参考文献/目录分流 + PDF 双向坐标）、`hybrid_modal`（单文档五模态块级异构路由）
  - **语义感知（2）**：`semantic_breakpoint`、`sdpm`（双通语义重连）
  - **层级与多表示（3）**：`parent_child`（Small-to-Big）、`doc_summary`（Map-Reduce 全文摘要）、`multi_representation`（摘要 + 假设性问题代理）
  - **前沿大模型与后池化（4）**：`contextual_retrieval`（Anthropic Prefix Caching）、`agentic_meta`（编号句逻辑断点）、`proposition`（Dense X 原子命题）、`late_chunking_approx`（Jina Late Chunking）
- **三层自动化选型与 8 项质检门禁**：`DocumentProfiler` 自动画像推荐配方、`ChunkStrategyBenchmarker` 多策略对比压测、`validate_chunks()` 8 项结构门禁（代码围栏/公式/表头/长度/空片/重复度等），并直接复用 `omniloom.stores` 与 `SQLiteDocStore` 实现文档级幂等入库。

---

## 五大命令行工具

安装包后即可直接使用统一总命令 `omniloom` 以及 4 个独立子 SDK 命令行工具：

```bash
# 全局总入口（体检、生成 .env、端到端入库/检索/问答，亦支持 omniloom llm|vdb|govern|chunk 透传）
omniloom doctor
omniloom init-env
omniloom ingest ./raw_docs -w ./kb --engine qdrant --auto-profile
omniloom ask "核心实验结论是什么？" -w ./kb --engine qdrant --rerank

# 四个独立子 SDK CLI
omniloom-llm chat "你好" --stream
omniloom-vdb bench --engines numpy,faiss,qdrant,milvus,chroma,lancedb --n 2000 --dim 128
omniloom-govern dir ./raw_docs -o ./governed_out
omniloom-chunk ingest ./governed_out --backend qdrant --db-dir ./kb --auto-profile
```

---

## 真实复杂文档实测门禁结果

在发布打包前，OmniLoom 已在真实生产级复杂语料（含多页科研论文 PDF `2006.11239v2.pdf`、`01_Attention注意力机制.pdf`、`2404.10830v2_dual_OpenAI_dual.pdf`，复杂图文实验手册 DOCX，多工作表课程大纲 XLSX，480.3 MB 超大内嵌音视频 PPTX 以及 13 类全格式复杂合成夹具）上通过完整端到端回归测试：

| 测试模块 | 覆盖内容 | 验收结果 |
| :--- | :--- | :--- |
| `omniloom.models` | 12 类生产高可用陷阱单测 + DeepSeek / 硅基流动 / 百度 PaddleOCR 实时联调 | 19/19 离线 + 8/8 实时 PASS |
| `omniloom.stores` + `vectors` | 6 大本地持久化引擎全量 CRUD、预过滤 ACL 零泄漏、FAISS 坍塌防护、Redis 契约与量化 | 46/46 PASS（100% Recall@10） |
| `omniloom.governance` | 6 份真实复杂文档（含 480 MB PPTX 流式脱脂）+ 13 类合成夹具 + 云端 PaddleOCR-VL/VLM | 19/19（100%）治理 PASS，3,934 块 |
| `omniloom.chunking` | 16 种策略全覆盖、真实治理资产直通入库、跨引擎检索与 8 项结构质检门禁 | 15/15 PASS（0 越界、0 断块） |
| `OmniLoomPipeline` + 5 CLI | 真实复杂 PDF/DOCX/XLSX → Qdrant/FAISS/Milvus Lite → Reranker 精排 → LLM 溯源问答 | 5/5 离线 + 4/4 全栈实时 PASS |

---

## 完整开发文档

全部接口参数、异常体系、架构原理与 CLI 详解请查阅 [`doc/`](./doc/) 目录：

- [00 · 架构总览与快速上手指南](./doc/00_quickstart_and_architecture.md)
- [01 · 大模型通用高可用 API SDK 手册（`omniloom.models` & `omniloom-llm`）](./doc/01_models_sdk.md)
- [02 · 异构向量库统一封装与向量计算 SDK 手册（`omniloom.stores` / `vectors` & `omniloom-vdb`）](./doc/02_vector_stores_sdk.md)
- [03 · 全格式文档资产知识治理 SDK 手册（`omniloom.governance` & `omniloom-govern`）](./doc/03_governance_sdk.md)
- [04 · 多模态文档切片与入库 SDK 手册（`omniloom.chunking` & `omniloom-chunk`）](./doc/04_chunking_sdk.md)
- [05 · 全栈编排管线与五大命令行工具大全（`OmniLoomPipeline` & `omniloom`）](./doc/05_pipeline_and_cli.md)

---

## 许可证

本项目采用 [Apache License 2.0](./LICENSE) 开源协议。
