# OmniLoom 架构总览与快速上手指南

OmniLoom 是一套面向生产级 RAG（检索增强生成）与 Agent 应用的一体化 Python 基础设施 SDK，将日常 RAG 工程中最耗时、最容易碎片化的五层核心能力统一封装在同一个包内，并坚持**契约解耦、按需安装、零密钥硬编码、CLI 与 Python API 对等**的工程原则：

1. **大模型通用高可用 API 层（`omniloom.models`）**：同步/异步 OpenAI 兼容协议 LLM 与 VLM 客户端（拒绝混杂 Anthropic 私有协议）、硅基流动（SiliconFlow）专用 Embedding/Reranker 适配器（含 MRL 弹性降维）、百度 PaddleOCR 官方异步作业 API 适配器；内置令牌桶限流、自适应熔断器、Prefix Caching 成本与预算控制、SSE 健壮解析、多上游故障转移与本地 Mock 测试服务器。
2. **异构向量库统一封装与向量计算层（`omniloom.stores` + `omniloom.vectors`）**：统一工厂 `create_vector_store(engine=...)` 无缝切换 7 套引擎（`qdrant`、`milvus`、`chroma`、`lancedb`、`faiss`、`redis`、`numpy`）；内建声明式 `MetadataFilter` 标量预过滤、FAISS Filtered-ANN 过滤坍塌自适应保护、SQ8 / 1-bit Binary Quantization 量化重打分与 `SQLiteDocStore` 父块/视觉资产持久化台账。
3. **全格式文档资产知识治理层（`omniloom.governance`）**：覆盖 PDF、DOCX/DOC、PPTX/PPT、XLSX/XLS、HTML、XML、Markdown、CSV/TSV、EPUB、TXT、RTF、图像等 16+ 格式，经过六阶段治理流水线统一收敛为**同构 Markdown + 伴生 `content_list.json`（含双向行列/PDF 坐标 SourceMap）+ MD5 去重资产池 + 可选全页 `vision_index.json`**。
4. **多模态文档切片与入库层（`omniloom.chunking`）**：覆盖 5 大家族 16 种前沿切片策略（含 `ir_rechunk`、`hybrid_modal`、AST 代码切片、语义断点/SDPM、父子块、文档摘要、多表示代理、Contextual Retrieval、命题切分、Late Chunking 等）、三层自动画像与策略压测路由以及 8 项自动化结构质检门禁。
5. **混合检索、后检索工程与视觉原生多模态层（`omniloom.retrieval`）**：整合 7+1 查询变换与 ApeRAG 风格自适应多通道检索、指令感知精排 / Reasoning Listwise / CRAG 三态防幻觉门控 / Provence 剪枝与冲突隔离 `ContextAssembler`，以及 Qwen3-VL 原生像素检索 / Google MUVERA / Light-ColPali 语义 Merging / ViDoRAG GMM 与 Thinking-with-Images 视觉工具箱。

---

## 1. 系统分层架构

```mermaid
flowchart TB
    Raw["异构原始文档<br/>PDF / DOCX / PPTX / XLSX / HTML / XML / MD / CSV / EPUB / IMG"] --> Gov["omniloom.governance<br/>六阶段知识治理引擎 · omniloom-govern"]
    Gov -->|"同构 Markdown + content_list.json + vision_index.json"| Chunk["omniloom.chunking<br/>5 大家族 16 种切片策略 + 8 项质检门禁 · omniloom-chunk"]
    Models["omniloom.models<br/>OpenAI 兼容 LLM/VLM + SiliconFlow Emb/Rerank + PaddleOCR<br/>熔断/限流/预算/故障转移 · omniloom-llm"]
    Models -.->|"云端 OCR / VLM / LLM 后处理（按需启用）"| Gov
    Models -.->|"Embedding（含 MRL）/ 语义切分 / Contextual / 命题"| Chunk
    Chunk -->|"VectorRecord + 父块/视觉资产"| Stores["omniloom.stores & omniloom.vectors<br/>统一工厂：Qdrant / Milvus / Chroma / LanceDB / FAISS / Redis / NumPy<br/>SQ8/BQ 量化 + SQLiteDocStore · omniloom-vdb"]
    Stores -->|"标量预过滤召回 + 父块回查"| Rerank["SiliconFlow Reranker 精排 + OpenAI 兼容 LLM 溯源生成"]
    Models -.->|"Rerank / Chat"| Rerank
    Pipeline["omniloom.pipeline.OmniLoomPipeline & omniloom 总 CLI"] === Gov
    Pipeline === Chunk
    Pipeline === Stores
    Pipeline === Models
```

核心架构约束：

- **单一模型调用源**：`governance` 与 `chunking` 不维护任何私有的 HTTP 客户端，所有模型请求均通过 `ModelClientProtocol` 委托给 `omniloom.models.OmniModelClient`（或用户注入的任意符合协议的客户端 / 测试桩函数）。
- **单一向量存储源**：`chunking.IngestionPipeline` 直接委托 `omniloom.stores.create_vector_store()` 与 `SQLiteDocStore`，无需为不同向量库重写入库或过滤代码。
- **惰性导入与按需安装**：顶层 `import omniloom` 与纯核心功能不强依赖重型向量库或文档解析包；缺失某驱动时抛出清晰的 `MissingDependencyError` 并给出精确的 `pip install "omniloom[...]"` 安装命令。

---

## 2. 安装方式

OmniLoom 要求 **Python >= 3.11**，按场景提供轻量化与全功能可选依赖组（extras）：

| 安装场景 | 安装命令 | 说明 |
| :--- | :--- | :--- |
| 核心基础（Models + NumPy 存储 + 基础切分） | `pip install omniloom` | 最小体积，开箱使用高可用 LLM/VLM/Embedding/Reranker/OCR 与基础切片 |
| 全格式知识治理 | `pip install "omniloom[gov]"` | 安装 PyMuPDF、DOCX/PPTX/XLSX、Trafilatura、BeautifulSoup、EPUB 等解析依赖 |
| 指定单一向量库 | `pip install "omniloom[qdrant]"`（或 `milvus` / `chroma` / `lancedb` / `faiss` / `redis`） | 仅安装目标生产向量库驱动 |
| 全部 7 套向量库驱动 | `pip install "omniloom[stores]"` | 一次装齐 Qdrant/Milvus/Chroma/LanceDB/FAISS/Redis 全部引擎 |
| AST 代码切片与中文 BM25 | `pip install "omniloom[ast,bm25]"` | 启用 Tree-sitter AST 代码切分与 jieba/BM25 混合评分 |
| 全栈检索、精排与视觉多模态 | `pip install "omniloom[retrieval]"` | 启用多路混合检索、Qdrant 原生 DBSF/MultiVector、后检索精排压缩与视觉预处理工具箱 |
| 全量全家桶 | `pip install "omniloom[all]"` | 安装全部治理、向量库、前沿切片与全栈检索/多模态依赖 |

国内环境建议追加清华源加速：

```bash
pip install "omniloom[all]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

若需处理旧版 `.doc` / `.ppt` / `.xls` 或开启 PPTX 转 PDF 路线 B，请确保系统已安装 LibreOffice（`soffice` 可执行文件位于 `PATH` 中），可运行 `omniloom doctor` 一键检查。

---

## 3. `.env` 环境变量配置指南

OmniLoom 绝不内置任何 API Key。安装完成后，在**你自己的项目根目录**执行以下任一命令生成配置模板：

```bash
omniloom init-env
# 或通过模型子 CLI：
omniloom-llm init-env
```

编辑生成的 `.env` 文件并填入真实凭据（切记将 `.env` 加入 `.gitignore`，严禁提交至 Git）：

```dotenv
# 1. 大语言模型（严格兼容 OpenAI 协议：DeepSeek / OpenAI / OneAPI / vLLM / 任意兼容中转站）
OMNILOOM_LLM_API_KEY=your_openai_compatible_llm_api_key
OMNILOOM_LLM_BASE_URL=https://api.deepseek.com
OMNILOOM_LLM_MODEL=deepseek-v4-pro

# 2. 多模态视觉模型（OpenAI 兼容视觉接口；未单独配置时自动复用上方 LLM 的 Key 与 Base URL）
OMNILOOM_VLM_API_KEY=your_openai_compatible_vlm_api_key
OMNILOOM_VLM_BASE_URL=https://api.deepseek.com
OMNILOOM_VLM_MODEL=deepseek-flash

# 3. Embedding 与 Reranker（专属适配硅基流动 SiliconFlow）
SILICONFLOW_API_KEY=your_siliconflow_api_key
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
RERANKER_MODEL=Qwen/Qwen3-Reranker-8B

# 4. 文档版面与 OCR（专属适配百度 PaddleOCR 官方异步作业 API）
PADDLE_OCR_TOKEN=your_paddle_ocr_token
PADDLE_OCR_JOB_URL=https://paddleocr.aistudio-app.com/api/v2/ocr/jobs
PADDLE_OCR_VL_MODEL=PaddleOCR-VL-1.8
PADDLE_STRUCTURE_MODEL=PP-StructureV3
```

变量加载优先级：**代码显式传参 > 显式 `env_file` > 系统环境变量 > 当前工作目录向上查找的 `.env` 文件**。同时向下兼容传统变量名 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` / `DEEPSEEK_LLM_MODEL` / `DEEPSEEK_VLM_MODEL` 与 `OPENAI_API_KEY` / `OPENAI_BASE_URL`。

运行环境体检确认配置与驱动就绪：

```bash
omniloom doctor
```

---

## 4. 5 行代码跑通全栈端到端 RAG

```python
from omniloom.pipeline import OmniLoomPipeline

# 切换 vector_engine="qdrant" | "milvus" | "faiss" | "chroma" | "lancedb" | "redis" | "numpy"
with OmniLoomPipeline(workspace_dir="./my_kb", vector_engine="qdrant") as pipe:
    # 1. 异构文档治理 → 智能切分与 8 项质检 → 硅基流动向量编码 → Qdrant 持久化入库
    res = pipe.ingest_file("./docs/paper.pdf", strategy="ir_rechunk", labels={"dept": "research"})
    print(f"治理={res.governance_status}, 入库向量={res.indexed_vectors}, 门禁={'PASS' if res.validation_passed else 'WARN'}")

    # 2. 标量预过滤召回 + 硅基流动 Reranker 交叉精排 + OpenAI 兼容 LLM 溯源问答
    ans = pipe.ask("这篇论文的核心方法与实验结论是什么？", top_k=4, filters={"dept": "research"}, rerank=True)
    print(ans.answer)
    for idx, hit in enumerate(ans.hits, 1):
        print(f"  [{idx}] {hit.source_name} (p.{hit.page_num}) {hit.section_path} | score={hit.score:.4f}")
```

---

## 5. 文档体系导航

| 文档 | 内容范围 |
| :--- | :--- |
| [00_quickstart_and_architecture.md](./00_quickstart_and_architecture.md) | 架构设计、安装选项、`.env` 配置与 5 分钟快速上手 |
| [01_models_sdk.md](./01_models_sdk.md) | `omniloom.models` 同步/异步高可用客户端、熔断/限流/故障转移、硅基流动、PaddleOCR 与 `omniloom-llm` CLI |
| [02_vector_stores_sdk.md](./02_vector_stores_sdk.md) | `omniloom.stores` 7 大向量库统一封装、`MetadataFilter`、`omniloom.vectors` 度量/量化、`SQLiteDocStore` 与 `omniloom-vdb` CLI |
| [03_governance_sdk.md](./03_governance_sdk.md) | `omniloom.governance` 16+ 格式六阶段知识治理、同构 Markdown 与 `content_list.json` 契约、门禁审计与 `omniloom-govern` CLI |
| [04_chunking_sdk.md](./04_chunking_sdk.md) | `omniloom.chunking` 5 大家族 16 种切片策略、自动画像/压测路由、8 项门禁与 `omniloom-chunk` CLI |
| [05_pipeline_and_cli.md](./05_pipeline_and_cli.md) | `OmniLoomPipeline` 端到端编排 API 与 6 个独立/统一 CLI 命令大全 |
| [06_retrieval_and_multimodal_sdk.md](./06_retrieval_and_multimodal_sdk.md) | `omniloom.retrieval` 查询变换、多路混合检索、精排/CRAG/压缩组装、视觉原生检索与 `omniloom-retrieve` CLI |
