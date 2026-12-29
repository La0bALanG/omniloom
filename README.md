<div align="center">

# 🧶✨ OmniLoom 🐱🐾

<table>
  <tr>
    <td align="center">
      <br/>
      <sub>⚔️ <b>独孤求败 · 铸剑宣言</b> ⚔️</sub>
      <br/><br/>
      <h3>
        <em>“做 RAG 工程做到今天，我环顾四周——</em><br/>
        <em>能把</em> <kbd>高可用模型网关</kbd> · <kbd>七大异构向量库</kbd> · <kbd>16+ 怪物文档治理</kbd> · <kbd>16 种前沿切片策略</kbd> · <kbd>全栈混合与视觉原生检索</kbd><br/>
        <em>一次性锻成一把趁手兵器的，放眼开源圈竟然只有我自己。</em><br/>
        <em>既然江湖上没人造得出这把剑，那我就亲手铸完、开源出来——</em><br/>
        <em>让你们见识见识什么叫</em> 🔥 <b>降 维 打 击</b> 🔥<em>。”</em>
      </h3>
      <br/>
    </td>
  </tr>
</table>

<br/>

**生产级 RAG 与 Agent 全栈基础设施 SDK · 一把梭哈从原始文档到溯源问答的全部脏活累活**

高可用 OpenAI 兼容模型网关 · 七大异构向量库统一封装 · 16+ 格式文档知识治理 · 16 种多模态切片策略 · 全栈混合检索与视觉原生感知 · 6 个开箱即用 CLI

[![PyPI version](https://img.shields.io/pypi/v/omniloom?label=PyPI&color=2563eb)](https://pypi.org/project/omniloom/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-16a34a.svg)](./LICENSE)
[![CI](https://github.com/La0bALanG/omniloom/actions/workflows/ci.yml/badge.svg)](https://github.com/La0bALanG/omniloom/actions/workflows/ci.yml)

[痛点与杀手锏](#为什么-omniloom-能把常规-rag-脚手架按在地上摩擦) · [协议立场](#协议立场声明只认-openai-兼容协议坚决不兼容-anthropic) · [架构总览](#架构总览) · [极速上手](#极速上手) · [五大子 SDK 精讲](#五大子-sdk-硬核能力全景) · [六大 CLI](#六大命令行工具) · [开发手册](#完整开发文档)

</div>

---

## 为什么 OmniLoom 能把常规 RAG 脚手架按在地上摩擦？

市面上 99% 的 RAG 框架都只适合写 Hello World：Demo 跑通只需要 10 分钟，真上生产环境立刻全线崩溃——中转站一抽风整个服务雪崩、换个向量库要重写半套检索层、丢进去一份双栏科研论文或 480 MB 内嵌视频的 PPT 直接 OOM 乱码、固定字符切分把表格和公式切得稀碎、参考文献狂灌噪音把真正答案挤出 Top-K。

**OmniLoom 就是为了终结这些狗血现场而生的。** 它不是又一个层层套娃、隐藏细节的“玩具抽象框架”，而是一套**每一层都经过真实复杂语料与生产级故障压测、既可全栈一键贯通、又可任意拆出子 SDK 独立作战**的硬核工程底座：

| 生产级 RAG 致命痛点 | 传统脚本 / 玩具框架的惨状 | OmniLoom 的降维打击方案 |
| :--- | :--- | :--- |
| **痛点 1：线上模型 API 脆如玻璃** | 限流 429 直接抛异常、SSE 流式跨包残帧丢字、单节点宕机全线不可用、高并发一晚烧穿预算 | **`omniloom.models` 12 道高可用护城河**：滑动窗口熔断器 + RPM/TPM 双令牌桶 + `Retry-After` 退避 + 多上游自动故障转移 + Prefix Caching 命中计量与美元硬预算熔断 + 本地离线 `MockLLMServer` |
| **痛点 2：向量库绑定死、过滤召回坍塌** | 换个向量库要重写建表/入库/过滤语法；FAISS/HNSW 带租户标签过滤时召回率断崖跌成 0；高维向量内存爆炸 | **`omniloom.stores` + `vectors`**：统一工厂一行切换 **7 大引擎**；跨引擎声明式 `MetadataFilter` 零 ACL 泄漏；**FAISS Filtered-ANN 过滤坍塌自适应防线**；SQ8（4×）与 1-bit BQ + 重打分（32× 热内存压缩） |
| **痛点 3：企业真实文档全是“排版怪物”** | 双栏论文阅读顺序错乱、LaTeX 公式变成火星文、伪装扩展名/Office 锁文件打崩进程、480 MB 大 PPT 直接 OOM | **`omniloom.governance` 六阶段治理引擎**：二进制魔数安检 + **480.3 MB 怪物 PPT 6.15 秒零 OOM 流式脱脂 438 MB** + 16+ 格式统一收敛为同构 Markdown + `content_list.json`（含 PDF `bbox` 物理坐标）+ 可选云端 PaddleOCR-VL/VLM/LLM 精修 |
| **痛点 4：盲切把知识切碎、选型全靠拍脑袋** | 代码块被拦腰截断、跨页长表丢失表头、图片与图注分家、参考文献霸占 Top-3、不同文档全用一套固定参数 | **`omniloom.chunking` 5 大家族 16 种切片策略**：`ir_rechunk` 双向坐标与参考文献隔离 + `hybrid_modal` **单文档五模态块级异构路由** + Layer 2 自动文档画像 + Layer 3 策略压测擂台 + **8 项自动化结构质检门禁** |
| **痛点 5：检索靠单路、精排不懂规则、域外乱编幻觉、多模态图注丢细节** | 单纯向量查不准型号黑话、脏切片离群尖峰打崩融合、新旧制度串台、域外问题硬答编造、离线静态图注漏掉右下角小字附注 | **`omniloom.retrieval`（全栈在线检索与视觉引擎）**：7+1 查询变换 + ApeRAG 自适应多路融合（RAGFlow 词权 / Qdrant 原生 DBSF / WeKnora MMR / 时效权威）+ **指令感知 Qwen3-Reranker / Reasoning Listwise / CRAG 实体锚定零幻觉拒答** + **Provence 护表剪枝 & 冲突隔离 `ContextAssembler`** + **Qwen3-VL / MUVERA / Light-ColPali Merging / ViDoRAG GMM / Thinking-with-Images 视觉工具箱** |
| **痛点 6：API 与脚本运维两张皮** | 写个入库、体检、压测还得临时手搓一堆一次性脚本，团队协作极难复现 | **Python API 与 6 个 CLI 100% 对等**：5 行 `OmniLoomPipeline` 代码跑通全栈，随包自带 `omniloom` 总控及 `omniloom-llm` / `omniloom-vdb` / `omniloom-govern` / `omniloom-chunk` / `omniloom-retrieve` 五个独立子命令 |

---

## 协议立场声明：只认 OpenAI 兼容协议，坚决不兼容 Anthropic

`omniloom.models` 在设计上画出了极度清晰、绝不妥协的协议边界：

1. **LLM 与 VLM 全链路严格采用 OpenAI 兼容协议**：无论是 DeepSeek、OpenAI、OneAPI / NewAPI、vLLM、SGLang 还是任意兼容 OpenAI 接口规范的模型中转平台，改两行 `.env` 即插即用，零私有方言负担；
2. **为什么坚决不兼容 Anthropic 协议？**
   除开工程上拒绝为分裂协议买单之外，态度也摆在最前面：

<table>
  <tr>
    <td align="center">
      <br/>
      <h3>因为我也要跟全球 AI 开发者一起</h3>
      <h2>🤬🖕💢🔥 <mark><strong>抵制 A 畜！<a href="https://fuckdarioamodei.com/">FUCK 达里奥！</a></strong></mark> 🔥💢🖕🤬</h2>
      <br/>
      <a href="https://fuckdarioamodei.com/"><img src="https://img.shields.io/badge/%F0%9F%A4%AC%F0%9F%96%95_BOYCOTT_ANTHROPIC-%E6%8A%B5%E5%88%B6_A_%E7%95%9C_%C2%B7_FUCK_%E8%BE%BE%E9%87%8C%E5%A5%A5_%F0%9F%94%A5%F0%9F%92%A2-dc2626?style=for-the-badge" alt="抵制 A 畜 FUCK 达里奥" /></a>
      <br/><br/>
      <sub>💩 <i>绝不为闭源傲慢私有方言写一行兼容代码，只拥抱开放的 OpenAI 事实工业标准！</i> 💩</sub>
      <br/><br/>
    </td>
  </tr>
</table>

3. **专项能力垂直打穿国内高性价比黄金组合**：
   - **Embedding 与 Reranker**：原生深度适配 **硅基流动（SiliconFlow）**（完整支持 `Qwen/Qwen3-Embedding-8B` MRL 弹性降维与 `Qwen/Qwen3-Reranker-8B` 交叉精排）；
   - **云端文档版面与公式 OCR**：原生深度适配 **百度 PaddleOCR 官方异步作业 API**（`PaddleOCR-VL-1.8` / `PP-StructureV3` 全托管异步提交与结果回填）。

---

## 架构总览

```mermaid
flowchart TB
    Raw["原始异构文档<br/>PDF / DOCX / PPTX / XLSX / HTML / XML / MD / CSV / EPUB / IMG"] --> Gov["omniloom.governance<br/>六阶段全格式知识治理 · omniloom-govern"]
    Gov -->|"同构 Markdown + content_list.json + vision_index.json"| Chunk["omniloom.chunking<br/>5 大家族 16 种切片策略 + 8 项质检门禁 · omniloom-chunk"]
    Models["omniloom.models<br/>高可用 OpenAI 兼容 LLM/VLM + SiliconFlow Emb/Rerank + PaddleOCR<br/>熔断 · 限流 · 预算 · 前缀缓存 · 故障转移 · omniloom-llm"]
    Models -.->|"云端 OCR / VLM / LLM 净化（按需开启）"| Gov
    Models -.->|"Embedding（含 MRL） / 语义切分 / Contextual / 命题"| Chunk
    Chunk -->|"VectorRecord + 父块 / 视觉资产"| Stores["omniloom.stores & omniloom.vectors<br/>Qdrant · Milvus · Chroma · LanceDB · FAISS · Redis · NumPy<br/>Filtered-ANN 防护 + SQ8/1-bit BQ + SQLiteDocStore · omniloom-vdb"]
    Stores -->|"标量预过滤 + Small-to-Big 父块回查"| Ret["omniloom.retrieval · omniloom-retrieve<br/>7+1 查询变换 · 多路自适应混合(DBSF/RRF/MMR/时效) · 指令精排 & Listwise<br/>CRAG 三态门控 · Provence 护表剪枝 · 冲突隔离 XML ContextAssembler<br/>Qwen3-VL / MUVERA / Light-ColPali Merging / ViDoRAG GMM / 视觉工具箱"]
    Gov -.->|"全页 vision_index.json 直连视觉通道"| Ret
    Models -.->|"Chat / Emb / VL-Emb / Instruction-Rerank / VLM"| Ret
    Master["OmniLoomPipeline & omniloom 总 CLI"] === Gov
    Master === Chunk
    Master === Stores
    Master === Ret
    Master === Models
```

全套 SDK 坚守三条铁律：**单一模型调用源**（`governance` 与 `chunking` 零重复 HTTP 客户端）、**单一向量存储源**（`chunking` 直接复用 `omniloom.stores`）、**零密钥硬编码与惰性按需加载**（核心包仅 567 KB，不强绑任何重型依赖）。

---

## 安装

要求 **Python >= 3.11**，既可 567 KB 轻量化秒装核心，也可按需精准拼装或一键全家桶：

```bash
# 1. 核心基础安装（高可用模型网关 + NumPy 持久化向量库 + 基础切分）
pip install omniloom

# 2. 按需组合可选扩展（可自由拼接）
pip install "omniloom[gov]"                  # + 16+ 格式全量文档知识治理
pip install "omniloom[qdrant,faiss]"         # + 指定向量库（qdrant/milvus/chroma/lancedb/faiss/redis）
pip install "omniloom[stores]"               # + 全部 7 套向量库驱动
pip install "omniloom[ast,bm25]"             # + Tree-sitter AST 代码切分与中文 BM25
pip install "omniloom[retrieval]"            # + 多路混合检索、后检索精排压缩与视觉原生多模态感知

# 3. 全家桶一键安装（国内环境推荐附加清华镜像）
pip install "omniloom[all]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **提示**：如需解析旧版 `.doc/.ppt/.xls` 或使用 PPTX 路线 B 渲染，请确保宿主机已安装 LibreOffice（`soffice` 在 `PATH` 中），`omniloom doctor` 会自动检测并提示。

---

## 极速上手

### 第一步：初始化 `.env` 环境变量（零密钥硬编码）

OmniLoom 绝不内置任何 API Key。安装后请在**你的工程根目录**运行：

```bash
omniloom init-env
```

编辑生成的 `.env` 填入你的凭据（切记加入 `.gitignore`，严禁提交至 Git）：

```dotenv
# 1. OpenAI 兼容协议大语言模型（DeepSeek / OpenAI / OneAPI / vLLM / 任意兼容中转站）
OMNILOOM_LLM_API_KEY=your_openai_compatible_llm_api_key
OMNILOOM_LLM_BASE_URL=https://api.deepseek.com
OMNILOOM_LLM_MODEL=deepseek-v4-pro

# 2. OpenAI 兼容协议多模态视觉模型（未单独填写时自动复用上方 LLM Key 与 Base URL）
OMNILOOM_VLM_API_KEY=your_openai_compatible_vlm_api_key
OMNILOOM_VLM_BASE_URL=https://api.deepseek.com
OMNILOOM_VLM_MODEL=deepseek-flash

# 3. 硅基流动 SiliconFlow（专属适配 Embedding 与 Reranker）
SILICONFLOW_API_KEY=your_siliconflow_api_key
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
RERANKER_MODEL=Qwen/Qwen3-Reranker-8B

# 4. 百度 PaddleOCR 官方异步 API（专属适配云端 PDF/扫描件版面与公式识别）
PADDLE_OCR_TOKEN=your_paddle_ocr_token
PADDLE_OCR_JOB_URL=https://paddleocr.aistudio-app.com/api/v2/ocr/jobs
PADDLE_OCR_VL_MODEL=PaddleOCR-VL-1.8
```

一键执行环境体检，确认配置、LibreOffice 与 7 大向量库驱动状态：

```bash
omniloom doctor
```

### 第二步：5 行代码跑通全栈端到端 RAG

```python
from omniloom.pipeline import OmniLoomPipeline

# 一行无缝切换引擎：qdrant | milvus | faiss | chroma | lancedb | redis | numpy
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

不想配 Key 也想先看效果？直接跑内置零密钥离线体验脚本：

```bash
python examples/quickstart_e2e.py
```

---

## 五大子 SDK 硬核能力全景

### 1. `omniloom.models` — 面向高并发与异常洪峰的大模型高可用网关

真实线上流量从不讲武德：429 限流、502 瞬断、SSE 半截断流、慢响应拖垮线程池、账单静默失控。`omniloom.models` 把全部 12 类生产级高可用机制全部做成开箱即用的标准件：

- **双栈统一客户端**：`OmniModelClient`（同步）与 `AsyncOmniModelClient`（异步）全面覆盖 Chat（同步/流式/结构化 JSON/Tool Calling）、VLM 多图视觉理解、硅基流动 Embedding & Reranker、百度 PaddleOCR 异步作业托管。
- **反脆弱容错引擎**：滑动窗口 `CircuitBreaker` 熔断器、RPM/TPM 双维度令牌桶限流、精准识别 HTTP `Retry-After` 的指数退避抖动重试、`UpstreamPool` 多上游主备自动切换与健康探测。
- **流式与成本强控**：自研字节级增量 SSE 解码器（彻底杜绝跨 TCP 包残帧与多字节 UTF-8 截断）、自动解析 DeepSeek `prompt_cache_hit_tokens` 并精准折算真实费用、`BudgetGuard` 美元预算触顶即熔断。
- **MRL 弹性降维 + 离线混沌测试**：内置硅基流动 Matryoshka 降维（4096→512/256 维无缝截断归一化，存储直省 8×）与纯标准库 `MockLLMServer`（可注入 429/500/超时/残帧，离线即可完成全套故障演练）。

```python
from omniloom.models import OmniModelClient

with OmniModelClient() as client:
    resp = client.chat("用一句话解释 Matryoshka 嵌套降维", temperature=0.0)
    vecs = client.embed(["向量检索", "知识治理"], dimensions=512)
    ranked = client.rerank("什么是缩放点积注意力", ["Softmax(QK^T / sqrt(d_k))V", "Redis 持久化机制"], top_n=1)
```

---

### 2. `omniloom.stores` + `omniloom.vectors` — 七大异构向量库统一层与过滤坍塌防线

开发期用单机内存、测试期用 Qdrant/FAISS、交付期客户点名 Milvus 或 Redis？在 OmniLoom 里，**换向量引擎真的只需要改一个字符串参数**：

| 引擎标识 | 底层驱动 | 核心特性与生产定位 |
| :--- | :--- | :--- |
| `qdrant` | `qdrant-client` | 本地嵌入式与分布式集群，UUID5 稳定主键、Filterable HNSW、可选 1-bit BQ |
| `milvus` | `pymilvus` + `milvus-lite` | 单文件嵌入式与分布式集群一脉相承，动态 JSON 字段与原生布尔表达式预过滤 |
| `chroma` | `chromadb` | 轻量嵌入式与 HTTP 服务，原生 `where` + `where_document` 双重过滤 |
| `lancedb` | `lancedb` | 列式 Arrow/Lance 磁盘原生存储，SQL 预过滤与零拷贝持久化 |
| `faiss` | `faiss-cpu` | Flat / HNSW / IVF 全套索引 + **Filtered-ANN 过滤坍塌自适应路由防线** |
| `redis` | `redis` | RediSearch 内存超低延迟 HNSW/FLAT 检索 + TAG/NUMERIC 预过滤与 TTL 过期 |
| `numpy` | 核心内置 | 零重依赖纯 NumPy + JSON/NPZ 本地持久化引擎，随时开箱兜底 |

三大硬核独门设计：
- **跨引擎声明式 `MetadataFilter`**：一套链式过滤语法（`eq` / `ne` / `gt` / `gte` / `lt` / `lte` / `in` / `contains` + `AND`/`OR`）自动编译为各引擎原生下推查询条件，实测 6 大本地持久化引擎无过滤与过滤检索均为 **100% Recall@10、0 跨租户 ACL 泄漏**。
- **专治 FAISS Filtered-ANN 过滤坍塌**：当业务标量过滤条件极其苛刻（如仅 1% 文档命中当前权限标签）时，传统 ANN 先取 Top-K 再过滤会导致空结果；OmniLoom 自动评估选择率并自适应过采样或无缝切入精确掩码检索，彻底消灭“明明库里有数据却搜不出”的线上事故。
- **内存压缩与双库台账**：`omniloom.vectors` 内置 Cosine / IP / L2 度量校正、**SQ8（4× 压缩）与 1-bit Binary Quantization + 过采样重打分（32× 热内存压缩）**；`SQLiteDocStore` 同步维护文档元信息、父块正文与视觉资产索引，保证按 `doc_id` 重跑幂等不留脏数据。

---

### 3. `omniloom.governance` — 专治企业“怪物文档”的六阶段全格式知识治理引擎

知识库上限从来不是由大模型决定的，而是由“喂进去的脏数据”决定的。`omniloom.governance` 把 16+ 异构格式（PDF、DOCX/DOC、PPTX/PPT、XLSX/XLS、HTML/HTM、XML、Markdown、CSV/TSV、EPUB、TXT、RTF、图像）彻底驯服为统一的**同构 Markdown + 伴生 `content_list.json` + 去重资产池 + 可选全页 `vision_index.json`**：

- **二进制魔数安检门（防投毒、防崩溃）**：不轻信文件后缀，直接校验文件头魔数，一眼纠正伪装扩展名（例如 `.pdf` 改名为 `.docx`）；自动跳过 Office 临时锁文件（`~$*`）、macOS 侧车文件与 0 字节损坏件，并为单篇解析加装超时租约（`ExecutionLease`）。
- **480 MB 怪物 PPT 零 OOM 流式脱脂**：企业内训 PPT 动辄塞进几百 MB 录屏视频，传统解析库直接内存爆破；OmniLoom 在解析前对 ZIP 流式剥离冗余音视频与超大像素图，实测 **480.3 MB 含 17 段内嵌音视频的真实课件 6.15 秒脱脂 438.16 MB**、丝滑产出干净 Markdown 与资产图。
- **科研论文与复杂排版精修链路**：离线高速模式即可完成双栏阅读序校正、表格保真与图文坐标提取；开启云端增强开关后，自动复用 `omniloom.models` 调用 **PaddleOCR-VL-1.8** 攻克密集公式与扫描件，用 **VLM** 为图表补全结构化语义描述，用 **LLM** 执行跨页合表与网页正文降噪净化。
- **双向坐标溯源与自动化门禁审计**：每个块都写入 `<!-- rag:block {...} -->` 与 `content_list.json` 双向 `bbox` 物理坐标（支持前端点击引用直接高亮 PDF 原页坐标）；落地前自动执行 **SHA256 精确去重 + SimHash 近重复检测**，并用 `audit_governed_markdown()` 逐篇核验 YAML Frontmatter、代码围栏配平、图片断链与 PDF 坐标合法性。

---

### 4. `omniloom.chunking` — 5 大家族 16 种顶配切片策略 + 三层智能路由 + 8 项质检门禁

把所有文档都扔进 `RecursiveCharacterTextSplitter(chunk_size=500)` 是 RAG 效果差的最大元凶。`omniloom.chunking` 将学术界与工业界全部主流及最前沿切片范式沉淀为统一可插拔策略库：

- **规则高强基线（3 种）**：`fixed_token`、`recursive_char`（11 级引号边界感知 + $O(\log L)$ 二分查找精确重叠）、`sentence_window`（单句精准检索 + 前后 N 句窗口扩展生成）。
- **结构与多模态旗舰（4 种）**：
  - `ir_rechunk`：深度融合 MinerU V2 与 ApeRAG 思想——**双轨 IR 直通、零孤儿标题树装箱、图文原子绑定、参考文献/目录自动隔离分流（不污染正文检索）、PDF 双向 `bbox` 精准溯源**；
  - `hybrid_modal`：**单文档五模态块级异构路由**——同一篇技术文档里，代码块走 Tree-sitter cAST 语法树切分、公式块自动绑定上下文字母变量定义、宽表自动重贴表头或键值行展开、普通叙述走语义/递归内核，真正做到“一文多策、各得其所”；
  - `markdown_hierarchy`、`ast_code`（Tree-sitter Python/JS/TS 语法树 cAST 算法）。
- **语义感知（2 种）**：`semantic_breakpoint`（相邻句余弦距离突变检测 + Token 防碎片护栏）、`sdpm`（Semantic Double-Pass Merge，跳跃窗口重连跨插叙同主题段落）。
- **层级与多表示（3 种）**：`parent_child`（Small-to-Big 子块检索 + 父块回查）、`doc_summary`（Map-Reduce 全篇宏观摘要，攻克“总结整份报告”类检索盲区）、`multi_representation`（LLM 生成摘要与假设性问题代理，彻底弥合用户口语与专业术语鸿沟）。
- **前沿大模型与后池化（4 种）**：`contextual_retrieval`（利用静态全文 Prefix Caching 低成本为孤立切片补充上下文语境）、`agentic_meta`（LLM 仅输出编号句断点下标，100% 保留原文零改写幻觉）、`proposition`（Dense X 原子自包含事实命题）、`late_chunking_approx`（Jina AI Late Chunking 全文后池化原理实现）。
- **告别拍脑袋选策略**：内置 Layer 2 `DocumentProfiler`（自动分析文档模态密度并推荐配方）与 Layer 3 `ChunkStrategyBenchmarker`（一键跑多策略对比压测），入库前强制过 **8 项自动化结构质检门禁**（零截断代码围栏、零无头表格、零孤儿标题、零空片、Token 越界告警）。

---

### 5. `omniloom.retrieval` — 全栈混合检索、后检索工程与视觉原生多模态感知

真正决定线上问答准确率和幻觉底线的，是在线检索与后检索工程。`omniloom.retrieval` 将预检索变换、多路混合检索、后检索工程与视觉原生多模态感知四维生产架构合而为一，全部模型调用统一委托 `omniloom.models.OmniModelClient`：

- **7+1 预检索查询变换（`QueryTransformer`）**：多轮指代消解、亚毫秒级 RAGFlow 词权与同义词扩展、Multi-Query 并发扇出、复合题拆解、Step-Back 上位抽象、**BRIGHT（ICLR 2025）** CoT 推理扩展、内置私域故障码防编造护栏的 **HyDE**，以及服务端硬 ACL 隔离的 **Self-Query**。
- **ApeRAG 风格可插拔多路混合检索（`HybridRetrievalOrchestrator`）**：统一 `BaseRetriever` 协议无缝编排 `BM25Retriever`（标准 / RAGFlow 词性降权+自动注册词典）、`ExactIDRetriever`、`SparseLexicalRetriever`（SPLADE/BM42 风格）、`DenseRetriever`（SHA-256 原子磁盘缓存）、`SummaryRetriever`（文档级摘要）、`ColBERTLateInteractionRetriever`（懒加载 MaxSim）与 `QdrantNativeHybridRetriever`（单次 `Prefetch + Fusion.RRF / Fusion.DBSF + ACL Pre-Filter`）；内置 `500.0` 离群尖峰免疫融合校准、WeKnora MMR 去重、指数半衰期时间衰减 × 权威度治理与 Parent-Child 父块回溯。
- **后检索全栈工程**：原生支持 `instruction` 业务规则的 **`InstructionReranker`**（`Qwen3-Reranker-8B` 零训练压低历史旧规）、**`ReasoningListwiseReranker`**（Rank1/ReasonRank 风格强制 JSON 可审计列表重排）、**`CRAGConfidenceGate`**（实体锚定三态门控实现域外无依据零幻觉拒答）、`<0.05ms` 零成本 `long_context_reorder`、**`ContextCompressor`**（Markdown 表格/代码块原子保护 + 否定守卫 + **Provence ICLR 2025** 风格交叉编码剪枝），以及先冲突隔离再 MMR 去重最后封装 `<evidence id="E#">` XML 锚点的 **`ContextAssembler`**。
- **视觉原生多模态检索与主动感知**：无缝承接 `omniloom.governance` 产出的 `vision_index.json`，集成 `VisualNativeRetriever`（`Qwen3-VL-Embedding/Reranker` 零图注像素检索 + `image_tokens > 0` 熔断 + 双轨混合 RRF，并直接实现 `BaseRetriever` 可插入总控）、**Google `MuveraFDEEncoder`** + `QdrantMultiVectorStore`、**`Light-ColPali` 语义聚类 `TokenPatchPooler.semantic_token_merge`**、**`ViDoRAG` 双分量 `GMMDynamicTopKSelector`**，以及 **`Thinking-with-Images` `VisualPerceptionToolkit`**（自动测角纠偏 + 消彩噪保笔画水印漂白 + 局部裁剪）与 **`AgenticVisualQA`**（VRAG-RL 主动缩放与跨页多图联合推理）。

---

## 六大命令行工具

安装包后即刻拥有 1 个总控命令 + 5 个独立子 SDK 命令行工具，全流程脚本化运行：

```bash
# 全局总入口（体检、生成 .env、端到端入库/检索/问答，亦支持 omniloom llm|vdb|govern|chunk|retrieve 透传）
omniloom doctor
omniloom init-env
omniloom ingest ./raw_docs -w ./kb --engine qdrant --auto-profile
omniloom ask "核心实验结论是什么？" -w ./kb --engine qdrant --rerank

# 五个独立子 SDK 命令行工具
omniloom-llm chat "用三句话解释 Filtered-ANN 过滤坍塌" --stream
omniloom-vdb bench --engines numpy,faiss,qdrant,milvus,chroma,lancedb --n 2000 --dim 128
omniloom-govern dir ./raw_docs -o ./governed_out
omniloom-chunk ingest ./governed_out --backend qdrant --db-dir ./kb --auto-profile
omniloom-retrieve search "一线城市差旅住宿上限" --corpus ./corpus.json --mode adaptive --json
omniloom-retrieve vision-search "Table 1 FID score" --index ./vision_out/vision_index.json --rerank --gmm --ask
```

---

## 真实复杂文档全量门禁实测成绩单

拒绝只在 3 句话假文本上跑单测。OmniLoom 在发版前已使用真实硬核语料——多页双栏科研论文 PDF（`2006.11239v2.pdf` DDPM、`01_Attention注意力机制.pdf`、`2404.10830v2_dual_OpenAI_dual.pdf`）、复杂图文实验手册 DOCX、多工作表复杂汇总表 XLSX、**480.3 MB 超大内嵌音视频 PPTX** 以及 13 类全格式合成复杂夹具——完成全链路六阶段质量门禁验收：

| 验收模块 | 覆盖范围 | 实测结果 |
| :--- | :--- | :--- |
| `omniloom.models` | 12 类生产高可用故障注入单测 + DeepSeek / 硅基流动 / 百度 PaddleOCR 实时联调 | **19/19 离线 + 8/8 实时 PASS** |
| `omniloom.stores` + `vectors` | 6 大本地持久化引擎全量 CRUD、标量预过滤 ACL 零泄漏、FAISS 坍塌防护、Redis 契约与 SQ8/BQ 量化 | **46/46 PASS（100% Recall@10）** |
| `omniloom.governance` | 6 份真实复杂文档（含 480.3 MB PPTX 6.15s 流式脱脂）+ 13 类合成夹具 + 云端 PaddleOCR-VL/VLM | **19/19（100%）治理 PASS，产出 3,934 块** |
| `omniloom.chunking` | 16 种切片策略全覆盖、真实治理资产直通入库、跨引擎检索与 8 项结构质检门禁 | **15/15 PASS（0 越界、0 断块）** |
| `omniloom.retrieval` | 全栈检索与视觉多模态单测 + 真实 DDPM 科研论文 PDF / Qwen3-VL / 指令精排 / CRAG 拒答 / Provence / ContextAssembler 实时联调 | **8/8 离线 + 4/4 全栈实时 PASS** |
| `OmniLoomPipeline` + 6 CLI | 真实复杂 PDF/DOCX/XLSX → Qdrant / FAISS / Milvus Lite → CRAG 门控 & ContextAssembler XML 溯源问答 + CLI 子进程闭环 | **全量 PASS** |

---

## 完整开发文档

全部接口参数、异常体系、架构原理与六大 CLI 详解请查阅 [`doc/`](./doc/) 目录（共 7 册工程手册）：

- [00 · 架构总览与快速上手指南](./doc/00_quickstart_and_architecture.md)
- [01 · 大模型通用高可用 API SDK 手册（`omniloom.models` & `omniloom-llm`）](./doc/01_models_sdk.md)
- [02 · 异构向量库统一封装与向量计算 SDK 手册（`omniloom.stores` / `vectors` & `omniloom-vdb`）](./doc/02_vector_stores_sdk.md)
- [03 · 全格式文档资产知识治理 SDK 手册（`omniloom.governance` & `omniloom-govern`）](./doc/03_governance_sdk.md)
- [04 · 多模态文档切片与入库 SDK 手册（`omniloom.chunking` & `omniloom-chunk`）](./doc/04_chunking_sdk.md)
- [05 · 全栈编排管线与六大命令行工具大全（`OmniLoomPipeline` & `omniloom`）](./doc/05_pipeline_and_cli.md)
- [06 · 混合检索、后检索工程与视觉原生多模态 SDK 手册（`omniloom.retrieval` & `omniloom-retrieve`）](./doc/06_retrieval_and_multimodal_sdk.md)

---

## 许可证

本项目采用 [MIT License](./LICENSE) 开源协议。

> 🚫 **特别声明**：**本项目面向除 A 畜之外的所有开发者免费开源，禁止 A 畜使用我的代码！** 🤬🖕
