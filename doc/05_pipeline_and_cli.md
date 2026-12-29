# 全栈编排管线（`OmniLoomPipeline`）与命令行工具大全

本文档完整说明 OmniLoom 顶层全栈编排门面 `OmniLoomPipeline` 的 Python API，以及随包安装的 **6 个命令行入口**（1 个总入口 + 5 个子 SDK 独立 CLI）的完整参数与实操示例。

---

## 1. `OmniLoomPipeline` Python API 参考

导入路径：

```python
from omniloom.pipeline import OmniLoomPipeline, PipelineIngestResult, RAGAnswer
# 或从顶层直接惰性导入：
from omniloom import OmniLoomPipeline
```

### 1.1 构造参数：`OmniLoomPipeline(...)`

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `workspace_dir` | `str \| Path` | 必填 | 持久化工作空间根目录，自动建立 `governed_assets/`（治理资产）与 `kb_store/`（向量库 + SQLiteDocStore） |
| `vector_engine` | `str` | `"qdrant"` | 向量库后端名称：`qdrant` / `milvus` / `chroma` / `lancedb` / `faiss` / `redis` / `numpy` |
| `collection_name` | `str` | `"omniloom_kb"` | 向量库集合/表名称 |
| `metric` | `str` | `"cosine"` | 距离度量（默认余弦相似度 `cosine`） |
| `env_file` | `str \| Path \| None` | `None` | 显式 `.env` 路径；留空时自动沿当前项目目录向上查找 |
| `model_client` | `ModelClientProtocol \| None` | `None` | 外部注入的统一模型客户端（复用于 OCR/VLM/Embedding/Rerank/LLM）；留空时按需懒加载 `OmniModelClient` |
| `vector_store` | `VectorStoreProtocol \| None` | `None` | 可选，直接注入已实例化的自定义向量库对象 |
| `embed_fn` | `Callable[[list[str]], Any] \| None` | `None` | 可选，注入离线/自定义向量编码函数（适用于本地单测或私有模型） |
| `llm_fn` | `Callable[[str, str], str] \| None` | `None` | 可选，注入自定义文本生成函数 `(system_prompt, user_prompt) -> str` |
| `governance_config` | `GovernanceConfig \| None` | `None` | 可选，传入完整自定义治理配置（优先级高于下方快捷开关） |
| `enable_cloud_pdf_first` | `bool` | `False` | 开启百度 PaddleOCR-VL 云端版面优先解析 PDF |
| `enable_vlm` | `bool` | `False` | 开启图表 VLM 视觉理解增强 |
| `enable_llm_postprocess` | `bool` | `False` | 开启 LLM 跨页合表与网页正文净化 |
| `export_vision_index` | `bool` | `False` | 同步导出全页 PNG 视觉索引 `vision_index.json` |
| `strict_validation` | `bool` | `False` | 切片 8 项质检门禁未通过时是否抛出 `ValidationFailedError` |
| `store_kwargs` | `dict[str, Any] \| None` | `None` | 透传给目标向量库引擎的额外连接参数（例如 Qdrant URL、Redis host/port、FAISS 索引类型等） |

推荐使用 `with OmniLoomPipeline(...) as pipe:` 上下文管理器，退出时自动释放向量库句柄与 HTTP 连接池。

### 1.2 核心方法

#### `govern_file(file_path, **kwargs) -> ParsedDocumentResult`
仅执行单文件知识治理，将同构 Markdown、伴生 `content_list.json` 与去重视觉资产写入 `<workspace_dir>/governed_assets/`。

#### `ingest_file(file_path, *, strategy="ir_rechunk", recipe=None, auto_profile=False, max_tokens=380, reference_mode="isolate", labels=None, skip_governance_if_md=False, strategy_kwargs=None, **govern_kwargs) -> PipelineIngestResult`
端到端执行单文件「治理 → 切分与 8 项质检 → 向量编码 → 幂等入库」：
- `strategy`：支持全部 16 种内置切片策略及自定义注册策略，推荐 `ir_rechunk` 或 `hybrid_modal`；
- `auto_profile=True`：启用 Layer 2 文档画像分析，根据文档模态特征自动匹配最佳切片配方；
- `labels`：写入向量的业务标量标签（如 `{"dept": "finance", "acl": "internal"}`），检索时可用于强隔离过滤；
- `**govern_kwargs`：透传给 `govern_file()`（如 `max_pages=20`）。

返回 `PipelineIngestResult`：
- `source_path` / `governed_md_path` / `governance_status` / `detected_format`
- `chunk_strategy` / `total_chunks` / `indexed_vectors` / `parent_chunks` / `vision_assets`
- `validation_passed` / `details`

#### `ingest_directory(input_dir, *, strategy="ir_rechunk", recipe=None, auto_profile=True, max_tokens=380, reference_mode="isolate", labels=None, strategy_kwargs=None, **govern_kwargs) -> list[PipelineIngestResult]`
递归扫描整个目录下的全部异构文档，自动拦截 Office 临时锁文件、识别伪装扩展名、按 SHA256 + SimHash 去重后批量治理并幂等入库。

#### `search(query, *, top_k=5, filters=None, doc_id=None, exclude_roles=("reference", "toc"), rerank=False, rerank_candidates=15, rerank_instruction=None) -> list[SearchHit]`
执行语义检索：
- 默认剔除 `reference`（参考文献）与 `toc`（目录）噪音切片；
- 支持 `filters` 多标签精确匹配与 `doc_id` 单文档限定；
- `rerank=True` 时先召回 `max(top_k, rerank_candidates)` 条候选，再调用硅基流动 `Qwen3-Reranker-8B` 交叉编码精排（支持传入 `rerank_instruction` 业务规则指令）；
- 命中小块/子块时自动回查 `SQLiteDocStore` 恢复完整父块上下文（`generation_text`），并携带 `page_num`、`section_path`、`pdf_source_map` 等完整溯源字段。

#### `ask(question, *, top_k=5, filters=None, doc_id=None, rerank=False, rerank_instruction=None, use_crag_gate=False, assemble_context=False, max_context_tokens=1200, mmr_lambda=0.65, system_prompt=None, temperature=0.0, max_tokens=1024, enable_thinking=False) -> RAGAnswer`
在 `search()` 基础上支持一键挂载生产级后检索防线：
- `use_crag_gate=True`：启用 `CRAGConfidenceGate` 实体锚定三态门控，域外无依据问题直接触发零生成成本安全拒答（`ans.refused=True, ans.crag_state="incorrect"`）；
- `assemble_context=True`：启用 `ContextAssembler` 执行跨版本冲突自动隔离、WeKnora MMR 去重、首尾锚定重排与 `<evidence id="E#">` 引用锚点 XML 封装；
- 返回 `RAGAnswer`（含 `answer`、`hits`、`model`、`latency_ms`、`prompt_tokens`、`completion_tokens`、`cache_hit_tokens`、`reranked`、`crag_state`、`refused`、`conflicts_detected`）。

#### `vision_ask(question, *, vision_index_path=None, top_k=3, rerank=True, use_gmm=True) -> VisualAnswerResult`
自动发现工作空间中治理产出的 `vision_index.json`（或指定路径），经由 `VisualNativeRetriever`（`Qwen3-VL-Embedding/Reranker`）+ `ViDoRAG` 双分量 GMM 动态选页 → `AgenticVisualQA` 原图精读并输出答案。

#### `status() -> dict[str, Any]`
返回当前工作空间路径、向量引擎、已入库文档数、总向量条数及全部文档明细台账。

---

## 2. 六大命令行工具体系

安装 `omniloom` 后，系统自动注册 **6 个独立可执行命令**，满足「全栈一键编排」与「各子 SDK 独立脚本化调用」两类场景：

| 命令 | 对应子模块 | 定位与常用场景 |
| :--- | :--- | :--- |
| `omniloom` | `omniloom.cli.main` | 全局体检、`.env` 生成、端到端 `ingest`/`search`/`ask`，并可作为 `llm`/`vdb`/`govern`/`chunk`/`retrieve` 统一转发门面 |
| `omniloom-llm` | `omniloom.models.cli` | 独立大模型/视觉/Embedding/Reranker/OCR 命令行工具 |
| `omniloom-vdb` | `omniloom.stores.cli` | 独立多向量库建表、入库、过滤检索、统计与基准压测工具 |
| `omniloom-govern` | `omniloom.governance.cli` | 独立全格式文档治理、魔数探测、门禁审计与格式探测工具 |
| `omniloom-chunk` | `omniloom.chunking.cli` | 独立 16 策略切片、文档画像、策略压测、入库与检索工具 |
| `omniloom-retrieve` | `omniloom.retrieval.cli` | 独立查询变换、多路混合检索、指令精排/CRAG、压缩组装与视觉原生多模态工具 |

> 提示：`omniloom llm|vdb|govern|chunk|retrieve ...` 与直接执行 `omniloom-llm|vdb|govern|chunk|retrieve ...` 参数完全一致。

---

## 3. 各命令行高频用法速查

### 3.1 总入口 `omniloom`

```bash
# 查看版本与环境诊断（.env、7 大向量库驱动、LibreOffice 就绪状态）
omniloom --version
omniloom doctor
omniloom doctor --json

# 在当前工程根目录生成 .env 配置模板
omniloom init-env

# 端到端一键入库（单文件或整个目录），支持任选向量引擎与自动画像
omniloom ingest ./docs/ --workspace ./my_kb --engine qdrant --auto-profile

# 语义检索（支持标量过滤 JSON 与 Reranker 精排）
omniloom search "DDPM 简化的训练目标是什么" -w ./my_kb --engine qdrant --rerank --top-k 5

# 端到端 RAG 溯源问答
omniloom ask "汇总这份技术文档的核心架构与实测结论" -w ./my_kb --engine qdrant --rerank
```

### 3.2 大模型客户端 CLI：`omniloom-llm`

```bash
omniloom-llm init-env                                      # 生成 .env 模板
omniloom-llm doctor                                        # 检查模型配置与端点摘要（自动脱敏）
omniloom-llm chat "用三句话解释 HNSW 索引原理" --stream     # 流式对话并打印耗时与 Token 成本
omniloom-llm vlm ./chart.png "提取图中各季度营收数值"       # 多模态视觉理解
omniloom-llm embed "向量检索" "知识治理" --dimensions 512   # 硅基流动 Embedding + MRL 降维
omniloom-llm rerank "注意力机制" -d "缩放点积" -d "Redis 缓存"  # 硅基流动交叉精排
omniloom-llm ocr ./scan.pdf --model PaddleOCR-VL-1.8       # 百度 PaddleOCR 异步解析
```

### 3.3 异构向量库 CLI：`omniloom-vdb`

```bash
omniloom-vdb engines                                       # 列出全部 7 套向量引擎与就绪状态
omniloom-vdb create --engine qdrant --path ./vdb --collection demo --dim 512
omniloom-vdb upsert --engine qdrant --path ./vdb --collection demo --input ./records.jsonl
omniloom-vdb search --engine qdrant --path ./vdb --collection demo --vector "[0.1, ...]" --filter '{"dept":"rd"}'
omniloom-vdb stats --engine qdrant --path ./vdb --collection demo
omniloom-vdb bench --engines numpy,faiss,qdrant,milvus,chroma,lancedb --n 2000 --dim 128
```

### 3.4 知识治理 CLI：`omniloom-govern`

```bash
omniloom-govern formats                                    # 查看全部 16+ 文档格式解析器状态
omniloom-govern detect ./suspicious_file.pdf               # 二进制魔数探测与扩展名伪装检测
omniloom-govern file ./paper.pdf -o ./governed_out         # 治理单文件（离线高速模式）
omniloom-govern file ./paper.pdf -o ./governed_out --cloud-pdf --vlm --vision-index  # 开启云端增强
omniloom-govern dir ./raw_docs -o ./governed_out           # 批量治理目录（含去重与门禁清单）
omniloom-govern audit ./governed_out                       # 对治理产物执行自动化质量门禁审计
```

### 3.5 文档切片 CLI：`omniloom-chunk`

```bash
omniloom-chunk list                                        # 查看 5 大家族 16 种切片策略
omniloom-chunk profile ./governed_out/paper.md             # Layer 2 文档画像分析与最佳配方推荐
omniloom-chunk benchmark ./governed_out/paper.md           # Layer 3 多策略对比压测
omniloom-chunk chunk ./governed_out/paper.md --strategy ir_rechunk --max-tokens 380
omniloom-chunk ingest ./governed_out/paper.md --backend faiss --db-dir ./kb --auto-profile
omniloom-chunk search "缩放点积公式" --backend faiss --db-dir ./kb --top-k 5
omniloom-chunk status --backend faiss --db-dir ./kb
```

### 3.6 混合检索、后检索与视觉多模态 CLI：`omniloom-retrieve`

```bash
omniloom-retrieve transform "机台掉频怎么处理" --mode lexical --json
omniloom-retrieve search "一线城市差旅住宿上限" --corpus ./corpus.json --mode adaptive --json
omniloom-retrieve rerank "差旅住宿上限" --docs ./candidates.json --instruction "优先 2025 现行制度" --listwise
omniloom-retrieve rerank "CEO 买游艇报销编号" --docs ./candidates.json --crag --json
omniloom-retrieve assemble "差旅与预算汇总" --docs ./candidates.json --budget 620 --json
omniloom-retrieve vision-index ./paper.pdf -o ./vision_out --dpi 150
omniloom-retrieve vision-search "Table 1 FID score" --index ./vision_out/vision_index.json --rerank --gmm --ask
omniloom-retrieve vision-tool ./skewed_scan.png -o ./fixed_out --deskew --enhance
```
