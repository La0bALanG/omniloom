# OmniLoom 智能文档切片 SDK 开发手册（`omniloom.chunking`）

## 1. 模块定位与核心设计原则

`omniloom.chunking` 是 OmniLoom 全栈 RAG 基础设施中的智能文档切片与入库编排子 SDK。它在设计上聚焦四个核心工程问题：

1. **双轨无损消费治理产物**：直接承接 `omniloom.governance` 产出的同构 Markdown（`.md`）与伴生结构化 IR（`.content_list.json`），自动吸收 YAML Frontmatter 业务标签、过滤页眉/页脚/页码版面噪声，并将 Markdown 行号包络（`md_source_map`）、多页 PDF 物理坐标框（`pdf_source_map`）与视觉资产 URI（`asset_uris`）无损透传到每一个切片。
2. **5 大家族 16 种切片策略与三层自动选型架构**：覆盖规则基线、结构感知与代码 AST、向量语义断点、层次多表征、前沿 LLM 增强与单文档五模态块级异构路由（Layer 1），并提供毫秒级文档多模态静态画像（Layer 2）与离线双层基准自动选型（Layer 3）。
3. **检索文本与展示文本解耦 + 8 项上线前质量门禁**：每个 `Chunk` 将 `index_text`（带层级面包屑、业务标签或语境导语，供 Embedding/BM25 建索）与 `display_text`（干净原文，供 LLM 生成与前端高亮展示）解耦，入库前自动过 8 项结构质量门禁（空片、未闭合围栏、未闭合公式、治理注释泄露、无头残表、断链、孤儿标题、图文分离）。
4. **完全解耦模型与存储依赖**：所有纯规则、结构、IR、五模态块级路由与文档画像路径保持**纯离线零 API 密钥 100% 可用**；需要 Embedding/LLM 能力时统一接收 `ModelClientProtocol`（缺省按需懒加载 `omniloom.models.OmniModelClient`）；向量持久化与父块回查统一委托给 `omniloom.stores`（一步解锁 `qdrant` / `milvus` / `chroma` / `lancedb` / `faiss` / `redis` / `numpy` 全部 7 大后端与 `SQLiteDocStore`）。

### 安装方式

```bash
# 仅安装 OmniLoom 核心包（已内置全部 16 种切片策略框架、tiktoken、markdown-it-py 与 numpy 兜底存储）
pip install omniloom

# 安装 tree-sitter Python AST 语法树解析扩展（供 ASTCodeChunker 与 HybridModalChunker 代码块精切使用）
pip install "omniloom[ast]"

# 安装常用向量库后端（按需单选，或使用 stores 一次全装）
pip install "omniloom[qdrant,faiss]"
pip install "omniloom[stores]"

# 一键安装全部扩展（文档治理 + 向量库 + AST + BM25）
pip install "omniloom[all]"
```

---

## 2. 快速上手：5 分钟跑通全模态切片与端到端入库检索

### 2.1 纯离线切分与 8 项质量门禁（零 API 密钥）

```python
from pathlib import Path
from omniloom.chunking import (
    ChunkDocument,
    DocumentProfiler,
    HybridModalChunker,
    validate_chunks,
)

# 1. 加载经 omniloom.governance 治理后的 .md 文件（自动配对同名 .content_list.json）
doc = ChunkDocument.from_file(Path("governed_out/pdf/architecture_spec.md"))

# 2. Layer 2 毫秒级多模态静态画像，自动识别文档体裁并生成推荐切片配方
profiler = DocumentProfiler(default_max_tokens=260)
profile = profiler.profile(doc)
print(f"文档体裁：{profile.detected_archetype}，推荐配方：{profile.recommended_recipe.recipe_name}")

# 3. Layer 1 使用推荐配方驱动五模态块级异构切片器执行切分
chunker = HybridModalChunker(recipe=profile.recommended_recipe)
chunks = chunker.chunk(doc)

# 4. 运行 8 项自动化结构质量门禁（含孤儿标题与图文绑定严格检测）
report = validate_chunks(
    chunks,
    strict_table_header=True,
    strict_orphan_heading=True,
    strict_visual_binding=True,
)
assert report.passed, f"质检未通过：{report.issues}"
print(f"切分完成：{report.total_chunks} 片，P50={report.p50_tokens} tok，P90={report.p90_tokens} tok")
```

### 2.2 端到端入库与溯源检索（对接 `OmniModelClient` + `omniloom.stores`）

```python
from omniloom.chunking import IngestionPipeline
from omniloom.models import OmniModelClient

# 1. 初始化统一模型客户端（从当前项目 .env 读取 SILICONFLOW_API_KEY / OMNILOOM_LLM_API_KEY）
client = OmniModelClient(env_file=".env")

# 2. 初始化端到端入库管线：仅修改 backend 即可在 7 种向量库后端间无缝切换
pipe = IngestionPipeline(
    backend="qdrant",           # 可选：qdrant / milvus / chroma / lancedb / faiss / redis / numpy
    db_dir="./omniloom_kb",
    collection_name="tech_kb",
    model_client=client,
)

try:
    # 3. 按文档自动画像选配方切分、8 项门禁严格阻断校验、向量化并按 doc_id 幂等落盘
    receipt = pipe.ingest_document(
        "governed_out/pdf/architecture_spec.md",
        auto_profile=True,
        labels={"dept": "platform", "version": "v2.0"},
        strict_gate=True,
    )
    print(f"入库完成：向量片={receipt['vector_chunks']}，PDF坐标片={receipt['pdf_bbox_chunks']}")

    # 4. 执行语义检索：默认自动屏蔽 reference/toc 噪音，命中子块时自动从 SQLiteDocStore 回查完整父块
    hits = pipe.search(
        query="推理网关在熔断触发后如何恢复放行？",
        top_k=5,
        labels_filter={"dept": "platform"},
    )
    for hit in hits:
        print(f"#{hit.rank} score={hit.score:.4f} path={hit.section_path} pdf_bboxes={len(hit.pdf_source_map)}")
        print(hit.generation_text[:200])
finally:
    pipe.close()
```

---

## 3. 5 大家族 16 种内置切片策略选型速查表

导入 `omniloom.chunking` 时会自动注册全部 16 种内置策略，均可通过 `create_chunker(strategy_name, **kwargs)` 动态实例化或由 `IngestionPipeline` 自动装配回调。

| 策略注册名 | 实现类 | 所属家族 | 模型依赖 | 核心原理与工程特点 | 推荐适用场景 |
| --- | --- | --- | --- | --- | --- |
| `fixed_token` | `FixedTokenChunker` | `rule_based` | 无 | 固定 Token 滑窗 + 重叠步长切分（支持 tiktoken BPE 与离线启发式降级） | 基线对照、极简日志流或低延迟粗切 |
| `recursive_char` | `RecursiveCharChunker` | `rule_based` | 无 | 11 级中英引号感知递归分隔 + $O(\log L)$ 右半区二分查找精确重叠 | 纯文本/无标题文章的高强度 CPU 基线 |
| `sentence_window` | `SentenceWindowChunker` | `rule_based` | 无 | 单句建索 + 挂载前后 $N$ 句 `window_context` 扩展生成窗口 | 精确事实定位且需保留周边语境的 QA |
| `markdown_hierarchy` | `MarkdownHierarchyChunker` | `structure_aware` | 无 | 解析 ATX 标题树、代码/公式保护、超长简单表自动重复表头与面包屑注入 | 结构规整的纯 Markdown 技术文档 |
| `ir_rechunk` | `IRRechunker` | `structure_aware` | 无 | 双轨入口（直通 `content_list.json` 或 Markdown AST）、零孤儿标题树装箱、图文绑定、参考文献隔离与双向 SourceMap | 通用企业 PDF/Office 治理产物主力生产策略 |
| `hybrid_modal` | `HybridModalChunker` | `structure_aware` | 按需 | **Layer 1 旗舰**：单文档五模态块级异构路由（代码 AST 级联 + 公式绑定拆步 + 表格分级/键值 + 文本多内核 + 视觉绑定）+ 正交上下文增强层 | **默认推荐**：代码/公式/表格/图表混排复杂文档 |
| `ast_code` | `ASTCodeChunker` | `structure_aware` | 无（可选 `omniloom[ast]`） | CMU cAST Split-then-Merge 算法：基于 `tree-sitter` 按类/函数拆解并贪心合并兄弟节点，缺扩展优雅降级 | 独立源代码仓库索引与代码问答 |
| `semantic_breakpoint` | `SemanticBreakpointChunker` | `semantic` | Embedding | 计算相邻句滑窗向量余弦距离，在高于分位数阈值处切分，内置最小/最大 Token 护栏 | 缺乏标题层级的多主题长叙述文、会议纪要 |
| `sdpm` | `SDPMChunker` | `semantic` | Embedding | 双通道语义合并：先相邻句聚类，再跨 `skip_window` 重连被短暂插叙打断的同主题段落 | 口语访谈、长播客逐字稿、主题往复讨论文档 |
| `parent_child` | `ParentChildChunker` | `hierarchical` | 无 | Small-to-Big 双层索引：小粒度子块入向量库提精准度，命中后按 `parent_id` 回查完整父块送 LLM | 兼顾高精度检索与完整上下文生成的通用企业库 |
| `multi_representation` | `MultiRepresentationChunker` | `hierarchical` | LLM | 为每个原文父块生成浓缩摘要 + $N$ 条假设性用户提问建索，命中后回查完整父块 | 规章制度、FAQ 鸿沟大、口语问法多样的场景 |
| `doc_summary` | `DocSummaryChunker` | `hierarchical` | 可选 LLM（支持离线抽提降级） | 短文直出摘要 + 长文两阶段 Map-Reduce 归约全篇宏观摘要，同步保留底层章节切片 | 需要回答“全文核心结论/综述对比”的宏观提问 |
| `contextual_retrieval` | `ContextualRetrievalChunker` | `frontier_llm` | LLM（支持 Prefix Caching） | 将恒定全文置于 System Prompt 触发前缀缓存，为每个孤立切片前置 1~2 句全局语境导语并记录缓存命中账本 | 代词指代密集、跨页参数易丢失的高价值知识库 |
| `proposition` | `PropositionChunker` | `frontier_llm` | LLM | Dense X Retrieval 原子命题拆解：消解所有代词，输出单事实自包含命题并挂接原父块窗口 | 合同条款、合规规则、精确数值核查 |
| `agentic_meta` | `AgenticMetaChunker` | `frontier_llm` | LLM | 对编号句序列由 LLM 判定主题跃迁下标并给出理由，100% 保留原文字符零改写幻觉 | 高敏感金融/医疗/法务文档的逻辑边界划分 |
| `late_chunking_approx` | `LateChunkingApproximator` | `frontier_embedding` | Embedding 或本地 Hidden States | 记录每个跨度精确字符偏移 `[span_start, span_end]`，支持原生 Token 级均值后池化与 API 上下文融合近似双路径 | 长上下文指代保留与高性价比语境向量编码 |

---

## 4. Layer 1 / Layer 2 / Layer 3 三层智能选型工作流

在真实企业知识库落地中，单靠拍脑袋选一个固定策略往往顾此失彼（例如同一篇技术白皮书内既有 800 Token 的 Python 代码类、多步 LaTeX 推导公式、宽参数表格，又有架构拓扑图与参考文献）。`omniloom.chunking` 将切片决策解耦为三层协同架构：

```text
原始治理资产 (.md + .content_list.json)
        │
        ▼
[Layer 2] DocumentProfiler（1~5ms 零 LLM 白盒多模态画像，可选 1 次文档级 LLM 复核）
        │ 产出：DocumentProfile + 推荐配方 + 候选对比配方集
        ▼
[Layer 3] ChunkStrategyBenchmarker（冷启动离线抽样双层基准选型）
        │ Round 1: 8 项结构门禁 + Python AST 合法率 + Embedding 截断体检 -> 0~100 结构健康分
        │ Round 2: 跨模态评测题 Recall@1 / Recall@3 / MRR@5 -> 综合帕累托排名
        │ 产出：固化最优配方 recipe.json
        ▼
[Layer 1] HybridModalChunker + BlockHandlerRouter（生产入库执行期 100% 按配方确定性执行）
        │ 同一文档内部按 Block 模态差异化路由（code / formula / table / text / visual）+ 正交增强层
        ▼
8 项自动化质检门禁 -> omniloom.models 向量化 -> omniloom.stores（7 大后端 + SQLiteDocStore）
```

### 4.1 Layer 1：五模态块级异构路由（`HybridModalChunker` & `BlockHandlerRouter`）

`BlockRoutingPolicy` 控制单文档内部五类模态的处理策略：

| 字段名 | 可选值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `text_strategy` | `recursive_char` \| `semantic` \| `sentence_window` | `recursive_char` | 普通正文超预算拆片内核 |
| `code_strategy` | `auto_cascade` \| `atomic_keep` \| `ast_code` \| `code_fallback` | `auto_cascade` | `auto_cascade` 执行三级确定性级联：预算内整块保留 -> Python 走 `tree-sitter` AST + `ast.parse` 语法门禁 -> 失败或非 Python 回退结构边界拆片并自动补齐闭合围栏 |
| `code_max_tokens` | `int` | `260` | 触发代码块拆分的 Token 阈值 |
| `table_strategy` | `auto_complexity` \| `row_kv` \| `header_repeat` \| `atomic_keep` | `auto_complexity` | 复杂合并单元格 HTML 表整表原子保护；简单 Markdown 管道表按行拆分重贴表头；`row_kv` 将宽表转为行级 `列名: 值` 语义卡片 |
| `formula_strategy` | `bind_and_split` \| `atomic_keep` | `bind_and_split` | 自动将公式后紧邻的“其中/where”变量定义段原地原子绑定；超长多步 `aligned` 推导按 `\\` 安全拆步并每片重包 `$$` 与环境标签 |
| `visual_strategy` | `compound_bind` \| `none` | `compound_bind` | 强制将图片链接、图注与 VLM 视觉理解摘要原子绑定在同一切片 |
| `reference_mode` | `isolate` \| `skip` \| `keep` | `isolate` | 参考文献区域打标 `chunk_role="reference"` 隔离，默认检索不召回 |
| `toc_mode` | `isolate` \| `skip` \| `keep` | `isolate` | 目录页区域打标 `chunk_role="toc"` 隔离 |

正交上下文增强层（`enhancement_mode`）独立于块级切分内核，支持：
- `"none"`：纯零 LLM 毫秒级切分；
- `"parent_child"`：底层五模态异构切分 + Small-to-Big 父子双层分流（调用 `chunk_with_parents()`）；
- `"doc_summary"`：底层五模态异构切分 + Map-Reduce 文档级宏观摘要（调用 `chunk_with_summary()`）；
- `"contextual_retrieval"`：对非隔离主体块叠加 Prefix Caching 语境导语。

```python
from omniloom.chunking import BlockRoutingPolicy, HybridModalChunker

policy = BlockRoutingPolicy(
    text_strategy="recursive_char",
    code_strategy="auto_cascade",
    code_max_tokens=240,
    table_strategy="row_kv",          # 宽规格表转为行级键值对
    formula_strategy="bind_and_split",
    visual_strategy="compound_bind",
    reference_mode="isolate",
)
chunker = HybridModalChunker(
    max_tokens=240,
    overlap_tokens=24,
    block_policy=policy,
    enhancement_mode="parent_child",
    parent_max_tokens=520,
)
pc_result = chunker.chunk_with_parents("governed_out/md/multimodal_handbook.md")
print("父块数:", len(pc_result.parents), "子块数:", len(pc_result.children))
print("块级路由审计账本:", chunker.last_stats["routing_decisions"])
```

### 4.2 Layer 2：文档静态画像与 7 套内置配方（`DocumentProfiler`）

`DocumentProfiler` 通过双轨 IR 统计各模态占比、超长代码块语言分布、简单/复杂表计数、标题密度与指代代词密度，白盒输出体裁原型（`multimodal_hybrid` / `tech_code_doc` / `academic_paper` / `table_heavy_spec` / `unstructured_prose` / `general_structured`）与推荐 `ChunkingRecipe`。

内置 7 套生产与对照配方（可通过 `get_builtin_recipe(name)` 或 `list_builtin_recipes()` 查看）：
1. `multimodal_hybrid`：全模态混排技术文档旗舰配方
2. `tech_code_doc`：代码密集型开发手册/API 规范配方
3. `academic_paper`：学术论文/数学推导配方（强参考文献隔离 + 公式绑定拆步）
4. `table_heavy_spec`：宽表规格书配方（`table_strategy="row_kv"`）
5. `unstructured_prose`：无标题长段叙述/纪要配方（高代词密度自动叠加 `parent_child`）
6. `hybrid_parent_child`：全模态异构路由 + Small-to-Big 父子增强高阶配方
7. `baseline_ir_atomic`：传统 IR 硬原子对照基线（供 Layer 3 对比验证收益）

```python
from omniloom.chunking import ChunkingRecipe, DocumentProfiler, get_builtin_recipe

profiler = DocumentProfiler(default_max_tokens=260)

# 单文档毫秒级纯离线画像并固化为 recipe.json
profile = profiler.profile("governed_out/pdf/paper.md")
profile.recommended_recipe.to_json_file("./recipes/paper_recipe.json")

# 后续生产流水线直接加载固化配方，零重复推断
recipe = ChunkingRecipe.from_json_file("./recipes/paper_recipe.json")

# 若面对模糊体裁，也可开启每篇文档最多 1 次的 LLM 体裁复核
# profile_llm = profiler.profile("governed_out/pdf/paper.md", use_llm=True, model_client=client)

# 批量语料库画像，同时派生适合 Layer 3 对比的候选配方集
profiles, corpus_recipe, candidates = profiler.profile_corpus(
    ["governed_out/pdf/paper.md", "governed_out/docx/rd_spec.md"]
)
```

### 4.3 Layer 3：离线双层多配方自动基准选型（`ChunkStrategyBenchmarker`）

在冷启动接入新知识库时，抽取 3~10 篇代表性文档跑一次 `ChunkStrategyBenchmarker`，即可得到量化的结构健康分与跨模态检索 Recall/MRR 榜单，自动导出帕累托胜出的 `best_recipe.json`：

```python
from omniloom.chunking import ChunkStrategyBenchmarker
from omniloom.models import OmniModelClient

# 方式 A：纯离线第一轮结构门禁快筛（零 API 密钥、毫秒级）
bench_offline = ChunkStrategyBenchmarker(max_embed_tokens=512)
struct_report = bench_offline.benchmark(
    docs_or_paths="governed_out/",
    candidate_recipes=["baseline_ir_atomic", "multimodal_hybrid", "table_heavy_spec"],
)
print("结构快筛胜出配方:", struct_report.winner_recipe.recipe_name)

# 方式 B：完整双层评测（结构健康分 + 真实 Embedding 跨模态 Recall@1/3 & MRR@5）
client = OmniModelClient(env_file=".env")
bench_full = ChunkStrategyBenchmarker(model_client=client, max_embed_tokens=512)
full_report = bench_full.benchmark(
    docs_or_paths="governed_out/",
    max_queries_per_modality=2,
    synthesize_with_llm=False,   # 设为 True 可启用 LLM 合成自然语言评测题（带原文锚点防幻觉校验）
)
full_report.winner_recipe.to_json_file("./recipes/winner_recipe.json")
for row in full_report.results:
    print(
        f"{row.recipe_name:20s} 综合={row.composite_score:.2f} 结构={row.structural_score:.1f} "
        f"R@3={row.recall_at_3:.1%} MRR@5={row.mrr_at_5:.4f} AST={row.ast_valid_code_ratio:.1%}"
    )
```

---

## 5. 公开数据契约、基础工具与 8 项自动化质量门禁

### 5.1 Pydantic v2 数据契约清单（`omniloom.chunking.schema`）

| 模型类 | 核心职责与关键字段 |
| --- | --- |
| `ContentBlock` | 对齐 OmniLoom Governance 与 MinerU V2 的结构化 IR 块（`block_id`, `block_type`[别名 `type`], `text`, `heading_level`, `page_num`, `bbox`, `md_source_map`, `pdf_source_map`, `asset_uri`, `img_path`） |
| `ChunkDocument` | 统一输入文档契约（`doc_id`, `content`, `source_name`, `doc_type`, `labels`, `content_list`），提供 `ChunkDocument.from_file(path)` 自动配对伴生 `.content_list.json` |
| `ChunkMetadata` | 切片全血缘元数据（`doc_id`, `strategy`, `chunk_role`, `section_path`, `page_num`, `page_nums`, `md_source_map`, `pdf_source_map`, `asset_uris`, `labels`, `parent_id`, `child_ids`, `prev_chunk_id`, `next_chunk_id`, `window_context`, `context_prefix`, `extra`） |
| `Chunk` | 标准化切片实体（`chunk_id`, `index_text`, `display_text`, `token_count`, `char_count`, `non_ws_chars`, `metadata`），提供 `generation_text()` 自动返回扩展上下文或展示正文 |
| `BlockRoutingPolicy` | Layer 1 五模态块级路由策略表 |
| `ChunkingRecipe` | 可序列化复用的完整切片配方，提供 `to_json_file(path)` 与 `ChunkingRecipe.from_json_file(path)` |
| `DocumentProfile` | Layer 2 文档多模态结构画像与白盒推荐报告 |
| `SyntheticEvalQuery` | Layer 3 跨模态评测题契约（`query_id`, `query`, `modality`, `source_doc_id`, `must_contain`） |
| `RecipeEvalResult` | 单配方双层评分成绩单（结构分、AST 合法率、超限率、Recall@1/3、MRR@5、分模态召回、综合帕累托分） |
| `BenchmarkReport` | Layer 3 基准选型总报告（含 `winner_recipe`、`winner_reason`、`results`、`queries`） |
| `ParentChildResult` | 父子双层切分输出（`parents`, `children`） |
| `MultiRepResult` | 多表征索引输出（`parents`, `index_chunks`） |
| `DocSummaryResult` | Map-Reduce 文档级摘要输出（`doc_summary`, `section_chunks`, `map_summaries`, `used_map_reduce`） |
| `IngestionBundle` | 端到端入库包契约（`vector_chunks`, `docstore_parents`, `doc_summary_chunk`, `vision_assets`, `use_late_vectors`, `validation`） |
| `SearchHit` | 端到端检索命中契约（含 `rank`, `score`, `resolved_from_docstore`, `md_source_map`, `pdf_source_map`, `asset_uris`, `generation_text`） |
| `MultiIndexResult` | 四通道多索引路由结果（`vector_bm25_chunks`, `graph_chunks`, `doc_summary_chunk`, `vision_assets`） |
| `ValidationReport` | 8 项自动化结构门禁定量报告（含 `passed`, 8 项缺陷计数, `min/p50/p90/max_tokens`, `issues`） |

### 5.2 核心基类与文本/坐标处理工具（`omniloom.chunking.base`）

- `BaseChunker`：全部切片策略抽象基类，提供统一模板方法 `chunk()`、`chunk_batch()`、`normalize_document()`、`build_chunk()`。
- `TokenCounter(encoding_name="cl100k_base", allow_fallback=True, max_cache_size=8192)`：内置本地离线词表探测、记忆化缓存与防无空格长串低估的启发式降级。
- `parse_governed_markdown(raw_text)`：拆解 YAML Frontmatter、剥离后的正文与 `<!-- rag:* -->` 结构化锚点。
- `strip_rag_comments(text)`：彻底清除治理注释，杜绝污染向量与 BM25 索引。
- `split_sentences(text)`：保护小数、版本号、代码围栏与中英文引号边界的断句器。
- `format_metadata_prefix(source_name, section_path, labels, style)`：组装 `> Hierarchy:` 与 `> Labels:` 双前缀。
- `merge_md_source_maps(maps)` / `merge_pdf_source_maps(maps)`：精确合并 Markdown 行号区间包络 `[min, max]` 与多页 PDF bbox 坐标并集。
- `link_chunks_doubly(chunks)`：为有序切片序列自动补齐 `prev_chunk_id` / `next_chunk_id` 双向链表。
- `extract_business_labels(frontmatter, metadata, explicit_labels)`：按白名单维度提取结构化业务标签。
- `count_non_ws_chars(text)`：计算剔除缩进空白后的有效字符数（cAST 算法核心度量）。
- `classify_table_complexity(table_text)`：判定简单 Markdown 表与复杂合并单元格 HTML 嵌套表。
- `SimpleSemanticTextSplitter`：可独立复用的 11 级引号感知 + $O(\log L)$ 二分查找精确重叠切分内核。

### 5.3 8 项自动化结构质量门禁（`omniloom.chunking.validator`）

`validate_chunks(chunks, parent_chunks=None, min_non_ws_chars=2, strict_table_header=True, strict_orphan_heading=False, strict_visual_binding=False)` 逐片执行 8 项自动化巡检：

1. **空片/极短废片**（`empty_chunks`）：校验 `non_ws_chars >= min_non_ws_chars`；
2. **围栏代码块平衡**（`unbalanced_code_fences`）：拦截被拦腰斩断的未闭合 ```` ``` ```` / `~~~`；
3. **块级数学公式平衡**（`unbalanced_math_blocks`）：排除代码块与行内代码字面量后校验 `$$` 成对闭合；
4. **治理注释零泄露**（`leaked_rag_comments`）：严禁 `<!-- rag:` 残留至 `index_text`；
5. **表格表头完整性**（`broken_table_headers`）：多行管道表必须包含 `| --- |` 分隔线，杜绝无头残表；
6. **双向链表与父块外键完整性**（`broken_links`）：校验 `prev_chunk_id`、`next_chunk_id` 与 `parent_id` 零悬空；
7. **孤儿标题检测**（`orphan_headings`）：识别仅有标题行无正文的空壳切片；
8. **图文视觉绑定检测**（`broken_visual_bindings`）：识别丢失原图链接的孤立 VLM 视觉摘要块。

配套高阶评估函数：
- `evaluate_python_code_ast_ratio(chunks) -> tuple[float, int, int]`：抽取全部 Python 围栏代码块并用 `ast.parse` 校验语法合法率；
- `compute_structural_score(chunks, report, max_embed_tokens=512, tiny_token_threshold=25) -> dict[str, Any]`：结合 8 项门禁、超 Embedding 上限溢出幅度、碎片率与 Python AST 合法率计算 0~100 综合结构健康分。

---

## 6. 自定义切片策略插件注册指南（`@register_chunker`）

业务团队无需修改 `omniloom` 源码，只需继承 `BaseChunker` 并使用 `@register_chunker` 装饰器即可热注册私有切片策略，注册后立刻支持 `create_chunker()`、`IngestionPipeline` 与 `omniloom-chunk` 全链路调用：

```python
from omniloom.chunking import (
    BaseChunker,
    Chunk,
    ChunkDocument,
    create_chunker,
    register_chunker,
)


@register_chunker("faq_pair", overwrite=True)
class FAQPairChunker(BaseChunker):
    """按空行切分 Q/A 客服问答对的自定义插件示例。"""

    strategy_family = "custom"
    description = "按标准问答对边界切分企业客服 FAQ 知识库"

    def __init__(self, min_chars: int = 10, **kwargs) -> None:
        super().__init__(**kwargs)
        self.min_chars = min_chars

    def _chunk_document(self, doc: ChunkDocument) -> list[Chunk]:
        blocks = [b.strip() for b in doc.content.split("\n\n") if len(b.strip()) >= self.min_chars]
        chunks: list[Chunk] = []
        for idx, block in enumerate(blocks):
            chunks.append(
                self.build_chunk(
                    doc=doc,
                    chunk_index=idx,
                    index_text=block,
                    display_text=block,
                    block_types=["faq_pair"],
                )
            )
        return chunks


# 通过统一工厂动态创建并切分（双向链表由 BaseChunker.chunk 自动维护）
chunker = create_chunker("faq_pair", min_chars=8)
chunks = chunker.chunk("Q: 如何申请扩容？\nA: 提交工单至平台运维组。\n\nQ: 审批周期？\nA: 1 个工作日内。")
assert len(chunks) == 2
assert chunks[0].metadata.next_chunk_id == chunks[1].chunk_id
```

---

## 7. 对接 `OmniModelClient`、`omniloom.stores`（7 后端）与多索引路由

### 7.1 `ModelClientProtocol` 依赖注入与按需懒加载

所有需要 Embedding 或 LLM 的策略（`SemanticBreakpointChunker`、`SDPMChunker`、`MultiRepresentationChunker`、`DocSummaryChunker`、`ContextualRetrievalChunker`、`PropositionChunker`、`AgenticMetaChunker`、`LateChunkingApproximator`、`HybridModalChunker`、`DocumentProfiler`、`ChunkStrategyBenchmarker`、`MultiIndexChunkRouter`、`IngestionPipeline`）均遵循统一的优先级解析规则：

1. **显式函数回调优先**（`embed_fn` / `llm_fn` / `llm_chat_fn`）：便于接入本地 GPU 模型或离线单元测试 Stub；
2. **显式 `model_client` 注入次之**（推荐生产用法）：直接传入 `OmniModelClient` 实例复用其限流、熔断、重试与计费账本；
3. **缺省按需懒加载**：两者均未提供且确实执行到需要模型的路径时，自动懒加载 `OmniModelClient(env_file=...)`；若未配置 `.env` 会抛出携带配置指引的 `ConfigurationError`。

```python
from omniloom.chunking import create_chunker
from omniloom.models import OmniModelClient

client = OmniModelClient(env_file=".env")

# 1. 使用 SiliconFlow Embedding 驱动语义断点切片
sem_chunker = create_chunker("semantic_breakpoint", model_client=client, max_tokens=240)

# 2. 使用 DeepSeek Prefix Caching 驱动 Contextual Retrieval 并读取缓存命中账本
ctx_chunker = create_chunker("contextual_retrieval", model_client=client, base_max_tokens=200)
ctx_chunks = ctx_chunker.chunk(open("governed_out/md/ops_runbook.md", encoding="utf-8").read())
print("前缀缓存命中率:", ctx_chunker.last_cache_ledger["overall_cache_hit_rate_pct"], "%")
```

### 7.2 `IngestionPipeline` 与 7 大向量库后端切换

`IngestionPipeline` 底层完全委托给 `omniloom.stores.create_vector_store` 与 `omniloom.stores.SQLiteDocStore`，同时支持直接注入任意实现 `VectorStoreProtocol` 的 `vector_store` 与自定义 `doc_store`。

- **支持后端**（`SUPPORTED_BACKENDS`）：`qdrant`、`milvus`、`chroma`、`lancedb`、`faiss`、`redis`、`numpy`。
- **延迟初始化**：仅在执行 `ingest_document` / `ingest_directory` / `search` / `list_documents` 时才初始化存储句柄；单独调用 `prepare_bundle()` 纯切分质检不会在本地创建目录或打开数据库。
- **文档级幂等覆盖**：每次 `ingest_document()` 会先按 `doc_id` 原子删除向量库与 `SQLiteDocStore` 中的旧切片、旧父块与旧视觉资产，再写入最新版本，重复入库绝不产生脏旧副本。
- **跨后端一致检索语义**：默认排除 `("reference", "toc")` 角色噪音，支持 `labels_filter` 精确过滤、`doc_id_filter` 单文档限定、以及 `resolve_parent=True` 自动从 `SQLiteDocStore` 执行 $O(1)$ 父块回查并补全 `PDF bbox` 与视觉资产 URI。

```python
from omniloom.chunking import IngestionPipeline
from omniloom.models import OmniModelClient

client = OmniModelClient(env_file=".env")

# 示例 1：FAISS 本地引擎 + ParentChild 双层自动分流与父块回查
pipe = IngestionPipeline(
    backend="faiss",
    db_dir="./kb_faiss",
    collection_name="enterprise_docs",
    model_client=client,
)
try:
    receipts = pipe.ingest_directory(
        "governed_out/",
        strategy="parent_child",
        strategy_kwargs={"parent_max_tokens": 420, "child_max_tokens": 110},
        labels={"tenant": "acme"},
        strict_gate=True,
    )
    hits = pipe.search("核心服务的 P1 响应时效与赔付比例", top_k=3, labels_filter={"tenant": "acme"})
    for h in hits:
        print(h.rank, h.score, "父块回查=", h.resolved_from_docstore, h.source_name)
finally:
    pipe.close()

# 示例 2：无缝切换到 Redis 远端集群（透传引擎专属 kwargs）
# pipe_redis = IngestionPipeline(
#     backend="redis",
#     collection_name="enterprise_docs",
#     model_client=client,
#     redis_url="redis://127.0.0.1:6379/0",
# )
```

### 7.3 四通道多索引路由编排（`MultiIndexChunkRouter`）

同一份治理资产一次解析，同步生成面向四类异构检索通道的切片视图：

```python
from omniloom.chunking import MultiIndexChunkRouter

router = MultiIndexChunkRouter(
    vector_max_tokens=260,     # 通道 1：Vector + BM25 严格 1:1 chunk_id 对齐精细切片
    graph_max_tokens=1024,     # 通道 2：GraphRAG 实体三元组抽取大窗口切片
    graph_overlap_tokens=128,
    enable_doc_summary=True,   # 通道 3：Map-Reduce 文档级宏观摘要（未传 LLM 时离线抽提降级）
    reference_mode="isolate",
)
views = router.route("governed_out/pdf/architecture_spec.md")
print(
    f"Vector/BM25={len(views.vector_bm25_chunks)}, "
    f"Graph={len(views.graph_chunks)}, "
    f"DocSummary={'有' if views.doc_summary_chunk else '无'}, "
    f"VisionAssets={len(views.vision_assets)}"
)
```

---

## 8. `omniloom-chunk` CLI 命令行手册

安装 OmniLoom 后可直接使用 `omniloom-chunk` 命令行工具，支持 7 个完整子命令。

### 8.1 `list`：查看全部 16 种策略与 7 套内置配方

```bash
# 查看所有已注册切片策略及 7 套内置多模态配方路由矩阵
omniloom-chunk list
```

### 8.2 `profile`：Layer 2 文档多模态画像与导出 `recipe.json`

```bash
# 纯离线零 API 毫秒级画像，并将推荐最优配方固化导出为 recipe.json
omniloom-chunk profile -i governed_out/pdf/paper.md -o ./recipes/paper_recipe.json

# 对整个治理目录聚合画像，并可选叠加单次文档级 LLM 体裁复核
omniloom-chunk profile -i governed_out/ --use-llm --env-file .env -o ./recipes/corpus_recipe.json
```

### 8.3 `benchmark`：Layer 3 离线双层多配方自动选型

```bash
# 纯离线零 API 第一轮结构门禁快筛，导出结构分最优配方
omniloom-chunk benchmark -i governed_out/ --structural-only -o ./recipes/best_struct_recipe.json

# 完整双层对比（结构门禁 + 真实 Embedding 跨模态检索 Recall@1/3 & MRR@5）并导出详细雷达报告
omniloom-chunk benchmark -i governed_out/ \
  --recipes baseline_ir_atomic,multimodal_hybrid,table_heavy_spec,hybrid_parent_child \
  --max-embed-tokens 512 \
  --env-file .env \
  -o ./recipes/winner_recipe.json \
  --report ./reports/bench_report.json
```

### 8.4 `chunk`：单文件任意策略/配方切分与 8 项门禁质检

质检全部通过时退出码为 `0`，发现缺陷时退出码为 `2`（可直接接入 CI/CD 质量闸门）。

```bash
# 按指定策略切分单文件并打印 8 项质检明细
omniloom-chunk chunk -s hybrid_modal -i governed_out/pdf/paper.md --max-tokens 260

# 使用 Layer 2/3 固化的 recipe.json 切分并导出完整 IngestionBundle JSON
omniloom-chunk chunk -r ./recipes/winner_recipe.json -i governed_out/pdf/paper.md -o ./out/bundle.json

# 开启 Layer 2 自动画像切分并附加业务标签
omniloom-chunk chunk --auto-profile -i governed_out/docx/rd_spec.md --label dept=RD --label version=v2
```

### 8.5 `ingest`：端到端向量化与 7 后端幂等持久化入库

```bash
# 使用固化 recipe.json 将整个治理目录幂等入库至 Qdrant，并开启严格 8 项质检阻断
omniloom-chunk ingest -i governed_out/ \
  --recipe ./recipes/winner_recipe.json \
  --backend qdrant \
  --db-path ./omniloom_kb \
  --collection enterprise_kb \
  --label dept=platform \
  --strict-gate \
  --env-file .env \
  -o ./out/ingest_receipts.json

# 按每篇文档自动画像动态选配方入库至 FAISS 或 Milvus / Chroma / LanceDB / Redis / NumPy
omniloom-chunk ingest -i governed_out/ --auto-profile --backend faiss --db-path ./omniloom_kb --env-file .env
```

### 8.6 `search`：语义检索、噪音隔离、父块回查与 PDF bbox 溯源

```bash
# 默认屏蔽 reference/toc 噪音、自动回查 SQLiteDocStore 父块并展示 MD 行包络与 PDF 高亮坐标数
omniloom-chunk search -q "扩散模型前向加噪方差调度参数设置" \
  --backend qdrant \
  --db-path ./omniloom_kb \
  --collection enterprise_kb \
  --top-k 5 \
  --label dept=platform \
  --env-file .env

# 如需放行参考文献区域或关闭父块回查（调试模式）
omniloom-chunk search -q "Ho et al. 2020" --backend qdrant --db-path ./omniloom_kb --include-aux --no-parent-resolve
```

### 8.7 `status`：查看知识库总向量数与文档入库台账

```bash
# 审计当前持久化知识库的向量总数与每篇文档的策略、父块数、视觉资产数及更新时间
omniloom-chunk status --backend qdrant --db-path ./omniloom_kb --collection enterprise_kb
```

---

## 9. 异常体系与常见工程排查

`omniloom.chunking` 所有异常均继承自统一的 `omniloom.errors.OmniLoomError`，携带结构化 `code` 与 `details` 字段便于日志采集与告警：

| 异常类 | 触发场景 | 排查与处理建议 |
| --- | --- | --- |
| `StrategyNotFoundError` | `create_chunker()` 或 `DEFAULT_REGISTRY.get()` 传入未注册策略名 | 运行 `omniloom-chunk list` 确认策略名拼写，或确认自定义插件模块已被 import 触发 `@register_chunker` |
| `ValidationFailedError` | `IngestionPipeline` 开启 `strict_gate=True` 且 8 项结构质量门禁未通过 | 检查 `exc.details["issues"]` 定位具体缺陷切片（如规则策略 `fixed_token` 截断围栏/表格，建议切换为 `hybrid_modal` 或 `ir_rechunk`） |
| `OptionalDependencyError` | 显式设置 `ASTCodeChunker(require_ast=True)` 且未安装 `tree-sitter`，或选用的向量后端未装对应 extra | 按异常提示执行 `pip install "omniloom[ast]"` 或 `pip install "omniloom[<backend>]"` |
| `ConfigurationError` | 调用需模型能力的策略或 `ingest`/`search` 时未配置 `.env` 或缺少 API Key | 在项目根目录执行 `omniloom-llm init-env` 生成 `.env` 并填入 `SILICONFLOW_API_KEY` / `OMNILOOM_LLM_API_KEY`，或传入 `--env-file` |

### 常见工程排查要点

1. **离线环境首次初始化 `TokenCounter` 是否会阻塞外网下载 `cl100k_base`？**
   不会。`TokenCounter` 仅探测本地缓存目录（`TIKTOKEN_CACHE_DIR`、`~/.cache/tiktoken`、`data-gym-cache`），若未命中且 `allow_fallback=True`（默认），立即毫秒级切换为防长串低估的中英双语启发式计数器，绝不阻塞。
2. **为什么同一份 PDF 文档重复执行 `ingest` 不会导致向量条数翻倍？**
   `IngestionPipeline.ingest_document` 在写入前会先调用 `vector_store.delete(doc_id=doc.doc_id)` 与 `doc_store.delete_document(doc.doc_id)` 清理旧切片与旧父块。若希望同一文件按版本号并存，请在 Frontmatter 或 `ChunkDocument.doc_id` 中使用带版本号的唯一 `doc_id`。
3. **为什么 `search` 默认搜不到论文末尾的 References 条目？**
   `IRRechunker` 与 `HybridModalChunker` 默认将参考文献与目录页打标为 `chunk_role="reference"` / `"toc"`，`IngestionPipeline.search()` 默认配置 `exclude_roles=("reference", "toc")` 以防参考文献高词频污染正文召回。如确需检索参考文献，可传入 `exclude_roles=()` 或在 CLI 添加 `--include-aux`。
