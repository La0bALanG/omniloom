# 06 · 混合检索、后检索工程与视觉原生多模态 SDK 手册（`omniloom.retrieval` & `omniloom-retrieve`）

`omniloom.retrieval` 是 OmniLoom v0.2.0 新增的第五大生产级核心子包，将 **预检索查询优化**、**多路混合检索与治理**、**后检索精排 / CRAG / 上下文工程** 以及 **视觉原生多模态检索与主动视觉感知** 统一沉淀为解耦、可插拔、零硬编码的生产接口。

全子包坚守**单一模型调用源**原则：全部 LLM / VLM / Embedding / Reranker / VL-Embedding / VL-Reranker 请求统一经由 `omniloom.models.OmniModelClient` 执行，天然继承熔断器、双令牌桶限流、重试预算、费用账本与 `image_tokens > 0` 视觉熔断校验。

---

## 1. 可选依赖安装

```bash
# 按需仅安装检索与视觉多模态依赖
pip install "omniloom[retrieval]" -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或直接安装全量全家桶
pip install "omniloom[all]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 2. 统一领域数据契约与 `BaseRetriever` 协议

位于 `omniloom.retrieval.schema`：

| 类型 | 关键字段与用途 |
| :--- | :--- |
| `RetrievalDocument` | `chunk_id`、`doc_id`、`text`、`clean_text`、`parent_id`、`parent_text`、`section_path`、`department`、`effective_date`、`effective_year`、`status`（`active`/`deprecated`/`draft`）、`access_level`（`public`/`internal`/`confidential`）、`authority_score`、`summary`、`metadata` |
| `RetrievalHit` | `document: RetrievalDocument`、`score: float`、`source: str`、`rank: int`、`metadata` |
| `QueryTransformResult` | `original_query`、`strategy`、`queries: list[str]`、`filters: dict`、`latency_ms`、`guarded: bool`、`notes` |
| `ListwiseRerankResult` | `hits`、`order_indices`、`reason`（可审计推理依据）、`latency_ms`、`fallback_used` |
| `CRAGDecision` | `state`（`correct` / `ambiguous` / `incorrect`）、`action`、`top_score`、`initial_score`、`hits`、`rewritten_query`、`refused` |
| `ContextAssemblyResult` | `context`（XML 引用锚点文本）、`input_count`、`kept_count`、`used_tokens`、`kept_ids`、`conflicts_detected`、`evidence_map` |
| `VisualPageAsset` | `page_id`、`doc_id`、`page_num`、`image_path`、`width`、`height`、`dpi`、`asset_md5`、`patch_tokens_28x28`、`route_tier` |
| `GMMSelectionResult` | `selected_ids`、`dynamic_k`、`posteriors`、`scores`、`mu_high`、`mu_low`、`separation`、`decision_mode` |
| `VisualAnswerResult` | `question`、`answer`、`selected_pages`、`prompt_tokens`、`completion_tokens`、`latency_ms`、`gmm_result`、`tool_trace` |
| `BaseRetriever` | 借鉴 ApeRAG 统一多通道抽象基类，仅需实现 `channel_name` 与 `retrieve(query, *, top_k=5, filters=None, **kwargs) -> list[RetrievalHit]` 即可接入总控编排器 |

---

## 3. 预检索查询优化（`QueryTransformer`）

`QueryTransformer(model_client, term_weighter=None, fast_model=None)` 封装 7+1 种生产级查询变换策略：

| 方法 | 核心能力与内置防坑护栏 |
| :--- | :--- |
| `enrich_context(query, history)` | 多轮对话指代消解与上下文补全 |
| `expand_lexical(query)` | **零 LLM 毫秒级** RAGFlow 词性加权与领域同义词扩展（如“机台掉频”自动扩展“降频保护”） |
| `generate_multi_queries(query, num_queries=3)` | 多视角互补改写，可搭配总控批编码并发扇出 |
| `decompose(query, max_sub_queries=3)` | 将跨主题复合题拆解为原子子问题分别召回 |
| `step_back(query)` | Step-Back（`arXiv:2310.06117`）退一步高层原则抽象扩展 |
| `cot_expand(query)` | **BRIGHT（ICLR 2025）** 因果推理型 CoT 查询扩展 + 零私域编造清理护栏 |
| `hyde(query, guard_private_codes=True)` | HyDE 假设文档生成；检测到私域故障码/制度编码（如 `ERR-4093`、`SVC-05`）时自动熔断防参数编造 |
| `parse_self_query(query, max_access_level=...)` | 结构化过滤下推解析；强制剥离模型可能吐出的提权字段，锁定服务端 ACL |

```python
from omniloom.models import OmniModelClient
from omniloom.retrieval import QueryTransformer, RAGFlowTermWeighter

with OmniModelClient() as client:
    qt = QueryTransformer(client, term_weighter=RAGFlowTermWeighter())
    print(qt.expand_lexical("机台掉频怎么处理？").queries)
    print(qt.cot_expand("产线设备高频过热降频应先排查哪些水冷部件？").queries)
    print(qt.hyde("报警 ERR-4093 怎么排查？", guard_private_codes=True))  # guarded=True
    print(qt.parse_self_query("查 2025 年财务部差旅报销标准", max_access_level="public").filters)
```

---

## 4. 多路混合检索、融合校准与治理总控

### 4.1 词法、稀疏与原生多通道检索器

- **`RAGFlowTermWeighter`**：基于 `jieba.posseg` 实施专名/编码加权与虚词连续降权（不粗暴删词），初始化时自动将全部同义词表的 key 与 target 注册进 `jieba` 词典根治分词粒度漂移；缺失 `jieba` 时平滑降级至正则分词。
- **`BM25Retriever`**（`mode="standard" | "ragflow"`）、**`ExactIDRetriever`**（编号正则直查）、**`SparseLexicalRetriever`**（SPLADE/BM42 风格 `log(1+w)·IDF` 对数饱和稀疏权重，支持 `encode_sparse_vector` 直连 Qdrant）。
- **`DenseRetriever`**（支持 SHA-256 原子磁盘向量缓存）、**`SummaryRetriever`**（ApeRAG 文档级摘要通道）、**`ColBERTLateInteractionRetriever`**（懒加载多子句 `MaxSim`）、**`QdrantNativeHybridRetriever`**（单次 `Prefetch(dense + sparse)` + `Fusion.RRF / Fusion.DBSF` + 服务端硬 ACL Pre-Filter）。

### 4.2 融合校准、MMR 去重、时效权威治理与父块回溯

- 4 种分布校准归一化与融合：`fuse_rrf`（$k=60$，对 `500.0` 离群尖峰完全免疫）、`normalize_dbsf`（$\mu \pm 3\sigma$ 截断）、`normalize_zscore_sigmoid`、`normalize_minmax` 与统一入口 `fuse_score_dicts(..., method="dbsf"|"rrf"|"zscore"|"minmax")`。
- **`mmr_select(hits, doc_embeddings, *, top_k=5, lambda_mult=0.5, max_per_doc=None)`**：WeKnora 风格语义多样性去重，驱逐近重复抄送周报。
- **`apply_time_authority_governance(hits, query, ...)`**：指数半衰期时间衰减 × RAGFlow 文档权威度 × 废止状态乘法惩罚，自动检测 `"2024"/"旧版"/"历史"` 追溯意图并豁免衰减。
- **`expand_parent_context(hits)`**：Small-to-Big 父段回溯与同父兄弟子片自动合并。

### 4.3 `HybridRetrievalOrchestrator`（ApeRAG 风格自适应多通道总控）

```python
from omniloom.models import OmniModelClient
from omniloom.retrieval import HybridRetrievalOrchestrator, RetrievalDocument

docs = [
    RetrievalDocument(chunk_id="travel_2025__c01", doc_id="travel_2025", text="2025 一线城市住宿上限 720 元/晚", department="finance", effective_date="2025-07-01", status="active", access_level="public", authority_score=1.0),
    RetrievalDocument(chunk_id="travel_2024__c01", doc_id="travel_2024", text="2024 一线城市住宿上限 550 元/晚", department="finance", effective_date="2024-01-01", status="deprecated", access_level="public", authority_score=0.72),
]

with OmniModelClient() as client:
    orch = HybridRetrievalOrchestrator.from_documents(
        docs, model_client=client, enable_qdrant=True, cache_dir="./.emb_cache"
    )
    # 亦可通过 orch.register_retriever(visual_retriever) 接入视觉原生通道或自定义图谱通道
    hits = orch.retrieve_adaptive("一线城市差旅住宿上限是多少？", top_k=3, filters={"max_access_level": "public"})
```

---

## 5. 后检索优化：指令精排、Listwise、CRAG、压缩与 `ContextAssembler`

| 组件 | 核心能力 |
| :--- | :--- |
| `InstructionReranker` | 调用 `OmniModelClient.rerank(..., instruction=...)`，支持 Qwen3-Reranker 业务规则指令遵循及可选词法加权融合 |
| `ReasoningListwiseReranker` | 借鉴 Rank1/ReasonRank 的三阶段按需级联列表重排（强制 JSON 输出推理依据，异常自动安全回退） |
| `CRAGConfidenceGate` | 借鉴 CRAG（`arXiv:2401.15884`）实体锚定三态置信度门控：`correct` 直进、`ambiguous` 保主体改写重查、`incorrect` 零生成成本安全拒答 |
| `long_context_reorder` | `< 0.05 ms` 零成本 U 型首尾锚定重排（`[#1, #3, ..., #4, #2]`），抗 `Lost in the Middle` 与 `Context Rot` |
| `ContextCompressor` | 集成 `threshold_merge`、`extractive_compress`（Markdown 表格/代码块原子保护 + `NEGATION_GUARD_RE` 否定守卫）、`provence_prune`（ICLR 2025 风格交叉编码一体化句级剪枝）与 `llm_selective_compress` |
| `ContextAssembler` | 严格按“置信门控 → **先跨版本冲突检测与隔离** → **再 WeKnora MMR 去重** → 精确 Token 预算背包 → 首尾锚定 → `<evidence id="E#">` XML 引用封装”组装最终上下文 |

```python
from omniloom.models import OmniModelClient
from omniloom.retrieval import CRAGConfidenceGate, ContextAssembler, ContextCompressor, InstructionReranker

with OmniModelClient() as client:
    reranker = InstructionReranker(client)
    ranked = reranker.rerank_hits(
        "一线城市住宿上限是多少？",
        hits,
        top_n=5,
        instruction="优先 2025 现行正式制度，压低 2024 已废止历史版本。",
    )
    gate = CRAGConfidenceGate(client)
    decision = gate.evaluate("一线城市住宿上限是多少？", ranked, top_k=3)
    if not decision.refused:
        asm = ContextAssembler(max_budget_tokens=620).assemble(decision.hits, drop_superseded_deprecated=True)
        print(asm.context)
```

---

## 6. 视觉原生多模态检索与主动视觉感知

- **PDF 渲染与治理闭环**：`render_pdf_pages(pdf_path, out_dir, dpi=150)` 渲染高清页图并导出标准 `vision_index.json`；`load_vision_index(...)` 可直接读取 `omniloom.governance` 产出的 `vision_index.json` + `content_list.json` 实现治理到视觉检索的零摩擦衔接。
- **`VisualNativeRetriever(BaseRetriever)`**：零图注 `Qwen/Qwen3-VL-Embedding-8B` 原生像素检索（内置磁盘缓存与 `image_tokens > 0` 熔断校验）+ `Qwen/Qwen3-VL-Reranker-8B` 视觉交叉精排 + `GMMDynamicTopKSelector`（**ViDoRAG** 双分量 EM-GMM 动态选页）+ `hybrid_rrf_with_text` 双轨混合 RRF；同时实现 `BaseRetriever` 协议可直接注册进 `HybridRetrievalOrchestrator`。
- **多向量压缩与加速**：`TokenPatchPooler`（网格切块、2×2 Pooling 与 **Light-ColPali** 语义聚类 `semantic_token_merge` 4× 压缩）、`colpali_maxsim_score`、**Google `MuveraFDEEncoder`**（SimHash 非对称 FDE + 空桶汉明回填）、`QdrantMultiVectorStore`（单集合共存 `muvera_fde` + `colpali_patches(MAX_SIM)` 两阶段检索）与 `render_visual_grounding_heatmap`。
- **`VisualPerceptionToolkit` & `AgenticVisualQA`**：**Thinking-with-Images** 自动测角纠偏（`deskew_image`）+ 消彩噪保笔画伽马拉伸水印漂白（`enhance_contrast_and_denoise`）+ 局部精裁（`crop_bbox_norm`），以及 **VRAG-RL** 两轮 `Crop-and-Zoom` 主动缩放与跨页多图联合推理。

```python
from omniloom.models import OmniModelClient
from omniloom.retrieval import AgenticVisualQA, VisualNativeRetriever, render_pdf_pages

pages = render_pdf_pages("./docs/paper.pdf", "./vision_pages", dpi=150, pages=[1, 4, 5])
with OmniModelClient() as client:
    v_ret = VisualNativeRetriever(pages, model_client=client, cache_dir="./vision_cache")
    hits, gmm = v_ret.search_pages("Table 1 CIFAR-10 FID score of DDPM", top_k=3, rerank=True, use_gmm=True)
    ans = AgenticVisualQA(client).answer_pages("What is the FID score?", [h.page for h in hits])
    print(f"GMM dynamic_k={gmm.dynamic_k} | answer={ans.answer}")
```

---

## 7. 独立命令行工具 `omniloom-retrieve`（及 `omniloom retrieve`）

```bash
# 1. 查询变换（lexical / multi / decompose / step-back / cot / hyde / self-query）
omniloom-retrieve transform "机台掉频怎么处理" --mode lexical --json
omniloom-retrieve transform "报警 ERR-4093 排查步骤" --mode hyde --json

# 2. 多路检索（bm25 / ragflow_bm25 / sparse / dense / hybrid / qdrant / adaptive）
omniloom-retrieve search "一线城市差旅住宿上限" --corpus ./corpus.json --mode adaptive --top-k 5 --json

# 3. 指令感知精排 / Reasoning Listwise / CRAG 三态门控
omniloom-retrieve rerank "差旅住宿上限" --docs ./candidates.json --instruction "优先 2025 现行制度" --listwise
omniloom-retrieve rerank "CEO 买游艇报销编号" --docs ./candidates.json --crag --json

# 4. 5 大压缩或 ContextAssembler 冲突隔离 + XML 锚点打包
omniloom-retrieve assemble "差旅与预算汇总" --docs ./candidates.json --budget 620 --json
omniloom-retrieve assemble "专利奖金规定" --docs ./candidates.json --compress provence --prune-threshold 0.12

# 5. 视觉原生多模态：PDF 建页索引 -> 像素检索 + GMM 选页 + VLM 问答 -> 扫描件纠偏去水印
omniloom-retrieve vision-index ./paper.pdf -o ./vision_out --dpi 150
omniloom-retrieve vision-search "Table 1 FID score" --index ./vision_out/vision_index.json --rerank --gmm --ask
omniloom-retrieve vision-tool ./skewed_scan.png -o ./fixed_out --deskew --enhance
```
