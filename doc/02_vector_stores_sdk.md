# OmniLoom 异构向量库统一封装与向量计算 SDK 开发手册

本文档面向基于 `omniloom.stores` 与 `omniloom.vectors` 构建 RAG、多租户检索系统与 Agent 记忆层的 Python 研发工程师，完整覆盖统一工厂入口、七大向量库引擎配置对照、声明式标量过滤语法、Filtered-ANN 过滤坍塌治理、向量度量与量化压缩、`SQLiteDocStore` 持久化台账以及 `omniloom-vdb` 命令行工具。

---

## 1. 模块定位与核心设计原则

在真实 RAG 工程落地中，团队往往在原型期使用本地嵌入式向量库（如 NumPy / ChromaDB / Qdrant Local / Milvus Lite / LanceDB），而在高并发生产阶段迁移至分布式集群（Qdrant Cluster / Milvus Distributed / Redis Stack）。不同引擎在主键类型、距离返回口径（相似度 vs 距离 vs 平方距离）、过滤表达式语法和连接方式上差异巨大，导致切换存储引擎几乎等同于重写检索层。

`omniloom.stores` 与 `omniloom.vectors` 通过四项工程约束彻底解决上述割裂问题：

1. **单一入口零改动切换**：调用 `create_vector_store(engine=...)` 时，只需修改 `engine` 参数，业务侧全部建表、写入、过滤检索、幂等删除与重启恢复代码零修改即可在 `qdrant`、`milvus`、`chroma`、`lancedb`、`faiss`、`redis`、`numpy` 七大引擎间无缝切换。
2. **统一相似度降序语义**：无论底层引擎原生返回的是余弦相似度、余弦距离（`1 - cos`）、点积、欧氏距离还是平方 L2 距离，`search()` 返回的 `list[VectorSearchHit]` **一律按 `score` 降序排列，数值越大越相关**。
3. **严格按需懒导入（Lazy Import）**：核心包 `pip install omniloom` 仅依赖 `numpy` 与 Python 标准库；仅在真正实例化可选引擎时才动态导入对应 SDK，缺包时抛出携带精确 `pip install "omniloom[<extra>]"` 指引的 `OptionalDependencyError`。
4. **POSIX 原子文件系统自检**：嵌入式数据库（ChromaDB / LanceDB / Milvus Lite / Qdrant Local）依赖 SQLite WAL 或硬链接原子提交。`resolve_posix_db_dir()` 会在打开目录前自动探测目标磁盘是否支持 POSIX 硬链接，若检测到外置 exFAT/FAT32 或不支持原子锁的网络挂载盘，自动回退至本机系统临时盘并输出告警日志，防止底层报 `os error 45 / EOPNOTSUPP`。

### 安装方式

```bash
# 仅安装核心包（内置零依赖 numpy 引擎、SQLiteDocStore、MetadataFilter 与 omniloom.vectors）
pip install omniloom

# 按需安装单一向量库扩展
pip install "omniloom[faiss]"
pip install "omniloom[qdrant]"
pip install "omniloom[milvus]"
pip install "omniloom[chroma]"
pip install "omniloom[lancedb]"
pip install "omniloom[redis]"

# 一次性安装全部六大主流向量库扩展
pip install "omniloom[stores]"
```

---

## 2. 快速上手：5 分钟跑通跨引擎统一检索

下面示例演示“只改一个 `engine` 参数，业务代码完全不变”的端到端 CRUD、权限隔离过滤、文档级幂等覆盖与冷重启持久化恢复：

```python
from pathlib import Path
from omniloom.contracts import VectorRecord
from omniloom.stores import MetadataFilter, create_vector_store

# 将 engine 改为 "numpy" / "faiss" / "qdrant" / "milvus" / "chroma" / "lancedb" 均无需改动下方任何业务代码
ENGINE = "qdrant"
DB_DIR = Path("./vdb_workspace") / ENGINE

# 使用上下文管理器自动管理连接与本地文件锁释放
with create_vector_store(
    ENGINE,
    path=DB_DIR,
    collection_name="enterprise_kb",
    dimension=4,
    metric="cosine",
) as store:
    # 1. 创建或重建集合
    store.create_collection("enterprise_kb", dimension=4, metric="cosine", recreate=True)

    # 2. 批量幂等写入（支持原生标量字段 + 任意嵌套 dict/list 元数据）
    records = [
        VectorRecord(
            id="chunk_rd_01",
            vector=[0.98, 0.19, 0.0, 0.0],
            text="NT-X800-Pro 触发 ERR-4092 时需停机检测 J4 线束并更换 PT100-B 探头。",
            metadata={
                "doc_id": "manual_x800",
                "dept": "rd",
                "acl_role": "rd_staff",
                "effective_year": 2025,
                "status": "active",
                "tags": ["hardware", "err4092"],
            },
        ),
        VectorRecord(
            id="chunk_hr_2024",
            vector=[0.1, 0.99, 0.0, 0.0],
            text="2024 旧版差旅制度：一线城市住宿上限 500 元/晚（已废止）。",
            metadata={
                "doc_id": "travel_2024",
                "dept": "hr_admin",
                "acl_role": "public",
                "effective_year": 2024,
                "status": "deprecated",
            },
        ),
        VectorRecord(
            id="chunk_fin_secret",
            vector=[0.0, 0.0, 0.99, 0.1],
            text="【机密】公司高管年度薪酬激励与股权分配方案。",
            metadata={
                "doc_id": "exec_comp_2025",
                "dept": "finance",
                "acl_role": "finance_exec",
                "effective_year": 2025,
                "status": "active",
            },
        ),
    ]
    store.upsert(records, batch_size=128)

    # 3. 字典简写标量预过滤检索（按相似度降序返回）
    tech_hits = store.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=3,
        filters={"dept": "rd", "effective_year": {"$gte": 2025}, "status": {"$ne": "deprecated"}},
    )
    for hit in tech_hits:
        print(f"id={hit.id} score={hit.score:.4f} tags={hit.metadata.get('tags')} text={hit.text}")

    # 4. 流式 AST 权限隔离（普通员工仅可检索 acl_role == 'public'，严格杜绝越权召回高管机密）
    public_filter = MetadataFilter.eq("acl_role", "public") & MetadataFilter.ne("status", "deprecated")
    acl_hits = store.search([0.0, 0.0, 1.0, 0.0], top_k=5, filters=public_filter)
    assert all(h.metadata.get("acl_role") == "public" for h in acl_hits)

    # 5. 文档级幂等删除（文档修订重入库前先按 doc_id 清理全部历史切片）
    deleted_cnt = store.delete_by_doc_id("travel_2024")
    print(f"已清理历史旧制度切片数：{deleted_cnt}，当前剩余：{store.count()}")
```

---

## 3. 统一工厂入口、抽象基类与注册中心 API

### 3.1 工厂与注册表函数（`omniloom.stores`）

| 符号 | 签名 | 返回值 | 说明 |
| :--- | :--- | :--- | :--- |
| `create_vector_store` | `(engine: str, *, path=None, collection_name="default", dimension=None, metric="cosine", **kwargs)` | `BaseVectorStore` | 统一实例化入口，支持规范名与全部别名；未注册抛 `EngineNotSupportedError`，缺依赖抛 `OptionalDependencyError`。 |
| `list_vector_stores` | `()` | `list[dict[str, Any]]` | 返回全部已注册引擎的 `name`、`aliases`、`available`、`package`、`extra`、`description`。 |
| `register_vector_store` | `(name: str, *, aliases=(), required_modules=(), package_name="", extra="stores", description="")` | 装饰器 | 将自定义 `BaseVectorStore` 子类注册到全局注册中心。 |
| `get_default_registry` | `()` | `VectorStoreRegistry` | 获取全局默认注册表实例。 |
| `resolve_posix_db_dir` | `(path: str \| Path \| None, *, subname="omniloom_vdb", env_var="OMNILOOM_VDB_DIR")` | `tuple[Path, bool]` | 返回 `(安全持久化目录, 是否触发了非 POSIX 临时盘回退)`。 |
| `supports_posix_atomic_fs` | `(directory: Path)` | `bool` | 探测指定目录所在磁盘是否支持 POSIX 硬链接与原子文件锁。 |

### 3.2 `BaseVectorStore` 统一方法清单（严格实现 `VectorStoreProtocol`）

所有七大引擎适配器均继承自 `BaseVectorStore`，提供完全一致的公开方法与上下文管理协议：

| 方法 | 核心参数 | 返回值 | 说明 |
| :--- | :--- | :--- | :--- |
| `create_collection` | `(name=None, dimension=None, *, metric=None, recreate=False, **kwargs)` | `None` | 创建集合/表/索引；`recreate=True` 时先删后建；已存在且 `recreate=False` 时校验维度一致性。 |
| `has_collection` | `(name=None)` | `bool` | 判断指定集合是否存在。 |
| `drop_collection` | `(name=None)` | `None` | 删除集合及其全部数据（不存在时幂等静默返回）。 |
| `list_collections` | `()` | `list[str]` | 按字典序返回当前存储实例内全部集合名。 |
| `upsert` | `(records: Sequence[VectorRecord], *, collection=None, batch_size=256)` | `int` | 批量分片幂等写入或按 `id` 覆盖更新；维度不匹配抛 `DimensionMismatchError`；若集合尚未创建将自动按首条向量维度惰性建表。 |
| `search` | `(query_vector, *, top_k=5, filters=None, collection=None, **kwargs)` | `list[VectorSearchHit]` | 执行带可选标量预过滤的 Top-K 检索，严格按 `score` 降序排列。 |
| `delete` | `(*, ids=None, filters=None, doc_id=None, collection=None)` | `int` | 按主键列表、过滤条件或 `doc_id` 删除记录并返回实际删除条数；三者均未提供时抛 `VectorStoreError` 防误删全表。 |
| `delete_by_doc_id` | `(doc_id: str, *, collection=None)` | `int` | `delete(doc_id=doc_id)` 语义化快捷方式，用于文档修订重新切片入库前的幂等覆盖清理。 |
| `get` | `(ids: Sequence[str], *, collection=None)` | `list[VectorRecord]` | 按业务主键批量精确回查完整记录（含原始 `id`、向量、文本与还原后的完整 `metadata`）。 |
| `count` | `(*, filters=None, collection=None)` | `int` | 统计全量或满足标量过滤条件的记录总数。 |
| `stats` | `(collection=None)` | `dict[str, Any]` | 返回引擎名、集合名、条数、维度、度量、路径与真实磁盘占用字节数。 |
| `health_check` | `()` | `dict[str, Any]` | 探测存储健康状态（`{"status": "ok", ...}` 或 `{"status": "error", "error": ...}`）。 |
| `close` | `()` | `None` | 幂等释放底层连接池、后台客户端句柄与本地文件锁（亦可通过 `with` 语句自动调用）。 |

### 3.3 统一距离与相似度换算口径

| 度量 `metric` | 数学定义 | 底层返回为距离的引擎换算 | 底层直接返回相似度的引擎 | 返回区间与排序 |
| :--- | :--- | :--- | :--- | :--- |
| `"cosine"` | $\cos(\mathbf{q}, \mathbf{d})$ | Chroma / LanceDB / Redis：`1.0 - dist` | Qdrant / Milvus / FAISS(IP+L2Norm) / NumPy：原值 | `[-1.0, 1.0]`，越大越相关 |
| `"ip"` | $\mathbf{q}^\top \mathbf{d}$ | Chroma / LanceDB / Redis：`1.0 - dist` | Qdrant / Milvus / FAISS(IP) / NumPy：原值 | `(-∞, +∞)`，越大越相关 |
| `"l2"` | $\|\mathbf{q} - \mathbf{d}\|_2$ | Qdrant EUCLID：`1 / (1 + d)`；其余平方 L2 引擎：`1 / (1 + sqrt(d))` | NumPy：`1 / (1 + d)` | `(0.0, 1.0]`，距离 0 时精确等于 `1.0` |

### 3.4 注册自定义向量库插件

```python
from omniloom.stores import BaseVectorStore, create_vector_store, register_vector_store

@register_vector_store("my_custom_vdb", aliases=("custom",), description="自定义内部向量服务")
class MyCustomVectorStore(BaseVectorStore):
    engine_name = "my_custom_vdb"
    # 实现 create_collection / has_collection / drop_collection / list_collections /
    # upsert / search / delete / get / count 即可立即被 create_vector_store("my_custom_vdb") 路由
    ...
```

---

## 4. 七大向量库引擎配置参数对照表

| 规范名 | 支持别名 | 安装 Extra | 运行模式 | 关键专有参数（传入 `create_vector_store`） | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `numpy` | `local`, `memory` | 核心自带 | 内存 (`path=None`) / 本地 JSON+NPZ (`path=...`) | 无额外依赖参数 | 离线 CI 单测、小规模（<2 万条）零依赖工具与离线兜底 |
| `faiss` | `faiss_cpu` | `faiss` | 内存 / 本地 `index.faiss + vectors.npy + meta.sqlite` | `index_type="flat"\|"hnsw"\|"ivf_flat"\|"ivf_pq"`, `hnsw_m=16`, `hnsw_ef_construction=100`, `hnsw_ef_search=64`, `ivf_nlist=64`, `ivf_nprobe=8`, `pq_m=8`, `pq_nbits=8`, `adaptive_routing=True`, `fallback_selectivity_threshold=0.05`, `auto_compact_ratio=0.35` | 单机极限吞吐/低延迟、Filtered-ANN 算法实验与本地离线检索引擎 |
| `qdrant` | `qdrant_local` | `qdrant` | 内存 / 本地目录 (`path`) / 远端集群 (`url`, `api_key`) | `url`, `api_key`, `prefer_grpc=False`, `timeout`, `hnsw_m=16`, `hnsw_ef_construct=100`, `enable_binary_quantization=False`, `bq_always_ram=True`, `payload_indexes={"dept": "keyword"}` | 推荐主力生产单机与分布式引擎，Filterable HNSW 与复杂多条件过滤最强 |
| `milvus` | `milvus_lite` | `milvus` | 嵌入式单文件 `.db` (`path`) / 远端集群 (`uri`, `token`) | `uri`, `token`, `index_type="AUTOINDEX"`, `max_id_length=256`, `max_text_length=65535` | 开发态单文件 Milvus Lite 与生产态十亿级 Milvus 分布式集群平滑升级 |
| `chroma` | `chromadb` | `chroma` | 内存 / `PersistentClient(path)` / `HttpClient(host, port)` | `host`, `port=8000`, `ssl=False`, `headers`, `tenant`, `database`；`search()` 额外支持 `where_document={"$contains": "..."}` | 轻量原型、本地桌面知识库及需结合全文子串双过滤的场景 |
| `lancedb` | `lance` | `lancedb` | 本地目录 (`path`) / 对象存储与云 (`uri`, `api_key`, `region`) | `uri` (`s3://` / `gs://` / `db://`), `api_key`, `region` | 磁盘原生零内存常驻、大规模多模态列式检索与对象存储 Serverless 架构 |
| `redis` | `redisearch`, `redis_stack` | `redis` | 远端 Redis 8 / Redis Stack (`url` 或 `host/port`) / 注入 `client` | `url`, `host="127.0.0.1"`, `port=6379`, `db=0`, `username`, `password`, `ssl=False`, `max_connections=32`, `client`, `index_algorithm="HNSW"\|"FLAT"`, `hnsw_m=16`, `hnsw_ef_construction=100`, `hnsw_ef_runtime=64`, `key_prefix="omniloom:"`, `ttl=None`, `schema_fields={"dept": "tag", "effective_year": "numeric"}` | Agent 短期记忆、语义缓存（带 TTL 自动过期）与亚毫秒在线低延迟检索 |

### 典型远端集群初始化示例

```python
from omniloom.stores import create_vector_store

# Qdrant 远端集群 + 开启 1-bit Binary Quantization + Payload 索引
qdrant_prod = create_vector_store(
    "qdrant",
    url="http://10.0.0.12:6333",
    api_key="your_qdrant_api_key",  # 生产请从环境变量读取
    collection_name="prod_docs",
    dimension=1024,
    enable_binary_quantization=True,
    payload_indexes={"dept": "keyword", "effective_year": "integer"},
)

# Milvus 分布式集群（代码与本地 Milvus Lite 100% 兼容）
milvus_prod = create_vector_store(
    "milvus",
    uri="http://10.0.0.13:19530",
    token="your_milvus_token",
    collection_name="prod_docs",
    dimension=1024,
)

# Redis 8 / Redis Stack（开启 1 小时语义缓存 TTL）
redis_cache = create_vector_store(
    "redis",
    url="redis://10.0.0.14:6379/0",
    collection_name="semantic_cache",
    dimension=512,
    index_algorithm="HNSW",
    ttl=3600,
    schema_fields={"tenant_id": "tag", "effective_year": "numeric"},
)
```

---

## 5. 声明式标量过滤语法大全（`MetadataFilter`）

`omniloom.stores.filters` 提供同一套声明式标量过滤 AST，并自动编译为各引擎原生预过滤语法，彻底消除“换一个库重写一遍过滤条件”的维护成本。

### 5.1 两种等价书写风格

**风格 A：字典简写（开发最顺手，默认顶层多键隐式 `$and`）**

```python
flt = {
    "dept": "rd",                             # 等价于 {"dept": {"$eq": "rd"}}
    "effective_year": {"$gte": 2025, "$lte": 2026},  # 同字段多区间自动展开为 AND
    "status": {"$ne": "deprecated"},
    "acl_role": {"$in": ["public", "rd_staff"]},
}
```

**风格 B：强类型流式 AST + Python 位运算符（`&` / `|` / `~`）**

```python
from omniloom.stores import MetadataFilter as F

flt = (
    F.eq("dept", "rd")
    & F.gte("effective_year", 2025)
    & ~F.eq("status", "deprecated")
    & (F.in_("acl_role", ["public", "rd_staff"]) | F.eq("is_owner", True))
)
```

### 5.2 全部支持操作符与原生编译器对照

| AST 方法 | 字典语法 | Qdrant 编译产物 | Milvus 表达式 | Chroma `where` | LanceDB SQL | RediSearch 前缀 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `eq(k, v)` | `{"k": v}` / `{"k": {"$eq": v}}` | `FieldCondition(MatchValue)` | `k == "v"` | `{"k": {"$eq": v}}` | `"k" = 'v'` | `@k:{v}` / `@k:[v v]` |
| `ne(k, v)` | `{"k": {"$ne": v}}` | `Filter(must_not=[...])` | `k != "v"` | `{"k": {"$ne": v}}` | `"k" != 'v'` | `(-@k:{v})` |
| `in_(k, vs)` | `{"k": {"$in": vs}}` | `FieldCondition(MatchAny)` | `k in [...]` | `{"k": {"$in": vs}}` | `"k" IN (...)` | `@k:{v1\|v2}` |
| `nin(k, vs)` | `{"k": {"$nin": vs}}` | `Filter(must_not=[MatchAny])` | `k not in [...]` | `{"k": {"$nin": vs}}` | `"k" NOT IN (...)` | `(-@k:{v1\|v2})` |
| `gt(k, n)` | `{"k": {"$gt": n}}` | `FieldCondition(Range(gt=n))` | `k > n` | `{"k": {"$gt": n}}` | `"k" > n` | `@k:[(n +inf]` |
| `gte(k, n)` | `{"k": {"$gte": n}}` | `FieldCondition(Range(gte=n))` | `k >= n` | `{"k": {"$gte": n}}` | `"k" >= n` | `@k:[n +inf]` |
| `lt(k, n)` | `{"k": {"$lt": n}}` | `FieldCondition(Range(lt=n))` | `k < n` | `{"k": {"$lt": n}}` | `"k" < n` | `@k:[-inf (n]` |
| `lte(k, n)` | `{"k": {"$lte": n}}` | `FieldCondition(Range(lte=n))` | `k <= n` | `{"k": {"$lte": n}}` | `"k" <= n` | `@k:[-inf n]` |
| `and_(*c)` / `&` | `{"$and": [...]}` | `Filter(must=[...])` | `(A and B)` | `{"$and": [...]}` | `(A AND B)` | `(A B)` |
| `or_(*c)` / `\|` | `{"$or": [...]}` | `Filter(should=[...])` | `(A or B)` | `{"$or": [...]}` | `(A OR B)` | `(A \| B)` |
| `not_(c)` / `~` | `{"$not": {...}}` | `Filter(must_not=[...])` | `(not (A))` | 德摩根定律自动下推消除 `$not` | `(NOT (A))` | `(-(A))` |

> **安全与边界保障**：
> - 字段名强制校验正则 `^[A-Za-z_][A-Za-z0-9_]*$`，任何 SQL/表达式注入字符立即抛出 `FilterSyntaxError`；
> - `gt/gte/lt/lte` 仅接受 `int | float`（显式拒绝 `bool`）；
> - 字符串字面量自动完成双引号（Milvus）、单引号（LanceDB SQL）和 RediSearch TAG 保留符转义；
> - `flt.matches(metadata)` 可在纯 Python 层精确求值，且严格隔离 `bool` 与 `int`（`True != 1`）。

---

## 6. Filtered-ANN 过滤坍塌治理原理与开关（`FaissVectorStore`）

### 6.1 为什么低选择率标量过滤会导致检索坍塌？

在多租户 SaaS 或细粒度项目隔离场景（例如某租户数据仅占全库 `0.2% ~ 1%`）中，直接使用近似最近邻（HNSW / IVF）检索存在两类典型故障：

1. **Naive Post-Filter（先召回 Top-K 再过滤）**：无过滤召回的 Top-10 几乎全被其他 99% 租户的文档占满，过滤后直接返回空列表或严重缺条。
2. **HNSW 图内 Pre-Filter 图断连**：在极低选择率下，合法节点在 HNSW 邻接图中呈稀疏孤岛分布，搜索指针很容易走入局部死胡同，既引发延迟飙升（倒 U 型延迟陷阱），又导致 Recall@K 大幅下滑。

### 6.2 自适应代价路由器机制与调优参数

`FaissVectorStore` 内置了基于选择率（Selectivity）的自适应代价路由器：

- 每次带 `filters` 检索时，先在元数据表中精确求出白名单候选集合 `allowed_slots`，并计算真实选择率 `selectivity = len(allowed_slots) / active_count`；
- 当 `adaptive_routing=True`（默认开启）且 `selectivity < fallback_selectivity_threshold`（默认 `0.05`，即 5%）时，自动跳过 HNSW/IVF 图遍历，**直接对白名单子集执行精确浮点向量扫描（Filtered Flat）**——既保证 `Recall@K = 100.0%` 与满额返回，又因只扫描极小候选子集而使延迟反降至亚毫秒级；
- 当 `selectivity >= threshold` 时，自动调用 FAISS 原生 `IDSelectorBatch` + `SearchParametersHNSW/IVF` 执行内核级预过滤 ANN 检索。

```python
from omniloom.stores import FaissVectorStore

with FaissVectorStore(
    path="./vdb_workspace/faiss_hnsw",
    collection_name="multi_tenant",
    dimension=512,
    metric="cosine",
    index_type="hnsw",
    hnsw_m=16,
    hnsw_ef_construction=100,
    hnsw_ef_search=64,
    adaptive_routing=True,                 # 默认开启自适应代价路由
    fallback_selectivity_threshold=0.05,   # 选择率 < 5% 时自动切换精确白名单扫描
) as store:
    # 生产检索：单租户 0.5% 选择率自动路由至 adaptive_exact_fallback（100% Recall）
    hits = store.search(query_vec, top_k=10, filters={"tenant_id": 7})
    print("本次路由策略：", store.last_search_info)
    # 输出示例：{'route': 'adaptive_exact_fallback', 'selectivity': 0.005, 'allowed_count': 25, ...}

    # 压测或消融对照复现：单次查询可显式关闭自适应路由，强制走 HNSW 图内预过滤做对照
    hits_no_route = store.search(query_vec, top_k=10, filters={"tenant_id": 7}, adaptive_routing=False)
    print("关闭路由后策略：", store.last_search_info["route"])  # 'ann_prefilter'

    # 物理压缩：大量删除/覆盖产生墓碑后可按需执行 compact() 释放旧槽位内存与磁盘空间
    removed_tombstones = store.compact()
```

---

## 7. 向量度量与量化压缩工具（`omniloom.vectors`）

### 7.1 L2 归一化、MRL 弹性降维与相似度计算

```python
import numpy as np
from omniloom.vectors import (
    compute_similarity,
    cosine_similarity,
    distance_to_similarity,
    inner_product,
    l2_distance,
    l2_normalize,
    mrl_truncate,
    similarity_to_distance,
)

# 1. float64 安全 L2 单位归一化（支持 1D/2D，零向量安全不产生 NaN）
raw_vecs = np.random.default_rng(42).standard_normal((100, 1024)).astype(np.float32)
unit_vecs = l2_normalize(raw_vecs, dtype=np.float32)

# 2. MRL 弹性前缀截断：默认 normalize=True 自动重归一化，杜绝截断后内积与余弦失配陷阱
vecs_512 = mrl_truncate(unit_vecs, target_dim=512, normalize=True)

# 3. 批量相似度与距离计算（均在 float64 中间精度执行）
q = vecs_512[0]
cos_scores = cosine_similarity(q, vecs_512, assume_normalized=True)
ip_scores = inner_product(q, vecs_512)
l2_dists = l2_distance(q, vecs_512, squared=False)
unified_l2_sim = compute_similarity(q, vecs_512, metric="l2")

# 4. 距离与统一相似度互转
sim = distance_to_similarity(0.2, metric="cosine", cosine_is_distance=True)  # 0.8
dist = similarity_to_distance(sim, metric="cosine")                           # 0.2
```

### 7.2 SQ8（4× 压缩）与 BQ 1-bit（32× 压缩 + 过采样重打分）

```python
import numpy as np
from omniloom.vectors import BinaryQuantizer, SQ8Quantizer, l2_normalize

rng = np.random.default_rng(2026)
docs = l2_normalize(rng.standard_normal((5000, 1024)), dtype=np.float32)
query = docs[0]

# A. SQ8 标量 8-bit 量化（4x 内存压缩，逐维仿射映射，保持极高 Recall）
sq8 = SQ8Quantizer(per_dimension=True)
sq8_codes = sq8.fit_encode(docs)                        # shape=(5000, 1024), dtype=uint8
sq8_scores, sq8_idx = sq8.search(query, sq8_codes, top_k=10, metric="cosine")
print(f"SQ8 压缩比：{sq8.compression_ratio():.1f}x")

# 量化器参数可导出为纯 JSON 状态字典持久化
sq8_restored = SQ8Quantizer.from_state_dict(sq8.state_dict())

# B. BQ 1-bit 二进制量化（32x 热内存压缩 + 两阶段过采样精确重打分）
bq = BinaryQuantizer(use_mean_threshold=True).fit(docs)
bq_packed = bq.encode(docs)                             # shape=(5000, 128), dtype=uint8
print(f"BQ 压缩比：{bq.compression_ratio():.1f}x")

# 阶段一纯汉明直出
raw_scores, raw_idx = bq.search(query, bq_packed, top_k=10)

# 阶段一 5x 过采样粗排（取 Top-50）+ 阶段二原精度浮点向量重打分（兼顾 32x 热内存与高 Recall）
rs_scores, rs_idx = bq.rescore(
    query,
    bq_packed,
    original_vectors=docs,
    top_k=10,
    oversample=5,
    metric="cosine",
    assume_normalized=True,
)
```

---

## 8. 持久化父块与文档台账存储（`SQLiteDocStore`）

`SQLiteDocStore` 基于 Python 内置 SQLite（自动启用 WAL 并发模式与 `busy_timeout`），零第三方依赖，专为父子切片（Parent-Child / Small-to-Big）回查、文档级幂等覆盖更新与多模态视觉资产关联而设计：

```python
from omniloom.stores import SQLiteDocStore

with SQLiteDocStore("./vdb_workspace/docstore.sqlite") as docstore:
    # 1. 文档修订重新入库前：单一事务原子清除旧父块、旧视觉资产与旧文档台账
    docstore.delete_document("manual_x800")

    # 2. 写入父块原文（同时支持 dict 与具备 model_dump()/to_dict() 的切片模型对象）
    docstore.upsert_parents(
        [
            {
                "chunk_id": "manual_x800::parent_01",
                "doc_id": "manual_x800",
                "source_name": "NT-X800-Pro_Manual.pdf",
                "strategy": "parent_child",
                "chunk_role": "parent",
                "text": "完整第三章：冷却系统故障码 ERR-4092 排查流程与探头更换标准...",
            }
        ]
    )

    # 3. 写入文档关联的旁路视觉资产台账（图表截图路径与 PDF 坐标）
    docstore.upsert_vision_assets(
        "manual_x800",
        [{"asset_uri": "assets/x800_j4_wiring.png", "page": 14, "bbox": [42, 120, 510, 380]}],
    )

    # 4. 登记文档入库台账
    docstore.record_document(
        doc_id="manual_x800",
        source_name="NT-X800-Pro_Manual.pdf",
        doc_type="pdf",
        strategy="parent_child",
        backend="qdrant",
        vector_count=24,
        parent_count=1,
        vision_asset_count=1,
        labels={"dept": "rd", "acl_role": "rd_staff"},
    )

    # 5. 检索命中子块后按 parent_id 执行 O(1) 主键回查完整父块
    parent = docstore.get_parent("manual_x800::parent_01")
    assets = docstore.get_vision_assets("manual_x800")
    print("回查父块：", parent["text"][:40], "| 关联视觉资产数：", len(assets))
    print("DocStore 汇总统计：", docstore.stats())
```

---

## 9. 多引擎一键横向压测（`VectorStoreBenchmark`）

在技术选型或升级底层向量库版本时，可使用 `VectorStoreBenchmark` 对指定引擎运行严格同集、同过滤条件的写入吞吐、Recall@K、均延、P95 延迟、越权审计与磁盘体积评测：

```python
from omniloom.stores import VectorStoreBenchmark

bench = VectorStoreBenchmark(
    n_docs=2000,
    n_queries=50,
    dim=128,
    top_k=10,
    metric="cosine",
    filter_spec={"dept": "rd", "effective_year": {"$gte": 2025}},
    engine_kwargs={
        "faiss": {"index_type": "hnsw", "hnsw_m": 16, "hnsw_ef_search": 64},
    },
)
report = bench.run(["numpy", "faiss", "qdrant", "milvus", "chroma", "lancedb"])
print(report.to_markdown_table())
report.save_json("./vdb_bench_report.json")
```

---

## 10. `omniloom-vdb` 命令行工具手册

安装 `omniloom` 后，可直接在终端调用独立命令行入口 `omniloom-vdb` 完成引擎探测、建表、JSONL 导入、过滤检索、删除、状态巡检与一键横向压测。

### 10.1 子命令速查

```bash
# 查看总帮助与全部子命令
omniloom-vdb --help

# 1. 列出全部 7 种已注册向量库引擎及当前环境可用状态（支持 --json）
omniloom-vdb engines
omniloom-vdb engines --json

# 2. 创建集合（支持 --recreate 重建，FAISS 额外支持 --index-type flat/hnsw/ivf_flat/ivf_pq）
omniloom-vdb create --engine qdrant --path ./my_vdb --collection kb --dim 4 --metric cosine --recreate

# 3. 从 JSONL 文件批量导入向量记录
# JSONL 每行格式：{"id": "doc1_0", "vector": [0.9, 0.1, 0.0, 0.0], "text": "...", "metadata": {"dept": "rd", "doc_id": "doc1"}}
omniloom-vdb upsert --engine qdrant --path ./my_vdb --collection kb --input ./records.jsonl --batch-size 256

# 4. 执行带声明式 JSON 预过滤的 Top-K 语义检索
omniloom-vdb search \
  --engine qdrant \
  --path ./my_vdb \
  --collection kb \
  --vector '[1.0, 0.0, 0.0, 0.0]' \
  --top-k 5 \
  --filter '{"dept": "rd", "effective_year": {"$gte": 2025}}' \
  --json

# 5. 按主键、doc_id 或过滤条件删除记录
omniloom-vdb delete --engine qdrant --path ./my_vdb --collection kb --ids doc1_0,doc1_1
omniloom-vdb delete --engine qdrant --path ./my_vdb --collection kb --doc-id doc1
omniloom-vdb delete --engine qdrant --path ./my_vdb --collection kb --filter '{"status": "deprecated"}'

# 6. 查看集合统计信息、磁盘占用与健康状态
omniloom-vdb stats --engine qdrant --path ./my_vdb --collection kb

# 7. 多引擎同台快速压测（支持输出 Markdown 表格或导出 JSON 报告）
omniloom-vdb bench --engines numpy,faiss,qdrant,milvus,chroma,lancedb --n-docs 500 --n-queries 20 --dim 64 --output ./bench.json
```

---

## 11. 异常体系与常见问题排查

所有向量库相关异常均继承自 `omniloom.errors.VectorStoreError`（及根异常 `OmniLoomError`），支持 `.to_dict()` 输出结构化告警字段：

| 异常类 | 触发场景 | 推荐处置方式 |
| :--- | :--- | :--- |
| `OptionalDependencyError` | 调用某可选向量库引擎但环境尚未安装对应依赖 | 按错误提示执行 `pip install "omniloom[<extra>]"` 或切换 `engine="numpy"` 兜底。 |
| `EngineNotSupportedError` | `create_vector_store()` 收到未注册的引擎名 | 调用 `list_vector_stores()` 或 `omniloom-vdb engines` 核对支持的规范名与别名。 |
| `CollectionNotFoundError` | 对尚未创建的集合执行 `search()` | 先调用 `create_collection()` 或直接执行一次非空 `upsert()` 自动建表。 |
| `DimensionMismatchError` | 写入向量或查询向量维度与集合声明维度不一致 | 核对 Embedding 模型输出维度或使用 `omniloom.vectors.mrl_truncate()` 统一截断维度。 |
| `FilterSyntaxError` | 过滤条件含非法字段名、不支持操作符或范围值非数值 | 按第 5 节对照表检查字典键名与值类型，确保数值比较不误传字符串或布尔值。 |
| `VectorStoreError` | 向量含 `NaN/Inf`、`delete()` 未传任何过滤条件等 | 写入前校验向量有限性；清空整个集合请显式调用 `drop_collection()`。 |

### 常见工程排错提示

1. **外置硬盘 / 网络共享目录跑 ChromaDB / LanceDB 报错**：无需手动迁移代码，`omniloom.stores` 已内置 `resolve_posix_db_dir()` 自动回退至系统本地 POSIX 盘；若需自定义持久化根目录，可设置环境变量 `OMNILOOM_VDB_DIR=/your/local/ext4_or_apfs_dir`。
2. **多进程或单测中切换同一 Qdrant Local / Milvus Lite 目录报文件锁占用**：务必使用 `with create_vector_store(...) as store:` 或在销毁对象前显式调用 `store.close()` 释放文件锁。
3. **跨引擎相似度分值比对**：请确认所有引擎初始化时传入了相同的 `metric`（推荐 `"cosine"`），对于内积或余弦场景，建议入库前统一使用 `l2_normalize()` 做单位归一化。
