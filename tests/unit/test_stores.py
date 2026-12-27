"""OmniLoom 向量计算与异构向量库统一封装全套离线单元测试。

覆盖范围：
1. `omniloom.vectors`：L2 归一化、MRL 弹性截断、Cosine/IP/L2 排序等价性与互转、SQ8 4× 与 BQ 32× 量化 + 过采样重打分。
2. `omniloom.stores.filters`：`MetadataFilter` 全操作符、位运算、字典简写、注入防御、纯 Python 求值与 5 大引擎编译器。
3. `SQLiteDocStore`：父块回查、文档入库台账、视觉资产台账、事务级幂等覆盖删除与冷重启持久化。
4. 六大本地持久化引擎（numpy / faiss / qdrant / milvus / chroma / lancedb）参数化统一 CRUD 契约测试。
5. FAISS 多索引类型（flat/hnsw/ivf_flat/ivf_pq）、物理压缩与 Filtered-ANN 过滤坍塌自适应代价路由验证。
6. Redis RediSearch 完整 Mock 契约测试与缺失可选依赖时的 `OptionalDependencyError` 校验。
7. 注册中心别名解析、自定义扩展注册与 `omniloom-vdb` CLI 全 7 个子命令实测。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from omniloom.contracts import VectorRecord, VectorStoreProtocol
from omniloom.errors import (
    DimensionMismatchError,
    EngineNotSupportedError,
    FilterSyntaxError,
    OptionalDependencyError,
    VectorStoreError,
)
from omniloom.stores import (
    BaseVectorStore,
    MetadataFilter,
    NumpyVectorStore,
    SQLiteDocStore,
    VectorStoreRegistry,
    compile_chroma_filter,
    compile_lancedb_filter,
    compile_milvus_filter,
    compile_qdrant_filter,
    compile_redis_filter,
    create_vector_store,
    list_vector_stores,
    parse_filter,
    resolve_posix_db_dir,
)
from omniloom.stores.cli import main as vdb_cli_main
from omniloom.stores.faiss_store import FaissVectorStore
from omniloom.stores.redis_store import RedisVectorStore
from omniloom.vectors import (
    BinaryQuantizer,
    SQ8Quantizer,
    compute_similarity,
    cosine_similarity,
    distance_to_similarity,
    inner_product,
    l2_distance,
    l2_normalize,
    mrl_truncate,
    similarity_to_distance,
)

LOCAL_ENGINES = ["numpy", "faiss", "qdrant", "milvus", "chroma", "lancedb"]


# ==============================================================================
# 1. omniloom.vectors 测试（度量、MRL、SQ8、BQ + 过采样重打分）
# ==============================================================================


class TestVectorMetrics:
    def test_l2_normalize_1d_2d_and_zero_vector(self) -> None:
        v1 = l2_normalize([3.0, 4.0])
        assert v1.shape == (2,)
        assert np.allclose(np.linalg.norm(v1), 1.0, atol=1e-6)
        assert np.allclose(v1, [0.6, 0.8], atol=1e-6)

        mat = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 1.0]], dtype=np.float32)
        normed = l2_normalize(mat)
        assert normed.shape == (3, 2)
        assert np.allclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
        assert np.allclose(normed[1], [0.0, 0.0])  # 零向量安全不产生 NaN
        assert np.allclose(np.linalg.norm(normed[2]), 1.0, atol=1e-6)
        assert np.isfinite(normed).all()

    def test_mrl_truncate_renormalizes_by_default(self) -> None:
        rng = np.random.default_rng(42)
        vecs = l2_normalize(rng.standard_normal((16, 128)))
        trunc_norm = mrl_truncate(vecs, 32, normalize=True)
        trunc_raw = mrl_truncate(vecs, 32, normalize=False)
        assert trunc_norm.shape == (16, 32)
        assert np.allclose(np.linalg.norm(trunc_norm, axis=1), 1.0, atol=1e-5)
        # 不重归一化时截断前缀模长必然小于 1.0
        assert float(np.mean(np.linalg.norm(trunc_raw, axis=1))) < 0.85

        with pytest.raises(ValueError):
            mrl_truncate(vecs, 256)
        with pytest.raises(ValueError):
            mrl_truncate(vecs, 0)

    def test_metric_equivalence_after_l2_normalization(self) -> None:
        rng = np.random.default_rng(7)
        docs = l2_normalize(rng.standard_normal((50, 64)), dtype=np.float64)
        q = l2_normalize(rng.standard_normal(64), dtype=np.float64)

        cos_order = np.argsort(cosine_similarity(q, docs))[::-1]
        ip_order = np.argsort(inner_product(q, docs))[::-1]
        l2_order = np.argsort(l2_distance(q, docs))
        unified_l2_order = np.argsort(compute_similarity(q, docs, metric="l2"))[::-1]

        assert np.array_equal(cos_order, ip_order)
        assert np.array_equal(cos_order, l2_order)
        assert np.array_equal(cos_order, unified_l2_order)

    def test_distance_similarity_conversions(self) -> None:
        assert distance_to_similarity(0.2, "cosine", cosine_is_distance=True) == pytest.approx(0.8)
        assert distance_to_similarity(0.8, "cosine", cosine_is_distance=False) == pytest.approx(0.8)
        assert distance_to_similarity(0.25, "ip", ip_is_distance=True) == pytest.approx(0.75)
        assert distance_to_similarity(0.0, "l2", squared_l2=False) == pytest.approx(1.0)
        assert distance_to_similarity(4.0, "l2", squared_l2=True) == pytest.approx(1.0 / 3.0)
        # 互逆校验
        for m in ("cosine", "ip", "l2"):
            d = similarity_to_distance(0.75, m)
            if m == "cosine":
                assert distance_to_similarity(d, m, cosine_is_distance=True) == pytest.approx(0.75)
            elif m == "ip":
                assert -d == pytest.approx(0.75)
            else:
                assert distance_to_similarity(d, m, squared_l2=False) == pytest.approx(0.75)


class TestVectorQuantizers:
    def test_sq8_quantizer_compression_recall_and_state(self) -> None:
        rng = np.random.default_rng(101)
        docs = l2_normalize(rng.standard_normal((400, 128)), dtype=np.float32)
        q = l2_normalize(docs[0] + rng.standard_normal(128).astype(np.float32) * 0.15, dtype=np.float32)

        sq8 = SQ8Quantizer(per_dimension=True)
        codes = sq8.fit_encode(docs)
        assert codes.dtype == np.uint8
        assert codes.shape == (400, 128)
        assert sq8.compression_ratio() == pytest.approx(4.0)

        gt_scores = cosine_similarity(q, docs)
        gt_top10 = set(np.argsort(gt_scores)[::-1][:10].tolist())
        q_scores, q_indices = sq8.search(q, codes, top_k=10, metric="cosine")
        assert len(q_indices) == 10
        assert np.all(np.diff(q_scores) <= 1e-6)
        recall = len(set(q_indices.tolist()) & gt_top10) / 10.0
        assert recall >= 0.8

        # state_dict 往返无损
        restored = SQ8Quantizer.from_state_dict(sq8.state_dict())
        assert np.allclose(sq8.decode(codes[:5]), restored.decode(codes[:5]))

    def test_binary_quantizer_32x_and_oversample_rescore(self) -> None:
        rng = np.random.default_rng(2026)
        # 构造多簇 512 维向量测试 BQ 压缩与过采样重打分增益
        centers = l2_normalize(rng.standard_normal((20, 32)), dtype=np.float32)
        cids = rng.integers(0, 20, size=600)
        low = l2_normalize(centers[cids] + rng.standard_normal((600, 32)).astype(np.float32) * 0.2, dtype=np.float32)
        proj = (rng.standard_normal((32, 512)) / np.sqrt(512)).astype(np.float32)
        docs = l2_normalize(low @ proj, dtype=np.float32)
        queries = l2_normalize(
            (l2_normalize(centers[rng.integers(0, 20, size=20)] + rng.standard_normal((20, 32)).astype(np.float32) * 0.25) @ proj),
            dtype=np.float32,
        )

        bq = BinaryQuantizer(use_mean_threshold=True).fit(docs)
        packed = bq.encode(docs)
        assert packed.dtype == np.uint8
        assert packed.shape == (600, 64)  # 512 / 8 = 64 bytes -> 32x 压缩
        assert bq.compression_ratio() == pytest.approx(32.0)

        raw_hits = 0
        rescore_hits = 0
        for i in range(len(queries)):
            gt = set(np.argsort(cosine_similarity(queries[i], docs))[::-1][:10].tolist())
            _, raw_ids = bq.search(queries[i], packed, top_k=10)
            rs_scores, rs_ids = bq.rescore(queries[i], packed, docs, top_k=10, oversample=6, metric="cosine")
            assert np.all(np.diff(rs_scores) <= 1e-6)
            raw_hits += len(set(raw_ids.tolist()) & gt)
            rescore_hits += len(set(rs_ids.tolist()) & gt)

        raw_recall = raw_hits / (len(queries) * 10)
        rescore_recall = rescore_hits / (len(queries) * 10)
        assert rescore_recall >= raw_recall
        assert rescore_recall >= 0.85

        restored = BinaryQuantizer.from_state_dict(bq.state_dict())
        assert np.array_equal(bq.encode(docs[:4]), restored.encode(docs[:4]))


# ==============================================================================
# 2. MetadataFilter AST 与五大原生过滤器编译器测试
# ==============================================================================


class TestMetadataFilter:
    def test_ast_and_dict_shorthand_equivalence(self) -> None:
        ast_flt = (
            MetadataFilter.eq("dept", "rd")
            & MetadataFilter.gte("effective_year", 2025)
            & MetadataFilter.ne("status", "deprecated")
        )
        dict_flt = parse_filter(
            {"dept": "rd", "effective_year": {"$gte": 2025}, "status": {"$ne": "deprecated"}}
        )
        assert dict_flt is not None
        assert ast_flt == dict_flt

        sample_ok = {"dept": "rd", "effective_year": 2025, "status": "active"}
        sample_old = {"dept": "rd", "effective_year": 2024, "status": "active"}
        sample_dep = {"dept": "rd", "effective_year": 2026, "status": "deprecated"}
        assert ast_flt.matches(sample_ok) is True
        assert ast_flt.matches(sample_old) is False
        assert ast_flt.matches(sample_dep) is False

    def test_all_operators_and_bool_int_isolation(self) -> None:
        flt = MetadataFilter.or_(
            MetadataFilter.and_(
                MetadataFilter.in_("dept", ["rd", "ops"]),
                MetadataFilter.nin("acl_role", ["finance_exec"]),
                MetadataFilter.gt("score_rank", 1),
                MetadataFilter.lt("score_rank", 10),
                MetadataFilter.lte("effective_year", 2026),
            ),
            MetadataFilter.not_(MetadataFilter.eq("archived", True)),
        )
        assert flt.matches({"dept": "rd", "acl_role": "public", "score_rank": 5, "effective_year": 2025, "archived": True})
        assert flt.matches({"dept": "hr", "archived": False})
        assert not flt.matches({"dept": "hr", "archived": True})
        # bool 与 int 严格区分：True != 1
        assert MetadataFilter.eq("flag", True).matches({"flag": 1}) is False
        assert MetadataFilter.eq("flag", 1).matches({"flag": True}) is False
        assert parse_filter({}) is None

    def test_invalid_syntax_raises_filter_syntax_error(self) -> None:
        with pytest.raises(FilterSyntaxError):
            MetadataFilter.eq("bad;drop table", "x")
        with pytest.raises(FilterSyntaxError):
            MetadataFilter.gt("year", "2025")  # type: ignore[arg-type]
        with pytest.raises(FilterSyntaxError):
            MetadataFilter.gte("flag", True)  # bool 非合法范围值
        with pytest.raises(FilterSyntaxError):
            MetadataFilter.in_("dept", "rd")  # str 非列表
        with pytest.raises(FilterSyntaxError):
            parse_filter({"$unknown": [{"a": 1}]})
        with pytest.raises(FilterSyntaxError):
            parse_filter({"dept": {"$badop": "rd"}})
        with pytest.raises(FilterSyntaxError):
            MetadataFilter.and_()

    def test_native_filter_compilers(self) -> None:
        flt = MetadataFilter.and_(
            MetadataFilter.eq("dept", "rd"),
            MetadataFilter.gte("effective_year", 2025),
            MetadataFilter.not_(MetadataFilter.in_("status", ["deprecated", "archived"])),
        )

        # Qdrant
        qf = compile_qdrant_filter(flt)
        assert qf is not None and len(qf.must) == 3

        # Milvus
        mf = compile_milvus_filter(flt)
        assert 'dept == "rd"' in mf
        assert "effective_year >= 2025" in mf
        assert 'not (status in ["deprecated", "archived"])' in mf

        # Chroma（德摩根下推消除 $not：not(in) -> $nin）
        cf = compile_chroma_filter(flt)
        assert cf == {
            "$and": [
                {"dept": {"$eq": "rd"}},
                {"effective_year": {"$gte": 2025}},
                {"status": {"$nin": ["deprecated", "archived"]}},
            ]
        }
        # 嵌套 De Morgan：not(A and B) -> (not A) or (not B)
        cf_dm = compile_chroma_filter(~(MetadataFilter.eq("a", 1) & MetadataFilter.gt("b", 5)))
        assert cf_dm == {"$or": [{"a": {"$ne": 1}}, {"b": {"$lte": 5}}]}

        # LanceDB SQL（含单引号转义）
        lf = compile_lancedb_filter({"author": "O'Reilly", "year": {"$gte": 2025}})
        assert lf is not None
        assert "'O''Reilly'" in lf
        assert '"year" >= 2025' in lf

        # Redis FT.SEARCH（含 TAG 特殊字符转义 + NUMERIC 范围推断）
        rf = compile_redis_filter({"dept": "rd-core", "effective_year": {"$gte": 2025}, "status": {"$ne": "deprecated"}})
        assert "@dept:{rd\\-core}" in rf
        assert "@effective_year:[2025 +inf]" in rf
        assert "-@status:{deprecated}" in rf
        assert compile_redis_filter(None) == "*"


# ==============================================================================
# 3. SQLiteDocStore 测试
# ==============================================================================


class TestSQLiteDocStore:
    def test_parents_documents_vision_assets_and_idempotent_delete(self, tmp_path: Path) -> None:
        db_file = tmp_path / "docstore.sqlite"
        with SQLiteDocStore(db_file) as ds:
            # 1. 写入父块（同时测试普通 dict 与带 model_dump() 的对象）
            class _FakeChunkModel:
                chunk_id = "p_002"
                metadata = SimpleNamespace(
                    doc_id="doc_A",
                    source_name="manual.pdf",
                    strategy="parent_child",
                    chunk_role="parent",
                )

                def model_dump(self, mode: str = "json") -> dict[str, Any]:
                    return {
                        "chunk_id": self.chunk_id,
                        "text": "NT-X800-Pro 完整父块排障指南",
                        "metadata": {"doc_id": "doc_A", "source_name": "manual.pdf"},
                    }

            n_p = ds.upsert_parents(
                [
                    {
                        "chunk_id": "p_001",
                        "doc_id": "doc_A",
                        "source_name": "manual.pdf",
                        "strategy": "parent_child",
                        "chunk_role": "parent",
                        "text": "第一章 概述",
                    },
                    _FakeChunkModel(),
                    {
                        "chunk_id": "p_003",
                        "doc_id": "doc_B",
                        "source_name": "policy.md",
                        "strategy": "parent_child",
                        "chunk_role": "parent",
                        "text": "2025 差旅制度",
                    },
                ]
            )
            assert n_p == 3
            assert ds.count_parents() == 3
            assert ds.count_parents("doc_A") == 2
            p2 = ds.get_parent("p_002")
            assert p2 is not None and "排障指南" in p2["text"]
            assert set(ds.get_parents(["p_001", "p_003", "missing"]).keys()) == {"p_001", "p_003"}

            # 2. 写入视觉资产与入库台账
            n_v = ds.upsert_vision_assets(
                "doc_A",
                [{"asset_uri": "assets/fig1.png", "page": 3, "bbox": [10, 20, 300, 400]}],
            )
            assert n_v == 1
            ds.record_document(
                doc_id="doc_A",
                source_name="manual.pdf",
                doc_type="pdf",
                strategy="parent_child",
                backend="qdrant",
                vector_count=12,
                parent_count=2,
                vision_asset_count=1,
                labels={"dept": "rd"},
            )
            ds.record_document(doc_id="doc_B", source_name="policy.md", backend="qdrant", vector_count=4)
            assert ds.has_document("doc_A") is True
            assert ds.get_document("doc_A")["labels"] == {"dept": "rd"}
            assert len(ds.list_documents()) == 2

        # 3. 冷重启重新打开验证持久性与事务级幂等清理
        with SQLiteDocStore(db_file) as ds2:
            assert len(ds2.get_vision_assets("doc_A")) == 1
            deleted = ds2.delete_document("doc_A")
            assert deleted == {"parents_deleted": 2, "vision_assets_deleted": 1, "documents_deleted": 1}
            assert ds2.has_document("doc_A") is False
            assert ds2.get_parent("p_001") is None
            assert ds2.get_vision_assets("doc_A") == []
            assert ds2.count_parents() == 1
            st = ds2.stats()
            assert st["documents"] == 1 and st["parents"] == 1 and st["vision_assets"] == 0


# ==============================================================================
# 4. 六大本地持久化引擎参数化统一 CRUD 契约测试
# ==============================================================================


def _make_enterprise_records(dim: int = 16) -> tuple[list[VectorRecord], dict[str, np.ndarray]]:
    """构造带明确语义方向与企业权限/部门/年份标签的确定性测试记录。"""
    rng = np.random.default_rng(202601)
    # 构造 4 个正交主导方向，确保各主题查询 Top-1 严格可预测
    basis = np.eye(dim, dtype=np.float32)

    def _near(axis_idx: int, noise_scale: float = 0.03) -> np.ndarray:
        v = basis[axis_idx] + rng.standard_normal(dim).astype(np.float32) * noise_scale
        return l2_normalize(v, dtype=np.float32)

    records = [
        VectorRecord(
            id="rd_err4092",
            vector=_near(0, 0.01),
            text="NT-X800-Pro ERR-4092 需检测 J4 线束并更换 PT100-B 探头",
            metadata={
                "doc_id": "doc_manual_01",
                "dept": "rd",
                "acl_role": "rd_staff",
                "effective_year": 2025,
                "status": "active",
                "tags": ["hardware", "err4092"],  # 嵌套列表检验无损序列化
            },
        ),
        VectorRecord(
            id="rd_err4093",
            vector=_near(0, 0.18),
            text="NT-X800-Pro ERR-4093 冷却液入口压力过低排查",
            metadata={
                "doc_id": "doc_manual_01",
                "dept": "rd",
                "acl_role": "rd_staff",
                "effective_year": 2025,
                "status": "active",
            },
        ),
        VectorRecord(
            id="hr_travel_2024",
            vector=_near(1, 0.01),
            text="2024 旧版差旅制度：一线城市住宿 500 元/晚（已废止）",
            metadata={
                "doc_id": "doc_travel_2024",
                "dept": "hr_admin",
                "acl_role": "public",
                "effective_year": 2024,
                "status": "deprecated",
            },
        ),
        VectorRecord(
            id="hr_travel_2025",
            vector=_near(1, 0.04),
            text="2025 现行差旅制度：一线城市住宿 720 元/晚，餐补 150 元/天",
            metadata={
                "doc_id": "doc_travel_2025",
                "dept": "hr_admin",
                "acl_role": "public",
                "effective_year": 2025,
                "status": "active",
            },
        ),
        VectorRecord(
            id="fin_exec_secret",
            vector=_near(2, 0.005),
            text="【机密】公司高管薪酬方案与年薪保密协议具体金额",
            metadata={
                "doc_id": "doc_exec_secret",
                "dept": "finance",
                "acl_role": "finance_exec",
                "effective_year": 2025,
                "status": "active",
            },
        ),
        VectorRecord(
            id="fin_public_q3",
            vector=_near(2, 0.25),
            text="公司 Q3 公开财报摘要与营收增长说明",
            metadata={
                "doc_id": "doc_q3_report",
                "dept": "finance",
                "acl_role": "public",
                "effective_year": 2025,
                "status": "active",
            },
        ),
        VectorRecord(
            id="ops_faq_public",
            vector=_near(3, 0.02),
            text="售后运维常见问题解答 FAQ",
            metadata={
                "doc_id": "doc_ops_faq",
                "dept": "ops",
                "acl_role": "public",
                "effective_year": 2026,
                "status": "active",
            },
        ),
    ]
    queries = {
        "tech": basis[0],
        "travel": basis[1],
        "secret": basis[2],
        "ops": basis[3],
    }
    return records, queries


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
def test_unified_vector_store_crud_contract(engine: str, tmp_path: Path) -> None:
    """只换一个 `engine` 参数，在全部 6 大本地持久化引擎上通过严格一致的 CRUD + 过滤 + 持久化契约。"""
    dim = 16
    records, queries = _make_enterprise_records(dim)
    store_dir = tmp_path / f"store_{engine}"
    col_name = "novatech_kb"

    with create_vector_store(
        engine,
        path=store_dir,
        collection_name=col_name,
        dimension=dim,
        metric="cosine",
    ) as store:
        assert isinstance(store, VectorStoreProtocol)
        assert isinstance(store, BaseVectorStore)

        # 1. 建集合 & 列表查询
        store.create_collection(col_name, dimension=dim, metric="cosine", recreate=True)
        assert store.has_collection(col_name) is True
        assert col_name in store.list_collections()

        # 2. 批量分片写入（batch_size=3 刻意触发多分片）
        written = store.upsert(records, batch_size=3)
        assert written == len(records)
        assert store.count() == len(records)

        # 3. 维度不匹配强拦截
        with pytest.raises(DimensionMismatchError):
            store.upsert([VectorRecord(id="bad_dim", vector=[1.0, 2.0, 3.0], text="bad")])
        with pytest.raises(DimensionMismatchError):
            store.search([1.0, 2.0, 3.0], top_k=2)

        # 4. 无过滤检索：严格按相似度降序且精确命中 Top-1
        hits_tech = store.search(queries["tech"], top_k=3)
        assert len(hits_tech) == 3
        assert hits_tech[0].id == "rd_err4092"
        assert hits_tech[0].score >= hits_tech[1].score >= hits_tech[2].score
        assert hits_tech[0].metadata.get("tags") == ["hardware", "err4092"]

        # 5. 声明式标量过滤：字典简写（范围 + 等值 + 不等）
        hits_policy = store.search(
            queries["travel"],
            top_k=3,
            filters={"dept": "hr_admin", "effective_year": {"$gte": 2025}, "status": {"$ne": "deprecated"}},
        )
        assert len(hits_policy) == 1
        assert hits_policy[0].id == "hr_travel_2025"

        # 6. AST 组合过滤（in_ + not_）
        flt_combo = MetadataFilter.in_("dept", ["rd", "ops"]) & MetadataFilter.not_(
            MetadataFilter.eq("effective_year", 2026)
        )
        hits_combo = store.search(queries["tech"], top_k=5, filters=flt_combo)
        assert {h.id for h in hits_combo} == {"rd_err4092", "rd_err4093"}
        assert store.count(filters=flt_combo) == 2

        # 7. 企业权限隔离防越权：普通员工搜高管机密问题，绝对禁止泄露 finance_exec！
        hits_acl = store.search(queries["secret"], top_k=5, filters={"acl_role": "public"})
        assert len(hits_acl) > 0
        assert all(h.metadata.get("acl_role") == "public" for h in hits_acl)
        assert all(h.id != "fin_exec_secret" for h in hits_acl)

        # 8. 精确主键 get() 回查
        fetched = store.get(["rd_err4092", "ops_faq_public", "not_exist"])
        assert [r.id for r in fetched] == ["rd_err4092", "ops_faq_public"]
        assert len(fetched[0].vector) == dim
        assert fetched[0].metadata["dept"] == "rd"

        # 9. 幂等覆盖更新（同 ID 覆盖文本与元数据，总条数不变）
        updated_policy = VectorRecord(
            id="hr_travel_2025",
            vector=records[3].vector,
            text="2026 修订版差旅制度：一线城市住宿 800 元/晚",
            metadata={
                "doc_id": "doc_travel_2025",
                "dept": "hr_admin",
                "acl_role": "public",
                "effective_year": 2026,
                "status": "active",
            },
        )
        store.upsert([updated_policy])
        assert store.count() == len(records)
        got_updated = store.get(["hr_travel_2025"])[0]
        assert got_updated.metadata["effective_year"] == 2026
        assert "800" in got_updated.text

        # 10. 按 ID 删除 + 按 doc_id 幂等覆盖删除 + 空参数安全拦截
        with pytest.raises(VectorStoreError):
            store.delete()
        del_id_cnt = store.delete(ids=["hr_travel_2024"])
        assert del_id_cnt == 1
        assert store.count() == len(records) - 1

        del_doc_cnt = store.delete_by_doc_id("doc_manual_01")
        assert del_doc_cnt == 2
        assert store.count() == len(records) - 3
        assert store.get(["rd_err4092", "rd_err4093"]) == []

        # 11. 健康检查与统计
        hc = store.health_check()
        assert hc["status"] == "ok"
        st = store.stats()
        assert st["count"] == len(records) - 3
        assert st["engine"] == engine

    # 12. 冷重启重新打开同一持久化目录，验证全部状态完整落盘
    with create_vector_store(
        engine,
        path=store_dir,
        collection_name=col_name,
        dimension=dim,
        metric="cosine",
    ) as reloaded:
        assert reloaded.has_collection(col_name) is True
        assert reloaded.count() == len(records) - 3
        got_after_reload = reloaded.get(["hr_travel_2025"])
        assert len(got_after_reload) == 1
        assert got_after_reload[0].metadata["effective_year"] == 2026
        hits_reload = reloaded.search(queries["travel"], top_k=2, filters={"effective_year": {"$gte": 2026}})
        assert any(h.id == "hr_travel_2025" for h in hits_reload)
        reloaded.drop_collection(col_name)
        assert reloaded.has_collection(col_name) is False


@pytest.mark.parametrize("engine", LOCAL_ENGINES)
@pytest.mark.parametrize("metric", ["cosine", "ip", "l2"])
def test_unified_score_semantics_across_metrics(engine: str, metric: str, tmp_path: Path) -> None:
    """验证全部 6 大引擎在 cosine / ip / l2 三种度量下均按相似度严格降序返回且 Top1 一致。"""
    v_best = [1.0, 0.0, 0.0, 0.0]
    v_mid = [0.6, 0.8, 0.0, 0.0]
    v_far = [0.0, 0.0, 1.0, 0.0]
    q = [0.95, 0.31225, 0.0, 0.0]

    with create_vector_store(
        engine,
        path=tmp_path / f"{engine}_{metric}",
        collection_name=f"col_{metric}",
        dimension=4,
        metric=metric,
    ) as store:
        store.create_collection(f"col_{metric}", dimension=4, metric=metric, recreate=True)
        store.upsert(
            [
                VectorRecord(id="far", vector=v_far, text="far"),
                VectorRecord(id="mid", vector=v_mid, text="mid"),
                VectorRecord(id="best", vector=v_best, text="best"),
            ]
        )
        hits = store.search(q, top_k=3)
        assert [h.id for h in hits] == ["best", "mid", "far"]
        assert hits[0].score > hits[1].score > hits[2].score


# ==============================================================================
# 5. FAISS 多索引内核与 Filtered-ANN 自适应代价路由专项测试
# ==============================================================================


class TestFaissSpecificFeatures:
    @pytest.mark.parametrize("index_type", ["flat", "hnsw", "ivf_flat", "ivf_pq"])
    def test_faiss_four_index_types_and_compact(self, index_type: str, tmp_path: Path) -> None:
        rng = np.random.default_rng(123)
        dim = 32
        n_docs = 300  # 足够满足 ivf_pq 训练样本数（>= 2^nbits）
        vecs = l2_normalize(rng.standard_normal((n_docs, dim)), dtype=np.float32)
        records = [
            VectorRecord(
                id=f"f_{i}",
                vector=vecs[i],
                text=f"doc {i}",
                metadata={"group": "target" if i < 20 else "other", "doc_id": f"d_{i // 10}"},
            )
            for i in range(n_docs)
        ]

        store_dir = tmp_path / f"faiss_{index_type}"
        with FaissVectorStore(
            path=store_dir,
            collection_name="idx_test",
            dimension=dim,
            metric="cosine",
            index_type=index_type,  # type: ignore[arg-type]
            ivf_nlist=8,
            ivf_nprobe=4,
            pq_m=8,
            pq_nbits=6,
        ) as store:
            store.create_collection("idx_test", dimension=dim, metric="cosine", recreate=True)
            store.upsert(records, batch_size=128)
            assert store.count() == n_docs
            hits = store.search(vecs[0], top_k=5)
            assert len(hits) == 5
            assert hits[0].score >= hits[-1].score

            deleted = store.delete(doc_id="d_0")
            assert deleted == 10
            removed = store.compact()
            assert removed >= 10
            assert store.count() == n_docs - 10

        with FaissVectorStore(path=store_dir, collection_name="idx_test") as reloaded:
            assert reloaded.count() == n_docs - 10
            assert len(reloaded.search(vecs[15], top_k=3)) == 3

    def test_faiss_filtered_ann_adaptive_cost_router(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(999)
        dim = 32
        n_docs = 1000
        vecs = l2_normalize(rng.standard_normal((n_docs, dim)), dtype=np.float32)
        records = [
            VectorRecord(
                id=f"r_{i}",
                vector=vecs[i],
                text=f"item {i}",
                metadata={
                    "half_bucket": "A" if i % 2 == 0 else "B",  # 50% 选择率
                    "tiny_tenant": i % 100,  # 1% 选择率（10 条 < 5% 阈值）
                },
            )
            for i in range(n_docs)
        ]
        with FaissVectorStore(
            path=tmp_path / "faiss_router",
            collection_name="router_col",
            dimension=dim,
            metric="cosine",
            index_type="hnsw",
            hnsw_m=8,
            hnsw_ef_search=16,
            adaptive_routing=True,
            fallback_selectivity_threshold=0.05,
        ) as store:
            store.create_collection("router_col", dimension=dim, recreate=True)
            store.upsert(records)

            # 50% 高选择率 -> 走 HNSW 原生预过滤
            hits_hi = store.search(vecs[0], top_k=5, filters={"half_bucket": "A"})
            assert len(hits_hi) == 5
            assert store.last_search_info["route"] == "ann_prefilter"

            # 1% 极低选择率 -> 自动触发自适应精确白名单扫描兜底，Recall = 100% 且返回全额条数
            q = vecs[7]
            hits_low = store.search(q, top_k=10, filters={"tiny_tenant": 7})
            assert store.last_search_info["route"] == "adaptive_exact_fallback"
            assert len(hits_low) == 10
            assert hits_low[0].id == "r_7"

            # 显式关闭自适应路由 -> 保持走 ann_prefilter 便于对照实验
            store.search(q, top_k=10, filters={"tiny_tenant": 7}, adaptive_routing=False)
            assert store.last_search_info["route"] == "ann_prefilter"


# ==============================================================================
# 6. Redis RediSearch 完整 Mock 契约测试与缺包异常测试
# ==============================================================================


class _FakeRedisFT:
    def __init__(self, parent: _FakeRedisClient, index_name: str) -> None:
        self._parent = parent
        self._index_name = index_name

    def create_index(self, fields: Any, definition: Any) -> None:
        args = list(getattr(definition, "args", []))
        prefixes: list[str] = []
        if "PREFIX" in args:
            p_idx = args.index("PREFIX")
            p_cnt = int(args[p_idx + 1])
            prefixes = [str(x) for x in args[p_idx + 2 : p_idx + 2 + p_cnt]]
        self._parent.indexes[self._index_name] = {
            "fields": fields,
            "prefix": prefixes,
        }

    def info(self) -> dict[bytes, Any]:
        if self._index_name not in self._parent.indexes:
            raise RuntimeError("Unknown Index name")
        prefixes = self._parent.indexes[self._index_name]["prefix"]
        cnt = sum(1 for k in self._parent.hashes if any(k.startswith(p) for p in prefixes))
        return {b"num_docs": cnt}

    def dropindex(self, delete_documents: bool = False) -> None:
        idx = self._parent.indexes.pop(self._index_name, None)
        if delete_documents and idx is not None:
            for k in list(self._parent.hashes.keys()):
                if any(k.startswith(p) for p in idx["prefix"]):
                    self._parent.hashes.pop(k, None)

    def search(self, query: Any, query_params: dict[str, Any] | None = None) -> Any:
        if self._index_name not in self._parent.indexes:
            raise RuntimeError("Unknown Index name")
        prefixes = self._parent.indexes[self._index_name]["prefix"]
        q_str = query.query_string()
        self._parent.last_queries.append(q_str)

        matched_keys = [k for k in self._parent.hashes if any(k.startswith(p) for p in prefixes)]
        # 支持简单 TAG 预过滤解析供契约测试精确验证
        if "@dept:{rd}" in q_str:
            matched_keys = [k for k in matched_keys if self._parent.hashes[k].get(b"dept") == b"rd"]
        if "@doc_id:{doc_del}" in q_str:
            matched_keys = [k for k in matched_keys if self._parent.hashes[k].get(b"doc_id") == b"doc_del"]

        q_vec = None
        if query_params and "vec" in query_params:
            q_vec = np.frombuffer(query_params["vec"], dtype=np.float32)

        docs = []
        for key in matched_keys:
            h = self._parent.hashes[key]
            emb = np.frombuffer(h[b"embedding"], dtype=np.float32)
            dist = 0.0
            if q_vec is not None:
                sim = float(cosine_similarity(q_vec, emb))
                dist = 1.0 - sim
            attrs = {k.decode(): v for k, v in h.items() if k != b"embedding"}
            attrs["id"] = key
            attrs["_omniloom_vec_dist"] = str(dist)
            docs.append(SimpleNamespace(**attrs))

        docs.sort(key=lambda d: float(d._omniloom_vec_dist))
        return SimpleNamespace(total=len(docs), docs=docs)


class _FakeRedisPipeline:
    def __init__(self, parent: _FakeRedisClient) -> None:
        self._parent = parent
        self._ops: list[tuple[str, Any]] = []

    def hset(self, key: str, mapping: dict[str, Any]) -> _FakeRedisPipeline:
        self._ops.append(("hset", (key, mapping)))
        return self

    def expire(self, key: str, ttl: int) -> _FakeRedisPipeline:
        self._ops.append(("expire", (key, ttl)))
        return self

    def execute(self) -> list[Any]:
        for op, args in self._ops:
            if op == "hset":
                key, mapping = args
                encoded: dict[bytes, bytes] = {}
                for k, v in mapping.items():
                    kb = k.encode() if isinstance(k, str) else k
                    vb = v if isinstance(v, (bytes, bytearray)) else str(v).encode()
                    encoded[kb] = bytes(vb)
                self._parent.hashes[key] = encoded
            elif op == "expire":
                key, ttl = args
                self._parent.ttls[key] = ttl
        self._ops.clear()
        return []


class _FakeRedisClient:
    def __init__(self) -> None:
        self.indexes: dict[str, dict[str, Any]] = {}
        self.hashes: dict[str, dict[bytes, bytes]] = {}
        self.ttls: dict[str, int] = {}
        self.last_queries: list[str] = []

    def ft(self, index_name: str) -> _FakeRedisFT:
        return _FakeRedisFT(self, index_name)

    def pipeline(self, transaction: bool = False) -> _FakeRedisPipeline:
        return _FakeRedisPipeline(self)

    def hgetall(self, key: str) -> dict[bytes, bytes]:
        return dict(self.hashes.get(key, {}))

    def delete(self, *keys: str) -> int:
        cnt = 0
        for k in keys:
            if k in self.hashes:
                del self.hashes[k]
                cnt += 1
        return cnt

    def execute_command(self, cmd: str) -> list[bytes]:
        if cmd == "FT._LIST":
            return [name.encode() for name in self.indexes]
        return []

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        pass


class TestRedisVectorStoreMock:
    def test_redis_full_crud_mock_contract(self) -> None:
        fake = _FakeRedisClient()
        with RedisVectorStore(
            client=fake,
            collection_name="redis_kb",
            dimension=4,
            metric="cosine",
            index_algorithm="HNSW",
            ttl=3600,
        ) as store:
            assert isinstance(store, VectorStoreProtocol)
            store.create_collection(
                "redis_kb",
                dimension=4,
                metric="cosine",
                schema_fields={"dept": "tag", "effective_year": "numeric"},
            )
            assert store.has_collection("redis_kb") is True
            assert "redis_kb" in store.list_collections()

            written = store.upsert(
                [
                    VectorRecord(
                        id="r1",
                        vector=[1.0, 0.0, 0.0, 0.0],
                        text="研发排障文档",
                        metadata={"dept": "rd", "effective_year": 2025, "doc_id": "doc_keep"},
                    ),
                    VectorRecord(
                        id="r2",
                        vector=[0.0, 1.0, 0.0, 0.0],
                        text="财务制度文档",
                        metadata={"dept": "finance", "effective_year": 2024, "doc_id": "doc_del"},
                    ),
                ]
            )
            assert written == 2
            assert store.count() == 2
            assert fake.ttls["omniloom:redis_kb:r1"] == 3600

            hits = store.search([0.9, 0.1, 0.0, 0.0], top_k=2, filters={"dept": "rd"})
            assert len(hits) == 1
            assert hits[0].id == "r1"
            assert hits[0].score > 0.9
            assert "@dept:{rd}" in fake.last_queries[-1]

            got = store.get(["r1"])
            assert len(got) == 1 and got[0].metadata["effective_year"] == 2025

            del_cnt = store.delete_by_doc_id("doc_del")
            assert del_cnt == 1
            assert store.count() == 1
            assert store.health_check()["status"] == "ok"

            store.drop_collection("redis_kb")
            assert store.has_collection("redis_kb") is False

    def test_missing_redis_package_raises_optional_dependency_error(self) -> None:
        with patch.dict(sys.modules, {"redis": None}), pytest.raises(OptionalDependencyError) as exc_info:
            RedisVectorStore(collection_name="x", dimension=4)
        assert exc_info.value.package == "redis"
        assert exc_info.value.extra == "redis"


# ==============================================================================
# 7. 注册中心、POSIX 保护与 omniloom-vdb CLI 测试
# ==============================================================================


class TestRegistryAndCLI:
    def test_registry_aliases_and_custom_extension(self, tmp_path: Path) -> None:
        engines = list_vector_stores()
        names = {e["name"] for e in engines}
        assert {"numpy", "faiss", "qdrant", "milvus", "chroma", "lancedb", "redis"}.issubset(names)

        with create_vector_store("chromadb", path=tmp_path / "alias_chroma", dimension=4) as s1:
            assert s1.engine_name == "chroma"
        with create_vector_store("lance", path=tmp_path / "alias_lance", dimension=4) as s2:
            assert s2.engine_name == "lancedb"
        with create_vector_store("milvus_lite", path=tmp_path / "alias_milvus", dimension=4) as s3:
            assert s3.engine_name == "milvus"

        with pytest.raises(EngineNotSupportedError):
            create_vector_store("unknown_db_xyz")

        # 独立注册表支持自定义子类注册
        reg = VectorStoreRegistry()
        reg.register_class("custom_np", NumpyVectorStore, aliases=("my_np",))
        with reg.create("my_np", path=tmp_path / "cnp", dimension=4) as custom_store:
            assert isinstance(custom_store, NumpyVectorStore)

        # POSIX 检测工具在本地临时盘返回不回退
        resolved, fell_back = resolve_posix_db_dir(tmp_path / "posix_ok")
        assert resolved.exists() and fell_back is False

    def test_cli_full_workflow(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        # 1. engines
        assert vdb_cli_main(["engines", "--json"]) == 0
        eng_json = json.loads(capsys.readouterr().out)
        assert len(eng_json) >= 7

        db_dir = tmp_path / "cli_vdb"
        jsonl = tmp_path / "records.jsonl"
        jsonl.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "id": "c1",
                            "vector": [1.0, 0.0, 0.0, 0.0],
                            "text": "研发排障文档",
                            "metadata": {"dept": "rd", "doc_id": "d1"},
                        },
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        {
                            "id": "c2",
                            "vector": [0.0, 1.0, 0.0, 0.0],
                            "text": "行政制度文档",
                            "metadata": {"dept": "hr", "doc_id": "d2"},
                        },
                        ensure_ascii=False,
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # 2. create
        assert vdb_cli_main(["create", "-e", "numpy", "-p", str(db_dir), "-c", "kb", "-d", "4", "--recreate"]) == 0
        capsys.readouterr()

        # 3. upsert
        assert vdb_cli_main(["upsert", "-e", "numpy", "-p", str(db_dir), "-c", "kb", "-i", str(jsonl)]) == 0
        up_out = json.loads(capsys.readouterr().out)
        assert up_out["upserted"] == 2 and up_out["total_count"] == 2

        # 4. search + filter
        assert (
            vdb_cli_main(
                [
                    "search",
                    "-e",
                    "numpy",
                    "-p",
                    str(db_dir),
                    "-c",
                    "kb",
                    "-v",
                    "[0.9, 0.1, 0.0, 0.0]",
                    "-k",
                    "3",
                    "-f",
                    '{"dept": "rd"}',
                    "--json",
                ]
            )
            == 0
        )
        hits_out = json.loads(capsys.readouterr().out)
        assert len(hits_out) == 1 and hits_out[0]["id"] == "c1"

        # 5. stats
        assert vdb_cli_main(["stats", "-e", "numpy", "-p", str(db_dir), "-c", "kb"]) == 0
        st_out = json.loads(capsys.readouterr().out)
        assert st_out["count"] == 2 and st_out["health"]["status"] == "ok"

        # 6. delete by doc-id
        assert vdb_cli_main(["delete", "-e", "numpy", "-p", str(db_dir), "-c", "kb", "--doc-id", "d2"]) == 0
        del_out = json.loads(capsys.readouterr().out)
        assert del_out["deleted"] == 1 and del_out["remaining"] == 1

        # 7. bench
        report_file = tmp_path / "bench_report.json"
        assert (
            vdb_cli_main(
                [
                    "bench",
                    "--engines",
                    "numpy,faiss",
                    "--n-docs",
                    "80",
                    "--n-queries",
                    "5",
                    "--dim",
                    "16",
                    "--top-k",
                    "5",
                    "--output",
                    str(report_file),
                ]
            )
            == 0
        )
        bench_table = capsys.readouterr().out
        assert "numpy" in bench_table and "faiss" in bench_table
        assert report_file.exists()
