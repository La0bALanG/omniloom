"""OmniLoom `omniloom.retrieval` 云端真实 API + 复杂 PDF 全栈端到端集成测试。

运行前提：当前目录或上级目录存在配置了真实凭据的 `.env`（DEEPSEEK / SILICONFLOW）。
运行命令：pytest tests/integration/test_retrieval_live.py -m live -v -s
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from omniloom.config import load_project_env
from omniloom.models import OmniModelClient
from omniloom.pipeline import OmniLoomPipeline
from omniloom.retrieval import (
    AgenticVisualQA,
    ContextAssembler,
    ContextCompressor,
    CRAGConfidenceGate,
    HybridRetrievalOrchestrator,
    InstructionReranker,
    QueryTransformer,
    RAGFlowTermWeighter,
    ReasoningListwiseReranker,
    RetrievalDocument,
    RetrievalHit,
    VisualNativeRetriever,
    render_pdf_pages,
)

load_project_env()
_HAS_LIVE_KEYS = bool(
    os.getenv("SILICONFLOW_API_KEY")
    and (os.getenv("OMNILOOM_LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY"))
)
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not _HAS_LIVE_KEYS, reason="需要真实 .env（LLM + SiliconFlow API Key）"),
]


def _build_live_enterprise_docs() -> list[RetrievalDocument]:
    return [
        RetrievalDocument(
            chunk_id="travel_2025__c01",
            doc_id="travel_2025",
            text="2025 现行差旅制度（2025-07-01 起生效，正式制度）：一线城市（北上广深）普通员工住宿报销上限为 720 元/晚，每天伙食补助 150 元；普通员工乘坐高铁仅限二等座，严禁报销一等座。",
            department="finance",
            effective_date="2025-07-01",
            effective_year=2025,
            status="active",
            access_level="public",
            authority_score=1.0,
            summary="2025 现行差旅住宿（720元）、伙食补助（150元）与高铁二等座正式报销规定。",
        ),
        RetrievalDocument(
            chunk_id="travel_2024__c01",
            doc_id="travel_2024",
            text="2024 旧版差旅制度（已废止，2024-01-01 发布）：一线城市普通员工住宿报销上限为 550 元/晚，每天伙食补助 100 元。",
            department="finance",
            effective_date="2024-01-01",
            effective_year=2024,
            status="deprecated",
            access_level="public",
            authority_score=0.72,
            summary="2024 已废止历史差旅制度旧标准（550元）。",
        ),
        RetrievalDocument(
            chunk_id="patent_policy__c01",
            doc_id="hr_patent_2025",
            text=(
                "星辰智造长期鼓励研发创新并设立专项知识产权奖励。\n"
                "凡研发中心正式在编工程师获批国家核心发明专利后，每项可申领一次性专项现金奖励 6 万元人民币。\n"
                "但上述 6 万元专项奖金对入职未满 6 个月的新人及外包劳务人员一概不适用，严禁违规申领或代领。\n"
                "审批通过后由人力资源部按季度统一发放并归档。"
            ),
            department="hr",
            effective_date="2025-05-01",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.95,
            summary="专利 6 万元专项奖励标准及新人入职未满 6 个月不适用红线。",
        ),
        RetrievalDocument(
            chunk_id="err_4093__c01",
            doc_id="ops_manual_2025",
            text="告警编码 ERR-4093 排障规程：当工业视觉机台温度超过 88℃ 触发降频保护时，须立即排查水冷泵回路压力是否低于 0.35 MPa，并在 15 分钟内更换滤芯。",
            parent_id="ops_manual_2025",
            parent_text="【星辰智造产线温控排障全册】告警编码 ERR-4093 排障规程：当工业视觉机台温度超过 88℃ 触发降频保护时，须立即排查水冷泵回路压力是否低于 0.35 MPa，并在 15 分钟内更换滤芯并提交工单。",
            department="ops",
            effective_date="2025-08-20",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.92,
            summary="ERR-4093 机台 88℃ 降频保护与水冷压力排查 SOP。",
        ),
        RetrievalDocument(
            chunk_id="budget_rd2__c01",
            doc_id="budget_2025",
            text="| 部门 | 预算科目 | 年度预算 | Q3实际支出 | 负责人 |\n| --- | --- | --- | --- | --- |\n| 研发二部 | GPU算力租赁 | 420万元 | 388万元 | 林致远 |",
            department="rd",
            effective_date="2025-10-10",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.92,
            summary="2025 研发二部 GPU 算力租赁年度预算 420 万与 Q3 实际支出 388 万台账。",
        ),
        RetrievalDocument(
            chunk_id="budget_dup1__c00",
            doc_id="budget_warn_1",
            text="供应链部华东仓物流加急费超支周报：年度预算 95 万元，Q3 实际支出 112 万元，已超支 17 万元。",
            department="supply",
            effective_date="2025-10-11",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.80,
        ),
        RetrievalDocument(
            chunk_id="budget_dup2__c00",
            doc_id="budget_warn_2",
            text="供应链部华东仓物流加急费超支周报（抄送副本）：年度预算 95 万元，Q3 实际支出 112 万元，已超支 17 万元。",
            department="supply",
            effective_date="2025-10-12",
            effective_year=2025,
            status="active",
            access_level="internal",
            authority_score=0.80,
        ),
        RetrievalDocument(
            chunk_id="hr_conf__c01",
            doc_id="hr_confidential",
            text="高管保密薪酬与期权池分配方案（绝密）：2025 核心管理层激励总额 1800 万元。",
            department="hr",
            effective_date="2025-10-01",
            effective_year=2025,
            status="active",
            access_level="confidential",
            authority_score=0.98,
        ),
    ]


def test_live_query_transform_and_hybrid_orchestrator(tmp_path: Path) -> None:
    """真机实测预检索与混合检索：真实 LLM 查询变换 + 真实 Qwen3-Embedding + Qdrant 原生 DBSF + 自适应多通道路由 + ACL。"""
    docs = _build_live_enterprise_docs()
    with OmniModelClient() as client:
        qt = QueryTransformer(client, term_weighter=RAGFlowTermWeighter())

        # 1. BRIGHT CoT + HyDE 私域编码防编造护栏
        cot = qt.cot_expand("产线机台老是过热掉频，应该优先检查什么部件？")
        assert cot.queries and len(cot.queries[0]) > 15
        hyde_guarded = qt.hyde("报警 ERR-4093 怎么排查？", guard_private_codes=True)
        assert hyde_guarded.guarded is True

        # 2. HybridRetrievalOrchestrator（含 Qdrant 原生 DBSF + Dense 缓存 + 时效权威 + ACL）
        orch = HybridRetrievalOrchestrator.from_documents(
            docs,
            model_client=client,
            dimensions=512,
            enable_qdrant=True,
            enable_colbert=False,
            cache_dir=tmp_path / "dense_cache",
        )
        hits_travel = orch.retrieve_adaptive("一线城市差旅住宿报销上限是多少元？", top_k=3)
        assert hits_travel and hits_travel[0].chunk_id == "travel_2025__c01"

        hits_err = orch.retrieve_adaptive("ERR-4093 降频保护排查步骤", top_k=3)
        assert hits_err and hits_err[0].chunk_id == "err_4093__c01"

        # 3. 服务端硬 ACL Pre-Filter：public 身份严禁召回 confidential 薪酬文档
        q_pub = orch.retrievers["qdrant_native"].retrieve(
            "高管保密薪酬与期权池", top_k=5, filters={"max_access_level": "public"}, fusion_mode="dbsf"
        )
        assert all(h.document.access_level == "public" for h in q_pub)


def test_live_instruction_rerank_listwise_crag_provence_and_assembler() -> None:
    """真机实测后检索工程：指令精排新旧分离 + Reasoning Listwise + CRAG 零幻觉拒答 + Provence 剪枝 + ContextAssembler。"""
    docs = _build_live_enterprise_docs()
    id2doc = {d.chunk_id: d for d in docs}
    with OmniModelClient() as client:
        # 1. Instruction-Following Reranker：业务指令压低 2024 废止旧规
        reranker = InstructionReranker(client)
        pair_hits = [
            RetrievalHit(document=id2doc["travel_2024__c01"], score=0.9, source="coarse"),
            RetrievalHit(document=id2doc["travel_2025__c01"], score=0.9, source="coarse"),
        ]
        ranked_instr = reranker.rerank_hits(
            "一线城市差旅住宿报销上限是多少元？",
            pair_hits,
            top_n=2,
            instruction="严格优先 2025 现行正式制度；已废止的 2024 历史版本必须判定为不相关并给极低分。",
        )
        assert ranked_instr[0].chunk_id == "travel_2025__c01"
        assert ranked_instr[0].score > ranked_instr[1].score * 5.0

        # 2. Reasoning Listwise（强制 JSON，零回退）
        lw_res = ReasoningListwiseReranker(client).rerank(
            "2025 现行差旅制度一线住宿上限是多少元？", pair_hits, top_n=2
        )
        assert not lw_res.fallback_used and lw_res.hits[0].chunk_id == "travel_2025__c01" and len(lw_res.reason) > 5

        # 3. CRAG 三态置信度门控：域外“游艇报销编号”零幻觉拒答
        gate = CRAGConfidenceGate(client)
        all_hits = [RetrievalHit(document=d, score=0.5, source="coarse") for d in docs]
        dec_in = gate.evaluate("2025 现行差旅制度一线城市住宿上限是多少？", all_hits, top_k=3)
        dec_ood = gate.evaluate("公司 CEO 张三购买私人游艇的发票报销编号是多少？", all_hits, top_k=3)
        assert dec_in.state == "correct" and not dec_in.refused
        assert dec_ood.state == "incorrect" and dec_ood.refused and dec_ood.top_score < 0.15

        # 4. Provence 风格交叉编码剪枝（保留否定红线 + 表格完整）
        comp = ContextCompressor(client)
        pruned, ms = comp.provence_prune(
            "入职两个月的新人获批发明专利可以领 6 万奖金吗？",
            [id2doc["patent_policy__c01"].text],
            prune_threshold=0.12,
        )
        assert "未满 6 个月" in pruned and ms > 0.0

        # 5. ContextAssembler 冲突隔离 + MMR + XML 锚点
        vecs = client.embed_texts([d.clean_text for d in docs], dimensions=512, normalize=True)
        embs = {d.chunk_id: vecs[i] for i, d in enumerate(docs)}
        mixed_pool = [
            RetrievalHit(document=id2doc["travel_2025__c01"], score=0.985, source="rerank"),
            RetrievalHit(document=id2doc["travel_2024__c01"], score=0.912, source="rerank"),
            RetrievalHit(document=id2doc["budget_dup1__c00"], score=0.880, source="rerank"),
            RetrievalHit(document=id2doc["budget_dup2__c00"], score=0.875, source="rerank"),
            RetrievalHit(document=id2doc["budget_rd2__c01"], score=0.840, source="rerank"),
        ]
        asm = ContextAssembler(embs, max_budget_tokens=620).assemble(
            mixed_pool, min_score=0.20, mmr_lambda=0.45, mmr_top_k=3, drop_superseded_deprecated=True
        )
        assert "travel_2024__c01" not in asm.kept_ids
        assert "travel_2025__c01" in asm.kept_ids and "budget_rd2__c01" in asm.kept_ids
        assert '<evidence id="E1"' in asm.context and len(asm.conflicts_detected) == 1


def test_live_visual_native_pdf_retrieval_gmm_and_vlm(tmp_path: Path) -> None:
    """真机实测视觉原生多模态：真实科研论文 PDF 渲染 -> Qwen3-VL-Embedding/Reranker 像素检索 -> GMM 选页 -> VLM 读图。"""
    env_pdf = os.getenv("OMNILOOM_TEST_PDF", "").strip()
    pdf_candidates = [
        *( [Path(env_pdf).expanduser()] if env_pdf else [] ),
        Path(__file__).resolve().parents[1] / "fixtures" / "real_docs" / "2006.11239v2.pdf",
    ]
    real_pdf = next((p for p in pdf_candidates if p.is_file()), None)
    if real_pdf is None:
        # 兜底：若该路径无 PDF，则使用 PyMuPDF 现场生成含图表/数据表格的 3 页复杂矢量 PDF
        import fitz  # type: ignore[import-not-found]

        real_pdf = tmp_path / "synthetic_report.pdf"
        doc = fitz.open()
        p1 = doc.new_page(width=612, height=792)
        p1.insert_text((72, 100), "NovaTech 2025 Q3 Financial Summary\nEast China Revenue: 428.5M RMB\nGross Margin: 41.2%", fontsize=16)
        p2 = doc.new_page(width=612, height=792)
        p2.insert_text((72, 100), "System Architecture & SLA Table\nService SVC-05 Annual Availability: 99.99%\nP1 Response Limit: 5 minutes", fontsize=16)
        p3 = doc.new_page(width=612, height=792)
        p3.insert_text((72, 100), "Appendix: Office Locations and Contact Directory\nShanghai / Beijing / Shenzhen", fontsize=14)
        doc.save(str(real_pdf))
        doc.close()
        pages_to_render = [1, 2, 3]
        question = "What is the annual availability SLA and P1 response limit of service SVC-05?"
        expect_kw = "99.99"
    else:
        # 使用真实 DDPM 经典论文第 1、4、5 页（第 5 页含 Table 1 CIFAR-10 FID 3.17）
        pages_to_render = [1, 4, 5]
        question = "In Table 1 on CIFAR-10 unconditional generation, what FID score does DDPM (L_simple) achieve?"
        expect_kw = "3.17"

    pages = render_pdf_pages(real_pdf, tmp_path / "vision_pages", dpi=150, doc_id="live_pdf", pages=pages_to_render)
    assert len(pages) == len(pages_to_render)
    assert (tmp_path / "vision_pages" / "vision_index.json").is_file()

    with OmniModelClient() as client:
        v_ret = VisualNativeRetriever(pages, model_client=client, dimensions=512, cache_dir=tmp_path / "v_cache")
        hits, gmm = v_ret.search_pages(question, top_k=2, rerank=True, rerank_candidates=len(pages), use_gmm=True)
        assert hits and gmm is not None and gmm.dynamic_k >= 1
        # 确认真实消耗了图像 Token（零伪多模态退化）
        assert client.ledger_summary()["image_tokens"] > 0

        qa = AgenticVisualQA(client)
        ans = qa.answer_pages(question, [h.page for h in hits[:2]])
        assert expect_kw in ans.answer


def test_live_pipeline_with_crag_and_xml_context_assembler(tmp_path: Path) -> None:
    """真机实测 `OmniLoomPipeline` 融合 CRAG 零幻觉拒答与 ContextAssembler XML 溯源生成。"""
    md_doc = tmp_path / "policy.md"
    md_doc.write_text(
        "# 2025 差旅报销规范\n\n一线城市普通员工住宿报销上限为 720 元/晚，每天伙食补助 150 元，高铁仅限二等座。\n",
        encoding="utf-8",
    )
    with OmniLoomPipeline(workspace_dir=tmp_path / "ws", vector_engine="qdrant") as pipe:
        ing = pipe.ingest_file(md_doc, strategy="ir_rechunk", skip_governance_if_md=True)
        assert ing.indexed_vectors >= 1

        ans_in = pipe.ask("一线城市住宿上限是多少元？", top_k=3, use_crag_gate=True, assemble_context=True)
        assert not ans_in.refused and ans_in.crag_state == "correct" and "720" in ans_in.answer

        ans_ood = pipe.ask("CEO 张三购买私人游艇的发票编号是多少？", top_k=3, use_crag_gate=True, assemble_context=True)
        assert ans_ood.refused and ans_ood.crag_state == "incorrect"
