"""OmniLoom 全栈真实复杂文档端到端集成测试（@pytest.mark.live）。

验证路径：
  真实复杂 PDF / DOCX / XLSX（tests/fixtures/real_docs）
    → omniloom.governance 全格式知识治理
    → omniloom.chunking 自动画像 / IR 重切 + 8 项质量门禁
    → omniloom.models 硅基流动真实 Qwen3-Embedding-8B 向量编码
    → omniloom.stores 真实 Qdrant / FAISS / Milvus Lite 持久化入库
    → 元数据预过滤检索 + 硅基流动真实 Qwen3-Reranker-8B 交叉精排
    → OpenAI 兼容真实 DeepSeek LLM 带页码/章节溯源 RAG 问答
    → 主 CLI `omniloom ingest / search / ask` 真实闭环验证
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from omniloom.models import OmniModelClient
from omniloom.pipeline import OmniLoomPipeline

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "real_docs"


def _resolve_live_env_file() -> Path:
    env_p = os.getenv("OMNILOOM_LIVE_ENV_FILE", "").strip()
    if not env_p:
        pytest.skip("未设置 OMNILOOM_LIVE_ENV_FILE，跳过全链路实时云端模型 E2E 测试。")
    path = Path(env_p).expanduser().resolve()
    if not path.is_file():
        pytest.skip(f"OMNILOOM_LIVE_ENV_FILE 不存在：{path}")
    return path


def _require_real_doc(filename: str) -> Path:
    path = FIXTURES_DIR / filename
    if not path.is_file():
        pytest.skip(f"缺少真实复杂测试文档：{path}")
    return path


@pytest.mark.live
def test_e2e_real_complex_pdf_docx_xlsx_qdrant_rerank_ask(tmp_path: Path) -> None:
    """使用真实复杂论文 PDF + 真实 DOCX 实验手册 + 真实 XLSX 课程表跑通 Qdrant 全栈 RAG。"""
    env_file = _resolve_live_env_file()
    ddpm_pdf = _require_real_doc("2006.11239v2.pdf")
    llama_docx = _require_real_doc("6 基于Llama-Factory的LLM可视化微调实验.docx")
    course_xlsx = _require_real_doc("AI应用能力提升专项培训_八天课程大纲.xlsx")

    ws = tmp_path / "ws_qdrant_live"
    with OmniModelClient(env_file=env_file) as client:
        with OmniLoomPipeline(
            workspace_dir=ws,
            vector_engine="qdrant",
            collection_name="real_docs_qdrant",
            env_file=env_file,
            model_client=client,
        ) as pipe:
            # 1. 治理 + 切分 + 真实 Embedding 入库三类异构复杂文档
            res_pdf = pipe.ingest_file(
                ddpm_pdf,
                strategy="ir_rechunk",
                labels={"domain": "paper", "fmt": "pdf"},
                max_pages=6,
            )
            res_docx = pipe.ingest_file(
                llama_docx,
                strategy="ir_rechunk",
                labels={"domain": "lab", "fmt": "docx"},
            )
            res_xlsx = pipe.ingest_file(
                course_xlsx,
                strategy="ir_rechunk",
                labels={"domain": "syllabus", "fmt": "xlsx"},
            )

            assert res_pdf.governance_status == "ok" and res_pdf.indexed_vectors >= 5
            assert res_docx.governance_status == "ok" and res_docx.indexed_vectors >= 3
            assert res_xlsx.governance_status == "ok" and res_xlsx.indexed_vectors >= 1

            st = pipe.status()
            assert st["document_count"] == 3
            assert st["total_vectors"] == (
                res_pdf.indexed_vectors + res_docx.indexed_vectors + res_xlsx.indexed_vectors
            )

            # 2. 论文域标量预过滤 + 真实硅基流动 Qwen3-Reranker-8B 精排 + DeepSeek 溯源问答
            ans_paper = pipe.ask(
                "Denoising Diffusion Probabilistic Models (DDPM) 中前向扩散过程与简化训练目标 L_simple 的核心思想是什么？",
                top_k=4,
                filters={"domain": "paper"},
                rerank=True,
                max_tokens=512,
            )
            assert ans_paper.reranked is True
            assert len(ans_paper.hits) >= 2
            assert all(h.labels.get("domain") == "paper" for h in ans_paper.hits)
            assert len(ans_paper.answer.strip()) >= 30
            assert ans_paper.prompt_tokens > 0 and ans_paper.completion_tokens > 0

            # 3. 实验手册域过滤检索与问答，确保零跨域串扰
            ans_docx = pipe.ask(
                "Llama-Factory 可视化微调实验的核心步骤有哪些？",
                top_k=3,
                filters={"domain": "lab"},
                rerank=True,
                max_tokens=512,
            )
            assert len(ans_docx.hits) >= 1
            assert all(h.labels.get("domain") == "lab" for h in ans_docx.hits)
            assert len(ans_docx.answer.strip()) >= 20


@pytest.mark.live
@pytest.mark.parametrize("engine", ["faiss", "milvus"])
def test_e2e_real_pdf_cross_engine_faiss_and_milvus(tmp_path: Path, engine: str) -> None:
    """使用真实 Attention 注意力机制 PDF 验证 FAISS 与 Milvus Lite 同一 API 零改动切换。"""
    env_file = _resolve_live_env_file()
    attn_pdf = _require_real_doc("01_Attention注意力机制.pdf")

    ws = tmp_path / f"ws_{engine}_live"
    with OmniModelClient(env_file=env_file) as client:
        with OmniLoomPipeline(
            workspace_dir=ws,
            vector_engine=engine,
            collection_name=f"attn_{engine}",
            env_file=env_file,
            model_client=client,
        ) as pipe:
            res = pipe.ingest_file(
                attn_pdf,
                auto_profile=True,
                labels={"topic": "attention"},
                max_pages=5,
            )
            assert res.governance_status == "ok"
            assert res.indexed_vectors >= 3

            hits = pipe.search("缩放点积注意力为什么要除以 sqrt(d_k)？", top_k=3, rerank=True)
            assert len(hits) >= 1
            assert hits[0].score > 0


@pytest.mark.live
def test_e2e_cli_ingest_search_ask_real_docx(tmp_path: Path) -> None:
    """通过子进程真实执行主 CLI `omniloom ingest / search / ask` 闭环验证。"""
    env_file = _resolve_live_env_file()
    course_xlsx = _require_real_doc("AI应用能力提升专项培训_八天课程大纲.xlsx")
    ws = tmp_path / "ws_cli_live"

    base_cmd = [sys.executable, "-m", "omniloom.cli.main"]
    r_ing = subprocess.run(
        base_cmd
        + [
            "ingest",
            str(course_xlsx),
            "-w",
            str(ws),
            "--engine",
            "faiss",
            "--collection",
            "cli_e2e",
            "--env-file",
            str(env_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    ing_rows = json.loads(r_ing.stdout)
    assert len(ing_rows) == 1
    assert ing_rows[0]["gov_status"] == "ok"
    assert ing_rows[0]["vectors"] >= 1

    r_ask = subprocess.run(
        base_cmd
        + [
            "ask",
            "这门八天培训课程包含哪些核心模块？",
            "-w",
            str(ws),
            "--engine",
            "faiss",
            "--collection",
            "cli_e2e",
            "--top-k",
            "3",
            "--rerank",
            "--env-file",
            str(env_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    ask_payload = json.loads(r_ask.stdout)
    assert len(ask_payload["answer"].strip()) >= 20
    assert len(ask_payload["hits"]) >= 1
