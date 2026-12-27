"""OmniLoomPipeline 端到端离线编排与主 CLI (`omniloom`) 单元测试。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from omniloom.cli.main import main as cli_main
from omniloom.pipeline import OmniLoomPipeline
from omniloom.version import __version__


def _deterministic_embed(texts: list[str], dim: int = 32) -> np.ndarray:
    """基于关键词词袋哈希的确定性向量生成器（完全离线、保证相关查询余弦分最高）。"""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, txt in enumerate(texts):
        lower = txt.lower()
        # 既包含 2-gram 字符特征也包含英文单词，保证中英文查询都有稳定语义重叠
        tokens = [w for w in lower.replace("\n", " ").split() if len(w) >= 2]
        chars = [lower[i : i + 2] for i in range(max(0, len(lower) - 1)) if not lower[i : i + 2].isspace()]
        for feat in tokens + chars:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
            bucket = int.from_bytes(digest, "little") % dim
            out[row_idx, bucket] += 1.0
        norm = float(np.linalg.norm(out[row_idx]))
        if norm > 0:
            out[row_idx] /= norm
        else:
            out[row_idx, 0] = 1.0
    return out


def _stub_llm(system_prompt: str, user_prompt: str) -> str:
    return f"基于检索证据回答：已读取上下文长度={len(user_prompt)}，结论如 [证据 1] 所示。"


def _build_sample_docs(raw_dir: Path) -> dict[str, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    md_path = raw_dir / "rag_architecture.md"
    md_path.write_text(
        "# OmniLoom 架构白皮书\n\n"
        "## 1. 高可用模型网关\n\n"
        "OmniLoom 支持全链路 OpenAI 协议兼容，内置熔断器、Prefix Caching 成本计量以及硅基流动 Embedding/Reranker 专用适配。\n\n"
        "## 2. 异构向量库统一层\n\n"
        "开发者仅需切换 `engine` 参数，即可在 FAISS、Qdrant、Milvus Lite、ChromaDB、LanceDB 与 Redis 之间无缝迁移。\n",
        encoding="utf-8",
    )

    html_path = raw_dir / "governance_guide.html"
    html_path.write_text(
        "<!doctype html><html><head><title>知识治理规范</title></head><body>"
        "<article><h1>异构文档知识治理流程</h1>"
        "<p>所有 PDF、DOCX、PPTX、XLSX、HTML 异构文档经过六阶段流水线治理后，统一收敛为带 YAML Frontmatter 与双向坐标索引的同构 Markdown 资产。</p>"
        "<table><thead><tr><th>格式</th><th>主解析器</th><th>收敛产物</th></tr></thead>"
        "<tbody><tr><td>PDF</td><td>PaddleOCR-VL / PyMuPDF</td><td>MD + content_list.json</td></tr>"
        "<tr><td>PPTX</td><td>LibreOffice + 视觉索引</td><td>MD + page_png</td></tr></tbody></table>"
        "</article></body></html>",
        encoding="utf-8",
    )

    # 额外创建一个内容完全一致的重复文件，验证批量治理去重逻辑
    dup_path = raw_dir / "rag_architecture_dup.md"
    dup_path.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {"md": md_path, "html": html_path, "dup": dup_path}


@pytest.mark.parametrize("engine", ["numpy", "faiss", "qdrant"])
def test_pipeline_ingest_file_search_ask_offline(tmp_path: Path, engine: str) -> None:
    """验证 OmniLoomPipeline 在多个本地持久化向量后端上的全链路闭环。"""
    docs = _build_sample_docs(tmp_path / "raw")
    ws = tmp_path / f"ws_{engine}"

    with OmniLoomPipeline(
        workspace_dir=ws,
        vector_engine=engine,
        collection_name=f"test_{engine}",
        embed_fn=_deterministic_embed,
        llm_fn=_stub_llm,
    ) as pipe:
        r1 = pipe.ingest_file(docs["md"], strategy="ir_rechunk", labels={"dept": "arch"})
        r2 = pipe.ingest_file(docs["html"], strategy="ir_rechunk", labels={"dept": "gov"})

        assert r1.governance_status == "ok"
        assert r1.indexed_vectors > 0
        assert r1.governed_md_path and Path(r1.governed_md_path).exists()

        assert r2.governance_status == "ok"
        assert r2.indexed_vectors > 0

        st = pipe.status()
        assert st["document_count"] == 2
        assert st["total_vectors"] == r1.indexed_vectors + r2.indexed_vectors

        # 验证元数据标签过滤检索隔离
        hits_gov = pipe.search("异构文档知识治理流程", top_k=3, filters={"dept": "gov"})
        assert hits_gov
        assert all(h.labels.get("dept") == "gov" for h in hits_gov)

        # 验证端到端 RAG 问答
        ans = pipe.ask("OmniLoom 支持哪些向量库？", top_k=2, filters={"dept": "arch"})
        assert "[证据 1]" in ans.answer
        assert len(ans.hits) >= 1
        assert all(h.labels.get("dept") == "arch" for h in ans.hits)


def test_pipeline_ingest_directory_with_dedup(tmp_path: Path) -> None:
    """验证 ingest_directory 批量治理、自动去重与入库。"""
    raw_dir = tmp_path / "batch_raw"
    _build_sample_docs(raw_dir)
    ws = tmp_path / "ws_batch"

    with OmniLoomPipeline(
        workspace_dir=ws,
        vector_engine="numpy",
        collection_name="batch_kb",
        embed_fn=_deterministic_embed,
        llm_fn=_stub_llm,
    ) as pipe:
        outcomes = pipe.ingest_directory(raw_dir, strategy="ir_rechunk", auto_profile=False)
        statuses = [o.governance_status for o in outcomes]
        assert statuses.count("ok") == 2
        assert "skipped_duplicate" in statuses
        assert pipe.status()["document_count"] == 2


def test_master_cli_doctor_init_env_and_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """验证主 CLI `omniloom` 的 doctor / init-env 以及四个子 CLI 路由透传。"""
    # 1. doctor --json
    assert cli_main(["doctor", "--json"]) == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["omniloom_version"] == __version__
    engines = {item["engine"] for item in doc_payload["vector_stores"]}
    assert {"numpy", "faiss", "qdrant", "milvus", "chroma", "lancedb", "redis"}.issubset(engines)

    # 2. init-env 创建与防覆盖保护
    env_out = tmp_path / ".env"
    assert cli_main(["init-env", "-o", str(env_out)]) == 0
    assert env_out.exists()
    content = env_out.read_text(encoding="utf-8")
    assert "OMNILOOM_LLM_API_KEY" in content
    assert "SILICONFLOW_API_KEY" in content
    assert "PADDLE_OCR_TOKEN" in content
    capsys.readouterr()

    assert cli_main(["init-env", "-o", str(env_out)]) == 0
    assert "已存在" in capsys.readouterr().out

    # 3. 路由透传子 CLI
    assert cli_main(["vdb", "engines", "--json"]) == 0
    vdb_out = json.loads(capsys.readouterr().out)
    assert len(vdb_out) >= 7

    assert cli_main(["govern", "formats"]) == 0
    gov_out = capsys.readouterr().out
    assert "pdf" in gov_out.lower()

    assert cli_main(["chunk", "list"]) == 0
    chk_out = capsys.readouterr().out
    assert "ir_rechunk" in chk_out
