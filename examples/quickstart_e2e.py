"""OmniLoom 全栈端到端快速体验脚本。

支持两种运行模式：
1. 离线演示模式（默认，无需任何 API Key）：使用内置确定性 Stub 向量与回答函数，
   秒级验证「异构文档治理 → 智能切分 → FAISS 持久化 → 标签过滤检索 → RAG 问答」完整链路；
2. 真实云端模式（传入 `--live --env-file ./.env`）：使用你本地 `.env` 中的硅基流动
   Embedding/Reranker 与 OpenAI 兼容 LLM 真实运行。

运行示例：
  python examples/quickstart_e2e.py
  python examples/quickstart_e2e.py --live --env-file ./.env --engine qdrant
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from omniloom.pipeline import OmniLoomPipeline


def offline_stub_embed(texts: list[str], dim: int = 32) -> np.ndarray:
    """仅用于离线零密钥体验的确定性哈希向量编码器。"""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, txt in enumerate(texts):
        s = txt.lower()
        grams = [s[i : i + 2] for i in range(max(0, len(s) - 1)) if not s[i : i + 2].isspace()]
        for g in grams or [s]:
            h = hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest()
            mat[idx, int.from_bytes(h, "little") % dim] += 1.0
        norm = float(np.linalg.norm(mat[idx]))
        mat[idx] = mat[idx] / norm if norm > 0 else np.eye(1, dim, dtype=np.float32)[0]
    return mat


def offline_stub_llm(_system_prompt: str, user_prompt: str) -> str:
    """仅用于离线零密钥体验的演示回答生成器。"""
    return f"【离线演示回答】已基于检索证据完成上下文拼装（共 {len(user_prompt)} 字符），核心依据见 [证据 1]。"


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniLoom 端到端快速上手示例")
    parser.add_argument("--live", action="store_true", help="启用真实云端模型（需准备 .env 文件）")
    parser.add_argument("--env-file", default=None, help=".env 配置文件路径")
    parser.add_argument("--engine", default="faiss", help="向量库引擎（faiss/qdrant/milvus/chroma/lancedb/numpy）")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="omniloom_demo_") as tmp:
        root = Path(tmp)
        sample_md = root / "omniloom_intro.md"
        sample_md.write_text(
            "# OmniLoom 生产级 RAG 基础设施\n\n"
            "## 1. 异构向量库统一层\n\n"
            "OmniLoom 通过 `create_vector_store(engine=...)` 统一封装 Qdrant、Milvus Lite、ChromaDB、"
            "LanceDB、FAISS、Redis 与 NumPy 七大引擎，支持统一标量预过滤与 Filtered-ANN 过滤坍塌防护。\n\n"
            "## 2. 六阶段知识治理与 16 种切片策略\n\n"
            "所有 PDF/Office/HTML 异构文件先收敛为同构 Markdown + content_list.json，再经由 "
            "`ir_rechunk` 或 `hybrid_modal` 完成结构感知切片与 8 项自动化门禁校验。\n",
            encoding="utf-8",
        )

        pipe_kwargs = {
            "workspace_dir": root / "workspace",
            "vector_engine": args.engine,
            "collection_name": "quickstart_demo",
            "env_file": args.env_file,
        }
        if not args.live:
            pipe_kwargs["embed_fn"] = offline_stub_embed
            pipe_kwargs["llm_fn"] = offline_stub_llm

        with OmniLoomPipeline(**pipe_kwargs) as pipe:
            res = pipe.ingest_file(sample_md, strategy="ir_rechunk", labels={"project": "omniloom"})
            print(
                f"[入库完成] 引擎={args.engine} | 治理状态={res.governance_status} | "
                f"切分策略={res.chunk_strategy} | 向量条数={res.indexed_vectors} | "
                f"门禁={'PASS' if res.validation_passed else 'WARN'}"
            )

            ans = pipe.ask(
                "OmniLoom 支持哪些向量库引擎？",
                top_k=3,
                filters={"project": "omniloom"},
                rerank=args.live,
            )
            print(f"\n[问答结果]\n{ans.answer}\n")
            print("[引用证据]")
            for idx, h in enumerate(ans.hits, start=1):
                print(f"  [{idx}] {h.source_name} | {h.section_path} | score={h.score:.4f}")


if __name__ == "__main__":
    main()
