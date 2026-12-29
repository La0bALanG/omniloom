"""OmniLoom 大模型 SDK 真机联调集成测试套件（标记 ``@pytest.mark.live``）。

说明：
- 默认运行普通单测时可通过 ``pytest -m "not live"`` 跳过；
- 运行真机联调：``pytest -v -m live tests/integration/test_models_live.py``；
- 环境变量文件探测顺序：
  1. 环境变量 ``OMNILOOM_LIVE_ENV_FILE`` 指定的路径；
  2. 测试服务器预置联调 ``.env`` 路径（仅用于 live 测试，绝不复制到仓库目录）；
  3. 当前工作目录 ``.env``。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from omniloom.config import OmniLoomConfig
from omniloom.errors import (
    ConnectionAPIError,
    ModelTimeoutError,
    OCRJobError,
    RateLimitError,
    ServerAPIError,
)
from omniloom.models import AsyncOmniModelClient, OmniModelClient, cosine_similarity

pytestmark = pytest.mark.live

_DEFAULT_LIVE_ENV_CANDIDATES = (
    Path.cwd() / ".env",
    Path(__file__).resolve().parents[2] / ".env",
)


def _resolve_live_env_file() -> Path:
    explicit = os.getenv("OMNILOOM_LIVE_ENV_FILE", "").strip()
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
    for cand in _DEFAULT_LIVE_ENV_CANDIDATES:
        if cand.is_file():
            return cand
    pytest.skip("未检测到可用的真机联调 .env 文件，跳过 live 集成测试。")


@pytest.fixture(scope="module")
def live_config() -> OmniLoomConfig:
    env_path = _resolve_live_env_file()
    return OmniLoomConfig.from_env(env_file=env_path, search_parents=False)


def _create_readable_test_image(path: Path, lines: list[str]) -> Path:
    """使用 Pillow 动态生成白底黑字高清测试图片，供 VLM 与 PaddleOCR 真机联调使用。"""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (960, 420), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # 画一个醒目的标题边框与多行大号清晰英数文本（避免依赖中文字体文件缺失）
    draw.rectangle([30, 30, 930, 390], outline=(20, 60, 140), width=5)

    font = None
    for font_path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(font_path).is_file():
            font = ImageFont.truetype(font_path, 44)
            break
    if font is None:
        font = ImageFont.load_default()

    y = 75
    for line in lines:
        draw.text((70, y), line, fill=(10, 10, 10), font=font)
        y += 85

    img.save(path, format="PNG")
    return path


def test_live_llm_chat(live_config: OmniLoomConfig) -> None:
    """真机联调 1：OpenAI 兼容主力 LLM 普通对话（DeepSeek）。"""
    with OmniModelClient(config=live_config) as client:
        resp = client.chat(
            messages=[{"role": "user", "content": "请用一句不超过 25 字的中文解释什么是 RAG。"}],
            temperature=0.0,
            max_tokens=128,
            enable_thinking=False,
            use_cache=False,
        )
        assert resp.content.strip()
        assert resp.prompt_tokens > 0
        assert resp.completion_tokens > 0
        assert resp.latency_ms > 0
        assert client.ledger.chat_calls == 1


def test_live_llm_stream_chat(live_config: OmniLoomConfig) -> None:
    """真机联调 2：OpenAI 兼容主力 LLM 流式对话与自动结账。"""
    with OmniModelClient(config=live_config) as client:
        pieces: list[str] = []
        with client.stream_chat(
            messages=[{"role": "user", "content": "请按 1、2、3 列出向量检索的三个核心优势，每条不超过 12 字。"}],
            temperature=0.0,
            max_tokens=160,
            enable_thinking=False,
        ) as stream:
            for chunk in stream:
                if chunk.content:
                    pieces.append(chunk.content)

        full_text = "".join(pieces).strip()
        assert full_text
        assert stream.outcome.completed is True
        assert stream.outcome.content.strip() == full_text
        assert stream.outcome.ttft_ms is not None and stream.outcome.ttft_ms >= 0.0
        assert client.ledger.stream_calls == 1


def test_live_deepseek_prefix_caching(live_config: OmniLoomConfig) -> None:
    """真机联调 3：DeepSeek Prompt Prefix Caching 前缀缓存命中观测。"""
    # 构造足够长的共享系统提示词（超过 DeepSeek 64-token 最小缓存分块阈值）
    long_context = "\n".join(
        f"制度条款 {i:02d}：星辰智造企业研发中心在执行 RAG 检索增强生成与智能体工程部署时，"
        f"所有核心业务指标均需通过自动化质量门禁检验，编号 RULE-2026-{i:03d} 对应的标准阈值为 {90 + (i % 10)}%。"
        for i in range(1, 35)
    )
    with OmniModelClient(config=live_config) as client:
        r1 = client.llm_cached_chat(
            system_prompt=long_context,
            user_prompt="条款 05 对应的编号和标准阈值是多少？只回答编号和百分比。",
            max_tokens=64,
        )
        r2 = client.llm_cached_chat(
            system_prompt=long_context,
            user_prompt="条款 12 对应的编号和标准阈值是多少？只回答编号和百分比。",
            max_tokens=64,
        )
        assert r1["content"].strip() and "RULE-2026-005" in r1["content"]
        assert r2["content"].strip() and "RULE-2026-012" in r2["content"]
        assert r1["prompt_tokens"] > 500
        assert r2["prompt_tokens"] > 500
        # 第二次请求通常命中前缀缓存；校验字段类型与合法范围，若命中则命中率 > 0
        assert r2["cache_hit_tokens"] >= 0
        assert r2["cache_hit_tokens"] + r2["cache_miss_tokens"] >= r2["prompt_tokens"]


def test_live_vlm_read_image(live_config: OmniLoomConfig, tmp_path: Path) -> None:
    """真机联调 4：OpenAI 兼容多模态 VLM 读图能力（deepseek-flash）。"""
    img_path = _create_readable_test_image(
        tmp_path / "vlm_test.png",
        [
            "OMNILOOM SDK 2026",
            "ERROR CODE: ERR-4092",
            "STATUS: HEALTHY 99.8%",
        ],
    )
    with OmniModelClient(config=live_config) as client:
        resp = client.chat_with_image(
            prompt="请直接提取图片中显示的项目名称和错误码（原样输出英文和数字即可）。",
            image=img_path,
            temperature=0.0,
            max_tokens=128,
            enable_thinking=False,
        )
        upper = resp.content.upper()
        assert "OMNILOOM" in upper or "ERR-4092" in upper or "4092" in upper
        assert client.ledger.vlm_calls == 1


def test_live_siliconflow_embedding_mrl_512d(live_config: OmniLoomConfig) -> None:
    """真机联调 5：硅基流动 Qwen3-Embedding-8B（含 MRL 512 维降维、指令前缀与语义相似度校验）。"""
    texts = [
        "NT-X800-Pro 冷却液温度传感器报错 ERR-4092 的排查步骤",
        "设备出现 ERR-4092 冷却液温度传感器断路故障时应立即停机检修 J4 线束",
        "公司食堂本周三午餐菜单包含红烧牛肉面和清炒时蔬",
    ]
    with OmniModelClient(config=live_config) as client:
        vecs = client.embed_texts(
            texts,
            batch_size=8,
            dimensions=512,
            normalize=True,
            instruction="为工业设备故障检索生成语义向量",
        )
        assert vecs.shape == (3, 512)
        assert vecs.dtype == np.float32
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)

        sims = cosine_similarity(vecs[0], vecs[1:])
        # 同主题故障排查文本相似度必须显著高于食堂菜单文本
        assert float(sims[0]) > float(sims[1]) + 0.1
        assert client.ledger.embedding_calls >= 1


def test_live_siliconflow_rerank(live_config: OmniLoomConfig) -> None:
    """真机联调 6：硅基流动 Qwen3-Reranker-8B 交叉精排。"""
    docs = [
        "员工国内出差乘坐高铁二等座按票面金额实报实销。",
        "NT-X800-Pro 出现 ERR-4092 表示冷却液温度传感器断路，需立即停机检查 J4 线束连接器。",
        "星辰智造 2025 年华东大区季度营收同比增长 28%。",
    ]
    with OmniModelClient(config=live_config) as client:
        ranked = client.rerank(
            query="设备报错 ERR-4092 怎么处理？",
            documents=docs,
            top_n=2,
            return_documents=True,
        )
        assert len(ranked) == 2
        assert ranked[0].index == 1
        assert ranked[0].score > ranked[1].score
        assert "J4" in ranked[0].document
        assert client.ledger.rerank_calls == 1


def test_live_paddle_ocr_async(live_config: OmniLoomConfig, tmp_path: Path) -> None:
    """真机联调 7：百度 PaddleOCR 官方异步解析（支持自动降级，遇外部网关临时波动优雅提示）。"""
    img_path = _create_readable_test_image(
        tmp_path / "ocr_test.png",
        [
            "OMNILOOM OCR REPORT",
            "MODEL: PADDLE-OCR-API",
            "TOTAL SCORE: 98.5",
        ],
    )
    out_dir = tmp_path / "ocr_md"
    with OmniModelClient(config=live_config) as client:
        try:
            res = client.parse_with_paddle_ocr(
                img_path,
                output_dir=out_dir,
                poll_interval_s=3.0,
                pending_fallback_s=20.0,
                max_wait_s=90.0,
            )
        except (OCRJobError, ModelTimeoutError, ConnectionAPIError, ServerAPIError, RateLimitError) as exc:
            pytest.xfail(f"外部百度 PaddleOCR 公网服务当前偶发波动或队列拥堵：{exc}")

        assert res.job_id
        assert len(res.pages) >= 1
        assert res.full_markdown.strip()
        assert (out_dir / "page_0.md").is_file()
        assert client.ledger.ocr_jobs == 1


@pytest.mark.asyncio
async def test_live_async_client_chat_and_embed(live_config: OmniLoomConfig) -> None:
    """真机联调 8：AsyncOmniModelClient 异步对话与异步硅基流动 Embedding。"""
    async with AsyncOmniModelClient(config=live_config) as aclient:
        resp = await aclient.achat(
            [{"role": "user", "content": "只回复两个字母：OK"}],
            temperature=0.0,
            max_tokens=16,
            enable_thinking=False,
            use_cache=False,
        )
        assert "OK" in resp.content.upper()

        vecs = await aclient.aembed_texts(["异步检索测试"], dimensions=256)
        assert vecs.shape == (1, 256)
        assert aclient.ledger.chat_calls == 1
        assert aclient.ledger.embedding_calls == 1
