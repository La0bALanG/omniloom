"""OmniLoom 大模型 SDK 全面离线单元测试套件（零 API 密钥、0 真实 sleep、全陷阱覆盖）。

覆盖范围：
1. 可注入时钟 FakeClock 与高精度 Decimal 定价（含 Prefix Caching 折价）；
2. HTTP 429 + Retry-After 重试、401/400 不可重试即时失败、RetryBudget 重试风暴熔断；
3. bytes 级增量 SSE 跨包 UTF-8 中文拆包解码、流式两阶段建连重试、提前 break 自动结账与断流结账；
4. RPM/TPM 双令牌桶（TPM 负余额不钳零、成功多退少补校正、失败自动全额退回）；
5. 三态熔断器（50 并发线程 HALF_OPEN 单探针互斥防惊群、探针恢复/重跳、400 不触发熔断）；
6. 多端点故障转移池 EndpointPool（主备切换、全挂保留错误栈、400/预算超限不盲目 failover）；
7. 并发批量执行器 BatchExecutor（contextvars 跨线程传播作用域账本、保序、不吞异常）；
8. 成本预算保险丝 BudgetGuard、原子磁盘缓存 DiskResponseCache（命中/TTL/自愈）、SecretStr 脱敏日志；
9. 缺 .env 中文引导 ConfigurationError、外部共享 transport 不被 with 误关闭；
10. 硅基流动（MRL/指令前缀/乱序 index 纠正/L2 归一化/Rerank/VL image_tokens=0 熔断）；
11. 百度 PaddleOCR（本地文件+URL/队列满 10010 降级/长排队 pending 降级/failed 抛 OCRJobError）；
12. 多轮对话 Conversation（滑窗截断/空回复防御/流式回写/JSON 持久化）；
13. 异步客户端 AsyncOmniModelClient（achat/astream_chat/achat_with_image/aembed_texts/arerank/abatch_chat）；
14. 独立命令行 omniloom-llm（init-env 防覆盖/doctor 全脱敏/chat/embed/rerank）。
"""

from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path

import numpy as np
import pytest

from omniloom.config import EndpointConfig, OmniLoomConfig, SecretStr
from omniloom.contracts import ModelClientProtocol
from omniloom.errors import (
    AllEndpointsFailedError,
    AuthenticationError,
    BudgetExceededError,
    CircuitOpenError,
    ConfigurationError,
    InvalidRequestError,
    ModelAPIError,
    OCRJobError,
    RateLimitError,
    ServerAPIError,
)
from omniloom.models import (
    AsyncOmniModelClient,
    BatchExecutor,
    BudgetGuard,
    CircuitBreaker,
    CircuitState,
    Conversation,
    DiskResponseCache,
    DualTokenBucketRateLimiter,
    EndpointPool,
    FakeClock,
    IncrementalSSEParser,
    MockOpenAIServer,
    MockRule,
    ModelPrice,
    OmniModelClient,
    PricingRegistry,
    RedactingLogger,
    RetryBudget,
    RetryPolicy,
    SyncHTTPTransport,
    UsageLedger,
    ledger_scope,
    redact_secrets,
)
from omniloom.models.cli import main as cli_main

# 1x1 合法 PNG 最小像素字节（供离线的 VLM / VL Embedding / OCR 测试使用）
TINY_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?"
    b"\x00\x05\xfe\x02\xfeA\x89\x94\x03\x00\x00\x00\x00IEND\xaeB`\x82"
)


@pytest.fixture
def mock_server():
    with MockOpenAIServer() as srv:
        yield srv


def _make_cfg(
    srv: MockOpenAIServer,
    *,
    llm_model: str = "deepseek-v4-pro",
    vlm_model: str = "deepseek-flash",
    max_retries: int = 3,
    rpm_limit: int = 0,
    tpm_limit: int = 0,
    budget_limit_usd: float | None = None,
    cache_dir: str | None = None,
    fallbacks: list[EndpointConfig] | None = None,
) -> OmniLoomConfig:
    return OmniLoomConfig(
        llm_api_key=SecretStr("sk-test-llm-secret-998877"),
        llm_base_url=srv.base_url,
        llm_model=llm_model,
        llm_fallbacks=fallbacks or [],
        vlm_api_key=SecretStr("sk-test-vlm-secret-665544"),
        vlm_base_url=srv.base_url,
        vlm_model=vlm_model,
        siliconflow_api_key=SecretStr("sk-test-sf-secret-332211"),
        siliconflow_base_url=srv.base_url,
        embedding_model="Qwen/Qwen3-Embedding-8B",
        reranker_model="Qwen/Qwen3-Reranker-8B",
        paddle_ocr_token=SecretStr("paddle-test-token-123456"),
        paddle_ocr_job_url=srv.ocr_job_url,
        paddle_ocr_vl_model="PaddleOCR-VL-1.8",
        paddle_structure_model="PP-StructureV3",
        timeout=10.0,
        connect_timeout=5.0,
        max_retries=max_retries,
        retry_base_delay=0.5,
        retry_max_delay=4.0,
        rpm_limit=rpm_limit,
        tpm_limit=tpm_limit,
        budget_limit_usd=budget_limit_usd,
        cache_dir=cache_dir,
    )


# ==================== 1. 协议契约、定价与缺失 .env 引导 ====================


def test_protocol_conformance_and_pricing_precision(mock_server: MockOpenAIServer) -> None:
    cfg = _make_cfg(mock_server)
    with OmniModelClient(config=cfg, clock=FakeClock()) as client:
        assert isinstance(client, ModelClientProtocol)

    reg = PricingRegistry()
    # 验证 Prefix Caching 命中折价精确计算（deepseek-v4-pro: miss 0.28, hit 0.07, out 1.12 / 1M）
    cost_no_cache = reg.estimate_cost("deepseek-v4-pro", prompt_tokens=1_000_000, completion_tokens=0, cache_hit_tokens=0)
    cost_full_cache = reg.estimate_cost(
        "deepseek-v4-pro", prompt_tokens=1_000_000, completion_tokens=0, cache_hit_tokens=1_000_000
    )
    assert math.isclose(cost_no_cache, 0.28, rel_tol=1e-6)
    assert math.isclose(cost_full_cache, 0.07, rel_tol=1e-6)

    # 动态注册自定义模型单价
    reg.register("my-custom-llm", ModelPrice(input_per_1m=1.0, output_per_1m=2.0, cached_input_per_1m=0.5))
    custom_cost = reg.estimate_cost("org/my-custom-llm-v2", prompt_tokens=500_000, completion_tokens=250_000, cache_hit_tokens=200_000)
    # 300k * 1.0 + 200k * 0.5 + 250k * 2.0 = 0.3 + 0.1 + 0.5 = 0.9
    assert math.isclose(custom_cost, 0.9, rel_tol=1e-6)


def test_missing_env_raises_configuration_error_with_chinese_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "OMNILOOM_LLM_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "OMNILOOM_VLM_API_KEY",
        "SILICONFLOW_API_KEY",
        "OMNILOOM_SILICONFLOW_API_KEY",
        "PADDLE_OCR_TOKEN",
        "OMNILOOM_PADDLE_OCR_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.chdir(tmp_path)
    cfg = OmniLoomConfig.from_env(search_parents=False)
    with OmniModelClient(config=cfg) as client:
        with pytest.raises(ConfigurationError) as exc_llm:
            client.chat([{"role": "user", "content": "hi"}])
        assert "omniloom-llm init-env" in str(exc_llm.value)
        assert "OMNILOOM_LLM_API_KEY" in str(exc_llm.value)

        with pytest.raises(ConfigurationError) as exc_sf:
            client.embed_texts(["hello"])
        assert "SILICONFLOW_API_KEY" in str(exc_sf.value)

        with pytest.raises(ConfigurationError) as exc_ocr:
            client.parse_with_paddle_ocr("https://example.com/a.pdf")
        assert "PADDLE_OCR_TOKEN" in str(exc_ocr.value)


# ==================== 2. 智能重试、Retry-After、401 即时失败、重试预算 ====================


def test_retry_429_respects_retry_after_with_zero_real_sleep(mock_server: MockOpenAIServer) -> None:
    clock = FakeClock()
    mock_server.enqueue_rules(
        MockRule(path_contains="/chat/completions", status_code=429, retry_after="4.5"),
        MockRule(path_contains="/chat/completions", status_code=200, content="限流重试后成功"),
    )
    cfg = _make_cfg(mock_server, max_retries=3)
    with OmniModelClient(config=cfg, clock=clock) as client:
        resp = client.chat([{"role": "user", "content": "测试限流"}])

    assert resp.content == "限流重试后成功"
    # 虚拟时钟严格记录了服务端要求的 4.5s Retry-After，且没有消耗真实墙钟时间
    assert clock.sleep_calls == [4.5]
    assert len(mock_server.recorded_requests) == 2

    # 关闭重试时，429 直接抛 RateLimitError 并精准透传 retry_after
    mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=429, retry_after="2.5"))
    cfg_no_retry = _make_cfg(mock_server, max_retries=0)
    with OmniModelClient(config=cfg_no_retry, clock=clock) as client_nr:
        with pytest.raises(RateLimitError) as exc_rl:
            client_nr.chat([{"role": "user", "content": "直抛 429"}])
        assert exc_rl.value.retry_after == 2.5


def test_non_retryable_401_and_400_fail_immediately(mock_server: MockOpenAIServer) -> None:
    clock = FakeClock()
    mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=401))
    cfg = _make_cfg(mock_server, max_retries=3)
    with OmniModelClient(config=cfg, clock=clock) as client:
        with pytest.raises(AuthenticationError) as exc_info:
            client.chat([{"role": "user", "content": "bad key"}])
        assert exc_info.value.retryable is False
        assert clock.sleep_calls == []
        assert len(mock_server.recorded_requests) == 1

        mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=400))
        with pytest.raises(InvalidRequestError) as exc_400:
            client.chat([{"role": "user", "content": "bad param"}])
        assert exc_400.value.retryable is False
        assert clock.sleep_calls == []
        assert len(mock_server.recorded_requests) == 2


def test_retry_budget_stops_retry_storm() -> None:
    clock = FakeClock()
    budget = RetryBudget(max_retry_ratio=0.25, min_requests=4, window_size=20)
    policy = RetryPolicy(max_retries=5, base_delay=1.0, jitter=False, budget=budget, clock=clock)

    # 先注入 4 次正常请求使样本达到窗口基线
    for _ in range(4):
        assert policy.execute(lambda: "ok") == "ok"

    # 此时重试比例上限 25%：持续 500 故障时最多只放行少量重试即触发预算熔断
    attempts = 0

    def always_500() -> str:
        nonlocal attempts
        attempts += 1
        raise ServerAPIError("上游雪崩", status_code=503)

    with pytest.raises(ServerAPIError):
        policy.execute(always_500)

    # 若无重试预算会跑 1 + 5 = 6 次；有 25% 预算后被提前拦截，远小于 6 次
    assert attempts < 6
    assert budget.snapshot()["total_denied"] >= 1


# ==================== 3. SSE bytes 级 UTF-8 拆包、两阶段流式重试与提前 break 结账 ====================


def test_sse_parser_handles_arbitrary_utf8_byte_splits() -> None:
    raw_text = (
        'data: {"choices":[{"delta":{"content":"你好，星辰智造🚀"}}]}\n\n'
        ": keep-alive heartbeat\n\n"
        'event: custom\r\ndata: 第一行\r\ndata: 第二行\r\n\r\n'
        "data: [DONE]\n\n"
    )
    raw_bytes = raw_text.encode("utf-8")
    # 极端测试：每次只喂 1 个字节（所有 3 字节汉字与 4 字节 emoji 全被切碎）
    parser = IncrementalSSEParser()
    events = []
    for i in range(len(raw_bytes)):
        events.extend(parser.feed(raw_bytes[i : i + 1]))
    events.extend(parser.finish())

    assert len(events) == 3
    assert json.loads(events[0].data)["choices"][0]["delta"]["content"] == "你好，星辰智造🚀"
    assert events[1].event == "custom"
    assert events[1].data == "第一行\n第二行"
    assert events[2].data == "[DONE]"


def test_stream_two_stage_retry_utf8_split_and_early_break_settlement(mock_server: MockOpenAIServer) -> None:
    clock = FakeClock()
    # 1) 测试阶段一 503 建连重试 + 2 字节极端 UTF-8 拆包完整无损还原
    chinese_reply = "检索增强生成系统在高并发下依然保持中文零乱码稳定输出！"
    mock_server.enqueue_rules(
        MockRule(path_contains="/chat/completions", status_code=503),
        MockRule(
            path_contains="/chat/completions",
            status_code=200,
            content=chinese_reply,
            sse_byte_split=2,
            prompt_tokens=100,
            completion_tokens=40,
        ),
    )
    cfg = _make_cfg(mock_server, max_retries=2, tpm_limit=1000)
    with OmniModelClient(config=cfg, clock=clock) as client:
        chunks = []
        with client.stream_chat([{"role": "user", "content": "请回答"}], max_tokens=200) as stream:
            for ch in stream:
                chunks.append(ch.content)
        assert "".join(chunks) == chinese_reply
        assert stream.outcome.completed is True
        assert stream.outcome.prompt_tokens == 100
        assert stream.outcome.completion_tokens == 40
        assert client.ledger.stream_calls == 1
        assert len(clock.sleep_calls) == 1  # 建连阶段成功触发了 1 次退避重试

        # 2) 测试流式提前 break 仍自动结账并校正 TPM 预扣（绝不少算账单或漏还配额！）
        mock_server.enqueue_rule(
            MockRule(
                path_contains="/chat/completions",
                status_code=200,
                content="第一段内容，第二段内容，第三段内容，第四段内容，第五段内容。",
                include_stream_usage=True,
            )
        )
        tpm_before = client.rate_limiter.tpm_available
        assert tpm_before is not None

        received = []
        with client.stream_chat([{"role": "user", "content": "长文本测试"}], max_tokens=300) as stream2:
            for ch in stream2:
                if ch.content:
                    received.append(ch.content)
                    break  # 收到第一片后立刻提前退出！

        assert len(received) == 1
        assert stream2.outcome.cancelled is True
        assert stream2.outcome.usage_estimated is True
        assert stream2.outcome.completion_tokens > 0
        assert stream2.outcome.cost_usd > 0
        assert client.ledger.stream_calls == 2
        # 预扣了 ~310 tokens，实际提前 break 只消耗很少 tokens，校正后余额应远高于 (tpm_before - 300)
        tpm_after = client.rate_limiter.tpm_available
        assert tpm_after is not None and tpm_after > (tpm_before - 100)


# ==================== 4. 双令牌桶防坑（TPM 负余额不钳零 + 失败自动退回） ====================


def test_dual_token_bucket_allows_negative_balance_and_refunds_on_failure() -> None:
    clock = FakeClock()
    limiter = DualTokenBucketRateLimiter(rpm_limit=60, tpm_limit=600, clock=clock)  # 每秒补 10 TPM

    # 1) 预扣 200，但实际消耗 800 -> 余额必须为 -200（绝不钳到 0！）
    with limiter.reserve(200) as res:
        assert math.isclose(limiter.tpm_available or 0.0, 400.0, abs_tol=1e-6)
        res.reconcile(800)
    assert (limiter.tpm_available or 0.0) < 0.0
    assert math.isclose(limiter.tpm_available or 0.0, -200.0, abs_tol=1e-6)

    # 下一次请求需要 100 TPM：必须从 -200 补到 100（补 300，每秒 10 -> 精准等待 30.0s！）
    with limiter.reserve(100) as res2:
        res2.reconcile(100)
    assert any(math.isclose(s, 30.0, abs_tol=1e-6) for s in clock.sleep_calls)

    # 2) 请求抛异常离开 with 块：预扣 TPM 必须自动全额退回，绝不泄露配额！
    clock.advance(60.0)  # 补满桶回到 600
    assert math.isclose(limiter.tpm_available or 0.0, 600.0, abs_tol=1e-6)
    with pytest.raises(RuntimeError):
        with limiter.reserve(450):
            assert math.isclose(limiter.tpm_available or 0.0, 150.0, abs_tol=1e-6)
            raise RuntimeError("模拟网络请求中途失败")
    # 退出后 450 TPM 全额退回，桶回到 600
    assert math.isclose(limiter.tpm_available or 0.0, 600.0, abs_tol=1e-6)


# ==================== 5. 三态熔断器半开单探针互斥防 50 线程惊群 ====================


def test_circuit_breaker_half_open_single_probe_prevents_thundering_herd() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, success_threshold=1, clock=clock, name="svc")

    # 400 客户端错误不应触发熔断
    for _ in range(5):
        with pytest.raises(InvalidRequestError):
            breaker.call(lambda: (_ for _ in ()).throw(InvalidRequestError("bad req")))
    assert breaker.state == CircuitState.CLOSED

    # 连续 2 次 500 上游故障 -> 跳闸 OPEN
    for _ in range(2):
        with pytest.raises(ServerAPIError):
            breaker.call(lambda: (_ for _ in ()).throw(ServerAPIError("upstream 500")))
    assert breaker.state == CircuitState.OPEN

    # 冷却期内快速失败
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "should-not-run")

    # 虚拟时间越过冷却期，50 个并发线程同时冲向 HALF_OPEN！
    clock.advance(10.5)
    barrier = threading.Barrier(50)
    probe_entered = threading.Event()
    all_others_rejected = threading.Event()
    release_probe = threading.Event()
    entered_count = 0
    rejected_count = 0
    count_lock = threading.Lock()

    def _worker() -> None:
        nonlocal entered_count, rejected_count
        barrier.wait()
        try:
            def _probe() -> str:
                nonlocal entered_count
                with count_lock:
                    entered_count += 1
                probe_entered.set()
                release_probe.wait(timeout=3.0)
                return "recovered"

            breaker.call(_probe)
        except CircuitOpenError:
            with count_lock:
                rejected_count += 1
                if rejected_count == 49:
                    all_others_rejected.set()

    threads = [threading.Thread(target=_worker) for _ in range(50)]
    for t in threads:
        t.start()

    assert probe_entered.wait(timeout=3.0)
    # 严格等待其余 49 个并发线程全部被 HALF_OPEN 互斥拒绝后，再放行单探针完成并切回 CLOSED
    assert all_others_rejected.wait(timeout=3.0)
    release_probe.set()
    for t in threads:
        t.join(timeout=5.0)

    # 严格校验：恰好只有 1 个探针进入上游，其余 49 个全部被挡在门外防惊群！
    assert entered_count == 1
    assert rejected_count == 49
    assert breaker.state == CircuitState.CLOSED


# ==================== 6. 多端点故障转移池 & 并发批量(contextvars 传播) ====================


def test_endpoint_pool_failover_and_all_failed_error() -> None:
    clock = FakeClock()
    with MockOpenAIServer() as srv_primary, MockOpenAIServer() as srv_backup:
        srv_primary.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=500))
        srv_backup.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=200, content="备用节点接管成功"))

        cfg = _make_cfg(
            srv_primary,
            max_retries=0,  # 关闭单点重试，直测多端点切换
            fallbacks=[
                EndpointConfig(
                    name="backup-1",
                    base_url=srv_backup.base_url,
                    api_key=SecretStr("sk-backup-1111"),
                    model="deepseek-v4-pro",
                )
            ],
        )
        with OmniModelClient(config=cfg, clock=clock) as client:
            resp = client.chat([{"role": "user", "content": "测试主备切换"}])
            assert resp.content == "备用节点接管成功"

            # 全部节点均 500 -> 抛出 AllEndpointsFailedError 并保留 2 条异常轨迹
            srv_primary.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=502))
            srv_backup.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=503))
            with pytest.raises(AllEndpointsFailedError) as exc_all:
                client.chat([{"role": "user", "content": "全节点故障"}])
            assert len(exc_all.value.errors) == 2

            # 400 参数非法不盲目 failover 到备用节点
            srv_primary.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=400))
            with pytest.raises(InvalidRequestError):
                client.chat([{"role": "user", "content": "非法请求"}])

    # 验证 EndpointPool round_robin 轮询分发策略与健康快照
    ep1 = EndpointConfig(name="ep1", base_url="http://ep1/v1", api_key=SecretStr("sk-111111111"), model="m1")
    ep2 = EndpointConfig(name="ep2", base_url="http://ep2/v1", api_key=SecretStr("sk-222222222"), model="m2")
    pool = EndpointPool([ep1, ep2], strategy="round_robin", clock=clock)
    hit_names = [pool.execute(lambda ep: ep.name)[0] for _ in range(4)]
    assert hit_names == ["ep1", "ep2", "ep1", "ep2"]
    snap = pool.health_snapshot()
    assert len(snap) == 2 and all(item["healthy"] for item in snap)


def test_batch_executor_preserves_order_errors_and_contextvars_ledger(mock_server: MockOpenAIServer) -> None:
    clock = FakeClock()
    mock_server.enqueue_rules(
        MockRule(path_contains="/chat/completions", status_code=200, content="ok-0"),
        MockRule(path_contains="/chat/completions", status_code=400),  # 不可重试错误，模拟部分失败
        MockRule(path_contains="/chat/completions", status_code=200, content="ok-2"),
    )
    cfg = _make_cfg(mock_server, max_retries=0)
    with OmniModelClient(config=cfg, clock=clock) as client:
        batch_inputs = [
            [{"role": "user", "content": "q0"}],
            [{"role": "user", "content": "q1"}],
            [{"role": "user", "content": "q2"}],
        ]
        # 关键测试：在主线程开启 ledger_scope，并发线程池内所有成功调用必须自动归集到 scoped 账本！
        custom_ledger = UsageLedger(clock=clock)
        with ledger_scope(custom_ledger) as scoped:
            results = client.batch_chat(batch_inputs, max_workers=3, raise_on_error=False)

        assert len(results) == 3
        assert [r.index for r in results] == [0, 1, 2]
        ok_items = [r for r in results if r.ok]
        fail_items = [r for r in results if not r.ok]
        assert len(ok_items) == 2
        assert len(fail_items) == 1
        assert isinstance(fail_items[0].error, InvalidRequestError)
        # contextvars 跨线程传播生效：作用域账本准确记下了 2 次成功对话，绝不是 0！
        assert scoped.chat_calls == 2
        assert scoped.prompt_tokens > 0

        # 验证 BatchExecutor raise_on_error=True 不会吞异常
        ex = BatchExecutor(max_workers=2, clock=clock)
        with pytest.raises(ModelAPIError):
            ex.map(lambda x: 1 / x, [1, 0, 2], raise_on_error=True)


# ==================== 7. 成本保险丝、原子磁盘缓存、日志脱敏与共享连接池 ====================


def test_budget_guard_and_atomic_disk_cache_and_ttl(mock_server: MockOpenAIServer, tmp_path: Path) -> None:
    clock = FakeClock()
    cache_dir = tmp_path / "resp_cache"
    cfg = _make_cfg(mock_server, cache_dir=str(cache_dir), budget_limit_usd=0.001)
    mock_server.enqueue_rule(
        MockRule(path_contains="/chat/completions", status_code=200, content="缓存测试正文", prompt_tokens=100, completion_tokens=50)
    )

    with OmniModelClient(config=cfg, clock=clock) as client:
        r1 = client.chat([{"role": "user", "content": "相同提问"}], temperature=0.0)
        assert r1.cached is False
        assert len(mock_server.recorded_requests) == 1

        # 第二次同参数调用必须直接命中磁盘缓存，不发 HTTP 请求且费用为 0
        r2 = client.chat([{"role": "user", "content": "相同提问"}], temperature=0.0)
        assert r2.cached is True
        assert r2.content == "缓存测试正文"
        assert r2.cost_usd == 0.0
        assert len(mock_server.recorded_requests) == 1
        assert client.ledger.cache_hits == 1
        # 确保原子写入后无临时 .tmp 文件残留
        assert list(cache_dir.rglob("*.tmp")) == []

        # 推进虚拟时钟超过 TTL（默认 3600s），缓存自动失效并重新请求上游
        clock.advance(4000.0)
        mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", status_code=200, content="过期后新响应"))
        r3 = client.chat([{"role": "user", "content": "相同提问"}], temperature=0.0)
        assert r3.cached is False
        assert r3.content == "过期后新响应"
        assert len(mock_server.recorded_requests) == 2

    # 测试损坏缓存文件自愈能力
    cache = DiskResponseCache(cache_dir, ttl_seconds=60.0, clock=clock)
    fp = cache.set("corrupt_key", {"ok": True})
    fp.write_text("{broken json!!!", encoding="utf-8")
    assert cache.get("corrupt_key") is None
    assert not fp.exists()

    # 测试预算保险丝熔断
    guard = BudgetGuard(limit_usd=0.01)
    guard.check_budget()
    guard.record_spend(0.015)
    with pytest.raises(BudgetExceededError) as exc_b:
        guard.check_budget()
    assert exc_b.value.spent_usd >= 0.015


def test_secret_str_and_redacting_logger_zero_leak() -> None:
    raw_secret = "sk-super-secret-live-9876543210"
    sec = SecretStr(raw_secret)
    assert raw_secret not in str(sec)
    assert raw_secret not in repr(sec)

    records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    py_logger = logging.getLogger("omniloom.test.redaction")
    py_logger.setLevel(logging.DEBUG)
    py_logger.handlers.clear()
    py_logger.filters.clear()
    py_logger.addHandler(_ListHandler())

    rlog = RedactingLogger("omniloom.test.redaction", logger=py_logger, secrets=[sec])
    rlog.info("请求鉴权头 Authorization: Bearer %s | api_key=%s", raw_secret, "sk-another-key-abcdef1234")
    rlog.warning(f"直接拼接密钥 {raw_secret}")

    assert len(records) == 2
    for line in records:
        assert raw_secret not in line
        assert "sk-another-key-abcdef1234" not in line
    assert "sk-leak-99999999" not in redact_secrets("token=sk-leak-99999999")


def test_shared_transport_not_closed_by_client_context_manager(mock_server: MockOpenAIServer) -> None:
    shared = SyncHTTPTransport(clock=FakeClock())
    cfg = _make_cfg(mock_server)
    with OmniModelClient(config=cfg, transport=shared, clock=FakeClock()) as client1:
        r1 = client1.chat([{"role": "user", "content": "client1"}])
        assert r1.content
    # 退出 client1 的 with 块后，外部注入的 shared 连接池绝不能被误关！
    assert shared.is_closed is False
    with OmniModelClient(config=cfg, transport=shared, clock=FakeClock()) as client2:
        r2 = client2.chat([{"role": "user", "content": "client2"}])
        assert r2.content
    shared.close()
    assert shared.is_closed is True


# ==================== 8. 硅基流动（MRL / 保序 / L2 归一化 / Rerank / VL 熔断） ====================


def test_siliconflow_embedding_rerank_and_vl_image_tokens_guard(mock_server: MockOpenAIServer, tmp_path: Path) -> None:
    cfg = _make_cfg(mock_server)
    clock = FakeClock()
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(TINY_PNG_BYTES)

    with OmniModelClient(config=cfg, clock=clock) as client:
        # 1) 测试分批 + MRL 32D + 指令前缀 + 服务端故意乱序 index 仍严格保序 + float64 L2 归一化
        mock_server.enqueue_rule(MockRule(path_contains="/embeddings", shuffle_embedding_indices=True))
        texts = ["文档甲", "文档乙", "文档丙"]
        vecs = client.embed_texts(texts, batch_size=3, dimensions=32, normalize=True, instruction="为检索生成向量")
        assert vecs.shape == (3, 32)
        assert vecs.dtype == np.float32
        # 每行 L2 范数均严格等于 1.0
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)
        # 验证发送给服务端的 input 已正确附带指令前缀与 dimensions
        last_emb_req = [r for r in mock_server.recorded_requests if r.path.endswith("/embeddings")][-1]
        assert last_emb_req.json_body is not None
        assert last_emb_req.json_body["dimensions"] == 32
        assert last_emb_req.json_body["input"][0].startswith("Instruct: 为检索生成向量\nQuery:")

        # 2) 验证乱序返回被客户端精准纠偏：与正常顺序返回应逐行完全一致
        vecs_normal = client.embed_texts(texts, batch_size=3, dimensions=32, normalize=True, instruction="为检索生成向量")
        assert np.allclose(vecs, vecs_normal, atol=1e-6)

        # 3) 文本 Rerank 测试（支持属性访问与字典下标双风格）
        ranked = client.rerank(
            query="冷却液传感器故障",
            documents=["差旅报销标准", "冷却液传感器故障需停机检查 J4 线束", "年度营收增长报告"],
            top_n=2,
        )
        assert len(ranked) == 2
        assert ranked[0].index == 1
        assert ranked[0]["index"] == 1
        assert ranked[0].score >= ranked[1].score
        assert "J4" in ranked[0].document

        # 4) VL 多模态图像嵌入与视觉精排：正常 image_tokens > 0 成功
        mock_server.enqueue_rule(MockRule(path_contains="/embeddings", image_tokens=288))
        img_vecs, img_toks = client.embed_images([img_path, TINY_PNG_BYTES], dimensions=32, batch_size=2)
        assert img_vecs.shape == (2, 32)
        assert img_toks == [288]
        assert client.ledger.image_tokens == 288

        mock_server.enqueue_rule(MockRule(path_contains="/rerank", image_tokens=312))
        vl_ranked = client.rerank_images("找出图表中的最大值", [img_path, TINY_PNG_BYTES], top_n=2)
        assert len(vl_ranked) == 2
        assert client.ledger.image_tokens == 288 + 312

        # 5) 关键熔断校验：服务端若返回 image_tokens=0，立刻阻断伪多模态退化！
        mock_server.enqueue_rule(MockRule(path_contains="/embeddings", image_tokens=0))
        with pytest.raises(InvalidRequestError) as exc_vl_emb:
            client.embed_images([img_path], verify_image_tokens=True)
        assert exc_vl_emb.value.code == "zero_image_tokens"

        mock_server.enqueue_rule(MockRule(path_contains="/rerank", image_tokens=0))
        with pytest.raises(InvalidRequestError) as exc_vl_rrk:
            client.rerank_images("查图", [img_path], verify_image_tokens=True)
        assert exc_vl_rrk.value.code == "zero_image_tokens"


# ==================== 9. 百度 PaddleOCR（本地/URL + 队列满降级 + 长排队降级 + 失败抛错） ====================


def test_paddle_ocr_normal_queue_full_and_pending_fallback(mock_server: MockOpenAIServer, tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = _make_cfg(mock_server)
    sample_pdf = tmp_path / "demo.pdf"
    sample_pdf.write_bytes(b"%PDF-1.4\n%mock pdf content\n")
    out_dir = tmp_path / "ocr_pages"

    with OmniModelClient(config=cfg, clock=clock) as client:
        # 1) 本地文件正常异步提交 + 轮询 + JSONL 解析 + 落盘逐页 MD
        mock_server.enqueue_rule(
            MockRule(
                path_contains="/api/v2/ocr/jobs",
                ocr_poll_states=["pending", "done"],
                ocr_markdown_pages=["# 第一页标题\n正文一", "# 第二页标题\n正文二"],
            )
        )
        res = client.parse_with_paddle_ocr(sample_pdf, output_dir=out_dir, poll_interval_s=2.0)
        assert res.model == "PaddleOCR-VL-1.8"
        assert res.fallback_triggered is False
        assert len(res.pages) == 2
        assert "第一页标题" in res.full_markdown and "第二页标题" in res.full_markdown
        assert (out_dir / "page_0.md").is_file() and (out_dir / "page_1.md").is_file()
        # 向下兼容字典风格访问
        assert res["page_count"] == 2

        # 2) 主模型队列满（连续两次 HTTP 400 + code=10010）-> 自动降级 PP-StructureV3
        mock_server.enqueue_rules(
            MockRule(path_contains="/api/v2/ocr/jobs", status_code=400, raw_text_body='{"code":10010,"msg":"queue full"}'),
            MockRule(path_contains="/api/v2/ocr/jobs", status_code=400, raw_text_body='{"code":10010,"msg":"queue full"}'),
            MockRule(path_contains="/api/v2/ocr/jobs", ocr_poll_states=["done"], ocr_markdown_pages=["降级版面结果"]),
        )
        res_fb1 = client.parse_with_paddle_ocr("https://example.com/report.pdf", poll_interval_s=1.0)
        assert res_fb1.model == "PP-StructureV3"
        assert res_fb1.fallback_triggered is True
        assert "降级版面结果" in res_fb1.full_markdown

        # 3) 主模型长时间 pending 超出 pending_fallback_s -> 自动降级 PP-StructureV3（0 真实等待！）
        mock_server.enqueue_rules(
            MockRule(path_contains="/api/v2/ocr/jobs", ocr_poll_states=["pending"]),  # 一直 pending
            MockRule(path_contains="/api/v2/ocr/jobs", ocr_poll_states=["done"], ocr_markdown_pages=["长排队降级成功"]),
        )
        res_fb2 = client.parse_with_paddle_ocr(
            sample_pdf,
            poll_interval_s=5.0,
            pending_fallback_s=12.0,
            max_wait_s=60.0,
        )
        assert res_fb2.model == "PP-StructureV3"
        assert res_fb2.fallback_triggered is True
        assert "长排队降级成功" in res_fb2.full_markdown

        # 4) 作业执行 failed -> 抛出 OCRJobError 并附带 job_id
        mock_server.enqueue_rule(
            MockRule(path_contains="/api/v2/ocr/jobs", ocr_poll_states=["failed"], ocr_error_msg="文件损坏无法解码")
        )
        with pytest.raises(OCRJobError) as exc_ocr:
            client.parse_with_paddle_ocr(sample_pdf)
        assert exc_ocr.value.job_id is not None
        assert "文件损坏" in str(exc_ocr.value)


# ==================== 10. 多轮对话管理器（滑窗截断 / 空回复防御 / 序列化） ====================


def test_conversation_trimming_empty_reply_guard_and_serialization(mock_server: MockOpenAIServer) -> None:
    cfg = _make_cfg(mock_server)
    with OmniModelClient(config=cfg, clock=FakeClock()) as client:
        conv = client.conversation(system_prompt="你是严谨工程师。", max_turns=2, strict_empty_reply=True)
        for i in range(4):
            mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", content=f"第{i}轮回复"))
            resp = conv.send(f"第{i}轮提问")
            assert resp.content == f"第{i}轮回复"

        # 始终保留系统提示词 + 最近 2 轮（4 条消息）
        msgs = conv.messages
        assert msgs[0] == {"role": "system", "content": "你是严谨工程师。"}
        assert len(msgs) == 1 + 4
        assert msgs[1]["content"] == "第2轮提问"

        # 空回复防御（strict_empty_reply=True 抛错且回滚未配对 user 消息）
        before_len = len(conv)
        mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", content=""))
        with pytest.raises(ModelAPIError) as exc_empty:
            conv.send("触发空回复")
        assert "空回复" in str(exc_empty.value)
        assert len(conv) == before_len

        # 序列化与反序列化恢复一致
        dumped = conv.to_json()
        restored = Conversation.from_json(dumped, client=client)
        assert restored.messages == conv.messages

        # 流式多轮发送自动写回助手回复
        mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", content="流式多轮回复"))
        with restored.stream_send("流式追问") as sh:
            collected = "".join(c.content for c in sh)
        assert collected == "流式多轮回复"
        assert restored.history[-1] == {"role": "assistant", "content": "流式多轮回复"}


# ==================== 11. 异步客户端 AsyncOmniModelClient ====================


@pytest.mark.asyncio
async def test_async_client_full_workflow(mock_server: MockOpenAIServer, tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = _make_cfg(mock_server)
    img_path = tmp_path / "vlm.png"
    img_path.write_bytes(TINY_PNG_BYTES)

    async with AsyncOmniModelClient(config=cfg, clock=clock) as aclient:
        # 1) achat + Prefix Caching 观测
        mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", content="异步回答正常"))
        r = await aclient.achat([{"role": "user", "content": "hello async"}])
        assert r.content == "异步回答正常"

        # 2) astream_chat + 提前 break 自动结账
        mock_server.enqueue_rule(
            MockRule(path_contains="/chat/completions", content="异步流式第一段第二段第三段第四段", sse_byte_split=3)
        )
        got = []
        async with await aclient.astream_chat([{"role": "user", "content": "stream async"}]) as astream:
            async for ch in astream:
                if ch.content:
                    got.append(ch.content)
                    break
        assert len(got) == 1
        assert astream.outcome.cancelled is True
        assert aclient.ledger.stream_calls == 1

        # 3) achat_with_image
        mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", content="图片为1x1像素PNG"))
        vlm_r = await aclient.achat_with_image("描述这张图", img_path)
        assert "PNG" in vlm_r.content
        assert aclient.ledger.vlm_calls == 1

        # 4) aembed_texts & arerank
        vecs = await aclient.aembed_texts(["甲", "乙"], dimensions=16)
        assert vecs.shape == (2, 16)
        rrk = await aclient.arerank("检索词", ["不相关", "包含检索词的句子"], top_n=2)
        assert len(rrk) == 2 and rrk[0].index == 1

        # 5) abatch_chat 信号量并发保序且不吞异常
        mock_server.enqueue_rules(
            MockRule(path_contains="/chat/completions", status_code=200, content="b0"),
            MockRule(path_contains="/chat/completions", status_code=401),
            MockRule(path_contains="/chat/completions", status_code=200, content="b2"),
        )
        batch_res = await aclient.abatch_chat(
            [[{"role": "user", "content": "0"}], [{"role": "user", "content": "1"}], [{"role": "user", "content": "2"}]],
            max_concurrency=2,
        )
        assert [x.index for x in batch_res] == [0, 1, 2]
        assert sum(1 for x in batch_res if x.ok) == 2
        assert sum(1 for x in batch_res if not x.ok) == 1


# ==================== 12. 命令行入口 omniloom-llm ====================


def test_cli_init_env_doctor_and_commands(
    mock_server: MockOpenAIServer,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env_target = tmp_path / ".env"

    # 1) init-env 新建模板
    rc = cli_main(["init-env", "--output", str(env_target)])
    assert rc == 0
    assert env_target.is_file()
    assert "OMNILOOM_LLM_API_KEY" in env_target.read_text(encoding="utf-8")

    # 2) 默认绝不覆盖已有 .env（保护用户密钥）
    env_target.write_text("OMNILOOM_LLM_API_KEY=sk-user-keep-me-123456\n", encoding="utf-8")
    rc2 = cli_main(["init-env", "--output", str(env_target)])
    assert rc2 == 0
    assert "sk-user-keep-me-123456" in env_target.read_text(encoding="utf-8")

    # 3) 构造指向本地 MockServer 的测试 .env，验证 doctor（全脱敏）、chat、embed、rerank
    mock_env = tmp_path / "mock.env"
    secret_raw = "sk-cli-secret-should-be-masked-999"
    mock_env.write_text(
        f"OMNILOOM_LLM_API_KEY={secret_raw}\n"
        f"OMNILOOM_LLM_BASE_URL={mock_server.base_url}\n"
        "OMNILOOM_LLM_MODEL=deepseek-v4-pro\n"
        f"SILICONFLOW_API_KEY={secret_raw}\n"
        f"SILICONFLOW_BASE_URL={mock_server.base_url}\n"
        "EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B\n"
        "RERANKER_MODEL=Qwen/Qwen3-Reranker-8B\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    rc_doc = cli_main(["doctor", "--env-file", str(mock_env), "--json"])
    assert rc_doc == 0
    doc_out = capsys.readouterr().out
    # 断言 doctor 输出绝不含明文密钥！
    assert secret_raw not in doc_out
    parsed_doc = json.loads(doc_out)
    assert parsed_doc["ready"]["llm"] is True
    assert parsed_doc["ready"]["siliconflow"] is True

    # chat --json
    mock_server.enqueue_rule(MockRule(path_contains="/chat/completions", content="CLI测试通过"))
    rc_chat = cli_main(["chat", "你好", "--env-file", str(mock_env), "--json"])
    assert rc_chat == 0
    assert json.loads(capsys.readouterr().out)["content"] == "CLI测试通过"

    # embed --json
    rc_emb = cli_main(["embed", "文本一", "文本二", "--dimensions", "16", "--env-file", str(mock_env), "--json"])
    assert rc_emb == 0
    emb_json = json.loads(capsys.readouterr().out)
    assert emb_json["count"] == 2 and emb_json["dimension"] == 16

    # rerank --json
    rc_rrk = cli_main(
        ["rerank", "--query", "故障", "--doc", "正常文本", "--doc", "故障排查手册", "--env-file", str(mock_env), "--json"]
    )
    assert rc_rrk == 0
    rrk_json = json.loads(capsys.readouterr().out)
    assert rrk_json[0]["index"] == 1
