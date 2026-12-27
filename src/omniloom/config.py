"""OmniLoom 统一配置系统与安全密钥封装（SecretStr + 自动 .env 加载 + 开发者缺省引导）。

关键设计：
1. SecretStr（借鉴第 23 讲）：打印、repr、日志序列化永远脱敏（如 `sk-a***9f`），
   仅在显式调用 `.get_secret_value()` 时返回明文，杜绝日志泄露 API Key。
2. 严禁硬编码任何真实密钥或私有课程路径：SDK 默认仅从当前工作目录（及显式传入的 env_file）加载 `.env`，
   且 `override=False` 保证容器/CI 注入的系统环境变量拥有最高优先级。
3. 当开发者尚未创建 `.env` 或缺少对应服务密钥时，抛出含精准中文+英文配置模板的 ConfigurationError。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from omniloom.errors import ConfigurationError

ENV_TEMPLATE = """# ==============================================================================
# OmniLoom SDK 环境变量配置（请保存为当前工程根目录下的 .env 并填写真实密钥）
# 警告：请将 .env 加入 .gitignore，严禁提交真实密钥到 Git！
# ==============================================================================

# 1. 大语言模型（兼容任意 OpenAI 协议平台：DeepSeek / OpenAI / OneAPI / vLLM / 中转站）
OMNILOOM_LLM_API_KEY=your_openai_compatible_llm_api_key
OMNILOOM_LLM_BASE_URL=https://api.deepseek.com
OMNILOOM_LLM_MODEL=deepseek-v4-pro

# 2. 多模态视觉模型（OpenAI 视觉协议；若与 LLM 同平台可省略 API_KEY/BASE_URL）
OMNILOOM_VLM_API_KEY=your_openai_compatible_vlm_api_key
OMNILOOM_VLM_BASE_URL=https://api.deepseek.com
OMNILOOM_VLM_MODEL=deepseek-flash

# 3. Embedding 与 Reranker（专属适配硅基流动 SiliconFlow）
SILICONFLOW_API_KEY=your_siliconflow_api_key
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-8B
RERANKER_MODEL=Qwen/Qwen3-Reranker-8B

# 4. 文档版面解析与 OCR（专属适配百度 PaddleOCR 官方异步 API）
PADDLE_OCR_TOKEN=your_paddle_ocr_token
PADDLE_OCR_JOB_URL=https://paddleocr.aistudio-app.com/api/v2/ocr/jobs
PADDLE_OCR_VL_MODEL=PaddleOCR-VL-1.8
PADDLE_STRUCTURE_MODEL=PP-StructureV3

# 5. 可选高可用参数
OMNILOOM_TIMEOUT=120.0
OMNILOOM_MAX_RETRIES=3
"""


class SecretStr:
    """防泄露密钥容器：str/repr/日志永远脱敏，仅通过 get_secret_value() 读取明文。"""

    __slots__ = ("_secret_value",)

    def __init__(self, value: str = "") -> None:
        self._secret_value = (value or "").strip()

    def get_secret_value(self) -> str:
        """显式读取明文密钥（仅限底层 HTTP 鉴权头组装处调用）。"""
        return self._secret_value

    def masked(self) -> str:
        """返回安全脱敏字符串。"""
        v = self._secret_value
        if not v:
            return "<empty>"
        if len(v) <= 8:
            return "****"
        return f"{v[:4]}****{v[-3:]}"

    def __bool__(self) -> bool:
        return bool(self._secret_value)

    def __len__(self) -> int:
        return len(self._secret_value)

    def __str__(self) -> str:
        return self.masked()

    def __repr__(self) -> str:
        return f"SecretStr('{self.masked()}')"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SecretStr):
            return self._secret_value == other._secret_value
        return False


def load_project_env(
    env_file: str | Path | None = None,
    *,
    search_parents: bool = True,
    max_parent_depth: int = 2,
) -> Path | None:
    """加载开发者当前工程目录下的 `.env` 文件（override=False，系统环境变量优先）。

    探测顺序：
    1. 显式传入的 `env_file`（若指定但文件不存在，立即抛出 ConfigurationError）；
    2. 当前工作目录 `Path.cwd() / ".env"`；
    3. 当 `search_parents=True` 时，最多向上查找 `max_parent_depth` 级父目录的 `.env`（适配子目录运行测试场景）。
    """
    if env_file is not None:
        target = Path(env_file).expanduser().resolve()
        if not target.is_file():
            raise ConfigurationError(
                f"指定的环境变量文件不存在：{target}\n"
                "提示：可执行 `omniloom-llm init-env` 在当前工程目录生成 `.env` 模板。",
                missing_vars=[str(target)],
            )
        load_dotenv(target, override=False)
        return target

    cwd = Path.cwd()
    candidates: list[Path] = [cwd / ".env"]
    if search_parents:
        cur = cwd
        for _ in range(max_parent_depth):
            if cur.parent == cur:
                break
            cur = cur.parent
            candidates.append(cur / ".env")

    for cand in candidates:
        if cand.is_file():
            load_dotenv(cand, override=False)
            return cand
    return None


def format_missing_env_guide(
    service: str,
    required_vars: list[str],
    loaded_env_path: Path | None = None,
) -> str:
    """生成清晰、可落地的缺失配置引导文案，帮助开发者在安装后 1 分钟内配好 `.env`。"""
    env_status = (
        f"当前已加载 `.env`：{loaded_env_path}，但缺少以下必填项"
        if loaded_env_path
        else f"当前工作目录（{Path.cwd()}）未检测到 `.env` 文件，且系统环境变量中未设置以下必填项"
    )
    vars_block = "\n".join(f"  {v}=<请填写你的真实凭据或地址>" for v in required_vars)
    return (
        f"[OmniLoom 配置缺失 · {service}] {env_status}：{', '.join(required_vars)}\n"
        "请按以下步骤完成配置（SDK 遵循 OpenAI 兼容协议，支持任意兼容中转站/官方平台）：\n"
        "  1) 在你的项目根目录执行 `omniloom-llm init-env` 快速生成 `.env` 模板，或手动新建 `.env` 文件；\n"
        "  2) 写入以下环境变量：\n"
        f"{vars_block}\n"
        "  3) 也可通过 `OmniModelClient(env_file='/path/to/.env')` 或直接 `export` 系统环境变量注入。"
    )


def _env_first(*keys: str, default: str = "") -> str:
    """按优先级依次读取首个非空环境变量。"""
    for k in keys:
        val = os.getenv(k)
        if val is not None and val.strip():
            return val.strip()
    return default


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"环境变量 {key}={raw!r} 不是合法浮点数。") from exc


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"环境变量 {key}={raw!r} 不是合法整数。") from exc


def _normalize_openai_base_url(url: str) -> str:
    """规范化 OpenAI 兼容 Base URL（去除尾部斜杠）。"""
    return (url or "").strip().rstrip("/")


@dataclass(slots=True)
class EndpointConfig:
    """单个 OpenAI 兼容模型端点配置（用于主端点与多端点故障转移池）。"""

    name: str
    base_url: str
    api_key: SecretStr
    model: str
    weight: float = 1.0


@dataclass
class OmniLoomConfig:
    """OmniLoom 统一配置对象（零硬编码，支持 .env、环境变量与代码显式覆写三级合并）。"""

    # 1. OpenAI 兼容大语言模型配置
    llm_api_key: SecretStr = field(default_factory=SecretStr)
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_fallbacks: list[EndpointConfig] = field(default_factory=list)

    # 2. OpenAI 兼容多模态视觉模型配置
    vlm_api_key: SecretStr = field(default_factory=SecretStr)
    vlm_base_url: str = "https://api.openai.com/v1"
    vlm_model: str = "gpt-4o-mini"

    # 3. 硅基流动 SiliconFlow（专属 Embedding & Reranker）
    siliconflow_api_key: SecretStr = field(default_factory=SecretStr)
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "Qwen/Qwen3-Embedding-8B"
    reranker_model: str = "Qwen/Qwen3-Reranker-8B"

    # 4. 百度 PaddleOCR 官方异步作业 API
    paddle_ocr_token: SecretStr = field(default_factory=SecretStr)
    paddle_ocr_job_url: str = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
    paddle_ocr_vl_model: str = "PaddleOCR-VL-1.8"
    paddle_structure_model: str = "PP-StructureV3"

    # 5. 生产高可用与治理参数
    timeout: float = 120.0
    connect_timeout: float = 15.0
    max_retries: int = 3
    retry_base_delay: float = 0.8
    retry_max_delay: float = 16.0
    retry_budget_ratio: float = 0.35
    rpm_limit: int = 0  # 0 表示不限制
    tpm_limit: int = 0  # 0 表示不限制
    budget_limit_usd: float | None = None
    circuit_failure_threshold: int = 5
    circuit_recovery_timeout: float = 30.0
    cache_dir: str | None = None
    cache_ttl_seconds: float = 3600.0
    loaded_env_path: Path | None = None

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        *,
        search_parents: bool = True,
        **overrides: Any,
    ) -> OmniLoomConfig:
        """从当前工程 `.env` 与系统环境变量构建配置，并允许关键字参数覆写。"""
        loaded_path = load_project_env(env_file, search_parents=search_parents)

        # LLM：同时兼容通用 OMNILOOM_LLM_*、标准 OPENAI_* 与 DeepSeek 官方环境变量名
        llm_key = _env_first("OMNILOOM_LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY")
        llm_url = _normalize_openai_base_url(
            _env_first(
                "OMNILOOM_LLM_BASE_URL",
                "DEEPSEEK_BASE_URL",
                "OPENAI_BASE_URL",
                default="https://api.deepseek.com" if os.getenv("DEEPSEEK_API_KEY") else "https://api.openai.com/v1",
            )
        )
        llm_model = _env_first(
            "OMNILOOM_LLM_MODEL",
            "DEEPSEEK_LLM_MODEL",
            "LLM_MODEL",
            default="deepseek-v4-pro" if os.getenv("DEEPSEEK_API_KEY") else "gpt-4o-mini",
        )

        # VLM：未单独指定时自动继承 LLM 凭据与 Base URL
        vlm_key = _env_first("OMNILOOM_VLM_API_KEY", default=llm_key)
        vlm_url = _normalize_openai_base_url(_env_first("OMNILOOM_VLM_BASE_URL", default=llm_url))
        vlm_model = _env_first("OMNILOOM_VLM_MODEL", "DEEPSEEK_VLM_MODEL", "VLM_MODEL", default=llm_model)

        # SiliconFlow（Embedding & Reranker）
        sf_key = _env_first("SILICONFLOW_API_KEY", "OMNILOOM_SILICONFLOW_API_KEY")
        sf_url = _normalize_openai_base_url(
            _env_first("SILICONFLOW_BASE_URL", "OMNILOOM_SILICONFLOW_BASE_URL", default="https://api.siliconflow.cn/v1")
        )
        emb_model = _env_first("EMBEDDING_MODEL", "OMNILOOM_EMBEDDING_MODEL", default="Qwen/Qwen3-Embedding-8B")
        rrk_model = _env_first("RERANKER_MODEL", "OMNILOOM_RERANKER_MODEL", default="Qwen/Qwen3-Reranker-8B")

        # Baidu PaddleOCR Official API
        paddle_tok = _env_first("PADDLE_OCR_TOKEN", "OMNILOOM_PADDLE_OCR_TOKEN")
        paddle_url = _env_first(
            "PADDLE_OCR_JOB_URL",
            "OMNILOOM_PADDLE_OCR_JOB_URL",
            default="https://paddleocr.aistudio-app.com/api/v2/ocr/jobs",
        )
        paddle_vl = _env_first("PADDLE_OCR_VL_MODEL", default="PaddleOCR-VL-1.8")
        paddle_struct = _env_first("PADDLE_STRUCTURE_MODEL", default="PP-StructureV3")

        # 可选多端点故障转移解析
        fallbacks: list[EndpointConfig] = []
        raw_fb_urls = _env_first("OMNILOOM_LLM_FALLBACK_URLS")
        raw_fb_keys = _env_first("OMNILOOM_LLM_FALLBACK_KEYS")
        raw_fb_models = _env_first("OMNILOOM_LLM_FALLBACK_MODELS")
        if raw_fb_urls:
            urls = [u.strip().rstrip("/") for u in raw_fb_urls.split(",") if u.strip()]
            keys = [k.strip() for k in raw_fb_keys.split(",")] if raw_fb_keys else []
            models = [m.strip() for m in raw_fb_models.split(",")] if raw_fb_models else []
            for idx, u in enumerate(urls):
                k = keys[idx] if idx < len(keys) and keys[idx] else llm_key
                m = models[idx] if idx < len(models) and models[idx] else llm_model
                fallbacks.append(EndpointConfig(name=f"fallback-{idx + 1}", base_url=u, api_key=SecretStr(k), model=m))

        raw_budget = _env_first("OMNILOOM_BUDGET_USD")
        budget_usd = float(raw_budget) if raw_budget else None
        cache_dir = _env_first("OMNILOOM_CACHE_DIR") or None

        cfg = cls(
            llm_api_key=SecretStr(llm_key),
            llm_base_url=llm_url,
            llm_model=llm_model,
            llm_fallbacks=fallbacks,
            vlm_api_key=SecretStr(vlm_key),
            vlm_base_url=vlm_url,
            vlm_model=vlm_model,
            siliconflow_api_key=SecretStr(sf_key),
            siliconflow_base_url=sf_url,
            embedding_model=emb_model,
            reranker_model=rrk_model,
            paddle_ocr_token=SecretStr(paddle_tok),
            paddle_ocr_job_url=paddle_url,
            paddle_ocr_vl_model=paddle_vl,
            paddle_structure_model=paddle_struct,
            timeout=_env_float("OMNILOOM_TIMEOUT", 120.0),
            connect_timeout=_env_float("OMNILOOM_CONNECT_TIMEOUT", 15.0),
            max_retries=_env_int("OMNILOOM_MAX_RETRIES", 3),
            rpm_limit=_env_int("OMNILOOM_RPM_LIMIT", 0),
            tpm_limit=_env_int("OMNILOOM_TPM_LIMIT", 0),
            budget_limit_usd=budget_usd,
            cache_dir=cache_dir,
            loaded_env_path=loaded_path,
        )

        # 应用代码显式覆写（自动包装 SecretStr 字段）
        secret_fields = {"llm_api_key", "vlm_api_key", "siliconflow_api_key", "paddle_ocr_token"}
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ConfigurationError(f"未知配置项：{k}")
            if v is None:
                continue
            if k in secret_fields and isinstance(v, str):
                setattr(cfg, k, SecretStr(v))
            else:
                setattr(cfg, k, v)
        return cfg

    def require_llm(self) -> None:
        if not self.llm_api_key:
            raise ConfigurationError(
                format_missing_env_guide(
                    "LLM 语言模型",
                    ["OMNILOOM_LLM_API_KEY", "OMNILOOM_LLM_BASE_URL", "OMNILOOM_LLM_MODEL"],
                    self.loaded_env_path,
                ),
                missing_vars=["OMNILOOM_LLM_API_KEY"],
            )

    def require_vlm(self) -> None:
        if not self.vlm_api_key:
            raise ConfigurationError(
                format_missing_env_guide(
                    "VLM 多模态视觉模型",
                    ["OMNILOOM_VLM_API_KEY", "OMNILOOM_VLM_BASE_URL", "OMNILOOM_VLM_MODEL"],
                    self.loaded_env_path,
                ),
                missing_vars=["OMNILOOM_VLM_API_KEY"],
            )

    def require_siliconflow(self) -> None:
        if not self.siliconflow_api_key:
            raise ConfigurationError(
                format_missing_env_guide(
                    "硅基流动 Embedding / Reranker",
                    ["SILICONFLOW_API_KEY", "EMBEDDING_MODEL", "RERANKER_MODEL"],
                    self.loaded_env_path,
                ),
                missing_vars=["SILICONFLOW_API_KEY"],
            )

    def require_paddle_ocr(self) -> None:
        if not self.paddle_ocr_token:
            raise ConfigurationError(
                format_missing_env_guide(
                    "百度 PaddleOCR 官方异步 API",
                    ["PADDLE_OCR_TOKEN", "PADDLE_OCR_JOB_URL"],
                    self.loaded_env_path,
                ),
                missing_vars=["PADDLE_OCR_TOKEN"],
            )

    def safe_summary(self) -> dict[str, Any]:
        """返回脱敏后的诊断配置摘要（用于 CLI doctor 与结构化日志）。"""
        return {
            "loaded_env_path": str(self.loaded_env_path) if self.loaded_env_path else None,
            "llm": {"base_url": self.llm_base_url, "model": self.llm_model, "api_key": self.llm_api_key.masked(), "fallbacks": len(self.llm_fallbacks)},
            "vlm": {"base_url": self.vlm_base_url, "model": self.vlm_model, "api_key": self.vlm_api_key.masked()},
            "siliconflow": {"base_url": self.siliconflow_base_url, "embedding_model": self.embedding_model, "reranker_model": self.reranker_model, "api_key": self.siliconflow_api_key.masked()},
            "paddle_ocr": {"job_url": self.paddle_ocr_job_url, "vl_model": self.paddle_ocr_vl_model, "structure_model": self.paddle_structure_model, "token": self.paddle_ocr_token.masked()},
            "ha": {
                "timeout": self.timeout,
                "max_retries": self.max_retries,
                "rpm_limit": self.rpm_limit,
                "tpm_limit": self.tpm_limit,
                "budget_limit_usd": self.budget_limit_usd,
                "cache_dir": self.cache_dir,
            },
        }
