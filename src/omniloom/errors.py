"""OmniLoom 统一异常层级体系（融合阶段一 23 号高可用异常分类 + 阶段三向量库/治理/切片异常）。

设计原则：
1. 所有 SDK 异常均继承自 OmniLoomError，携带结构化字段（code / status_code / retryable / provider / request_id）。
2. retryable 标志精确区分可恢复瞬时故障（429 / 5xx / 超时 / 断连）与不可重试配置/鉴权/参数错误（400 / 401 / 403 / 404）。
3. ConfigurationError 与 OptionalDependencyError 提供直接可执行的修复提示（.env 创建命令或 pip install extras 命令）。
"""

from __future__ import annotations

from typing import Any


class OmniLoomError(Exception):
    """OmniLoom 全栈 SDK 根异常。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "omniloom_error",
        status_code: int | None = None,
        retryable: bool = False,
        provider: str | None = None,
        request_id: str | None = None,
        cause: Exception | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.provider = provider
        self.request_id = request_id
        self.cause = cause
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """导出结构化错误字典，便于日志审计与上层告警系统消费。"""
        return {
            "error_type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "status_code": self.status_code,
            "retryable": self.retryable,
            "provider": self.provider,
            "request_id": self.request_id,
            "details": self.details,
        }


class ConfigurationError(OmniLoomError):
    """缺失 .env 配置、API 密钥或非法环境变量时抛出（不可重试）。"""

    def __init__(self, message: str, *, missing_vars: list[str] | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("code", "configuration_error")
        kwargs.setdefault("retryable", False)
        details = dict(kwargs.pop("details", None) or {})
        if missing_vars:
            details["missing_vars"] = missing_vars
        super().__init__(message, details=details, **kwargs)
        self.missing_vars = missing_vars or []


class OptionalDependencyError(OmniLoomError):
    """用户调用需要可选扩展依赖的功能（如 Qdrant/Milvus/PyMuPDF）但尚未安装对应 extra 时抛出。"""

    def __init__(self, package: str, extra: str, feature: str = "") -> None:
        hint = f'pip install "omniloom[{extra}]"'
        scope = f"（功能：{feature}）" if feature else ""
        msg = f"缺少可选依赖 `{package}`{scope}。请执行安装命令：{hint}"
        super().__init__(
            msg,
            code="optional_dependency_missing",
            retryable=False,
            details={"package": package, "extra": extra, "install_cmd": hint},
        )
        self.package = package
        self.extra = extra


# ==================== 1. 大模型通用 API 异常层级（对齐第 23 讲高可用规范） ====================


class ModelAPIError(OmniLoomError):
    """大模型 / VLM / Embedding / Reranker / OCR 接口调用根异常。"""


class AuthenticationError(ModelAPIError):
    """HTTP 401 / 403：API Key 无效、过期或无模型权限（不可重试）。"""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "authentication_error")
        kwargs.setdefault("status_code", 401)
        kwargs.setdefault("retryable", False)
        super().__init__(message, **kwargs)


class InvalidRequestError(ModelAPIError):
    """HTTP 400 / 404 / 422：请求体参数非法、模型名不存在或上下文超长（不可重试）。"""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "invalid_request")
        kwargs.setdefault("status_code", 400)
        kwargs.setdefault("retryable", False)
        super().__init__(message, **kwargs)


class RateLimitError(ModelAPIError):
    """HTTP 429：触发上游 RPM/TPM 限流（可重试，支持透传 Retry-After 秒数）。"""

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("code", "rate_limit")
        kwargs.setdefault("status_code", 429)
        kwargs.setdefault("retryable", True)
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class ModelTimeoutError(ModelAPIError):
    """连接或读取超时（可重试）。"""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "timeout")
        kwargs.setdefault("retryable", True)
        super().__init__(message, **kwargs)


class ConnectionAPIError(ModelAPIError):
    """DNS、TCP、TLS 握手或底层网络断开异常（可重试）。"""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "connection_error")
        kwargs.setdefault("retryable", True)
        super().__init__(message, **kwargs)


class ServerAPIError(ModelAPIError):
    """HTTP 5xx 上游服务端内部故障（可重试）。"""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "server_error")
        kwargs.setdefault("status_code", 500)
        kwargs.setdefault("retryable", True)
        super().__init__(message, **kwargs)


class CircuitOpenError(ModelAPIError):
    """熔断器处于 OPEN 状态，拒绝放行请求以保护上游与本端线程（快速失败）。"""

    def __init__(self, message: str, *, reset_at: float | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("code", "circuit_open")
        kwargs.setdefault("retryable", False)
        super().__init__(message, **kwargs)
        self.reset_at = reset_at


class BudgetExceededError(ModelAPIError):
    """触发成本预算保险丝上限（不可重试）。"""

    def __init__(self, message: str, *, spent_usd: float = 0.0, limit_usd: float = 0.0, **kwargs: Any) -> None:
        kwargs.setdefault("code", "budget_exceeded")
        kwargs.setdefault("retryable", False)
        details = dict(kwargs.pop("details", None) or {})
        details.update({"spent_usd": spent_usd, "limit_usd": limit_usd})
        super().__init__(message, details=details, **kwargs)
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


class AllEndpointsFailedError(ModelAPIError):
    """多端点故障转移池全部节点均失败时抛出，保留各节点错误轨迹。"""

    def __init__(self, message: str, *, errors: list[Exception] | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("code", "all_endpoints_failed")
        kwargs.setdefault("retryable", False)
        super().__init__(message, **kwargs)
        self.errors = errors or []


class OCRJobError(ModelAPIError):
    """百度 PaddleOCR 官方异步解析作业提交、轮询或结果下载失败异常。"""

    def __init__(self, message: str, *, job_id: str | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("code", "ocr_job_error")
        kwargs.setdefault("provider", "paddleocr")
        details = dict(kwargs.pop("details", None) or {})
        if job_id:
            details["job_id"] = job_id
        super().__init__(message, details=details, **kwargs)
        self.job_id = job_id


# ==================== 2. 异构向量库异常层级 ====================


class VectorStoreError(OmniLoomError):
    """向量库统一封装根异常。"""


class EngineNotSupportedError(VectorStoreError):
    """请求的向量库引擎未注册或拼写错误。"""


class CollectionNotFoundError(VectorStoreError):
    """目标集合/表/索引不存在。"""


class FilterSyntaxError(VectorStoreError):
    """声明式标量过滤条件非法或不被当前引擎支持。"""


class DimensionMismatchError(VectorStoreError):
    """写入或查询向量维度与集合声明维度不一致。"""


# ==================== 3. 文档资产知识治理异常层级 ====================


class GovernanceError(OmniLoomError):
    """文档知识治理引擎根异常。"""


class FallbackError(GovernanceError):
    """解析链可恢复降级异常：当前解析引擎无法可靠处理时触发路由器自动切换下一引擎。"""


class UnsupportedFormatError(GovernanceError):
    """魔数探测后不支持的文件类型或损坏文件。"""


class SecurityViolationError(GovernanceError):
    """路径穿越、非法文件名、超限文件或恶意 ZIP 炸弹安全拦截异常。"""


class LeaseExpiredError(GovernanceError):
    """单文档治理执行租约（ExecutionLease）超时熔断异常。"""


# ==================== 4. 文档切片异常层级 ====================


class ChunkingError(OmniLoomError):
    """文档切片引擎根异常。"""


class StrategyNotFoundError(ChunkingError):
    """请求的切片策略未注册。"""


class ValidationFailedError(ChunkingError):
    """切片质量门禁校验失败（严格模式下抛出）。"""
