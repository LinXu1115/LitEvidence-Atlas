"""LLM 模块错误层次。

分层原则:
- ``LLMError``:顶层基类,调用方统一 catch;
- ``LLMProviderError``:后端通信故障(HTTP 错误、超时、鉴权);
- ``LLMResponseError``:后端返回了非预期内容(JSON 解析失败、schema 不合);
- ``LLMJsonValidationError``:JSON 模式校验失败(本地 jsonschema 报错),
  ``attempts`` 记录已重试次数,``validation_errors`` 携带校验明细,
  便于上层决策是否标记 ``extract_failed``。
"""

from __future__ import annotations


class LLMError(Exception):
    """LLM 模块所有错误的基类。"""


class LLMProviderError(LLMError):
    """后端通信故障:HTTP 错误、超时、鉴权失败、速率限制等。"""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class LLMResponseError(LLMError):
    """后端返回了非预期内容(无法解析为 JSON、缺少必要字段等)。"""


class LLMJsonValidationError(LLMError):
    """JSON Schema 校验失败(Tip 2 三件套第三件:校验 + 重试后仍失败)。

    Attributes:
        attempts: 已尝试次数(含首次)。
        validation_errors: jsonschema 校验错误明细。
        last_content: 最后一次 LLM 返回的原文。
    """

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        validation_errors: list[str],
        last_content: str,
    ):
        super().__init__(message)
        self.attempts = attempts
        self.validation_errors = validation_errors
        self.last_content = last_content
