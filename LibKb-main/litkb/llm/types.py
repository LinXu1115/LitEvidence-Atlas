"""LLM / Embedding 客户端的核心数据类型。

所有请求与响应都走 Pydantic 模型:
- 上游 pipeline 组装 ``LLMRequest`` / ``EmbeddingRequest``;
- 下游拿到 ``LLMResponse`` / ``EmbeddingResponse``;
- ``UsageRecord`` / ``CostSummary`` 供成本统计与 ``litkb llm-smoke`` 输出。

领域无关:本模块不含任何领域词汇,prompt 内容由上层通过 messages 注入。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class LLMRequest(BaseModel):
    """一次 LLM 补全请求。

    ``json_mode`` + ``json_schema`` 组成 JSON 稳定性三件套的前两件(Tip 2);
    第三件(校验失败自动重试)在 :class:`~litkb.llm.client.LLMClient` 处理。
    """

    messages: list[dict[str, str]] = Field(min_length=1)
    model: str | None = None  # 留空取客户端默认
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)
    json_mode: bool = False
    json_schema: dict[str, Any] | None = None  # 本地 jsonschema 校验模板

    model_config = {"frozen": True}


class EmbeddingRequest(BaseModel):
    """一次 embedding 批量请求。"""

    texts: list[str] = Field(min_length=1)
    model: str | None = None
    dimensions: int | None = None

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


class LLMResponse(BaseModel):
    """LLM 补全响应。"""

    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    raw: dict[str, Any] | None = None


class EmbeddingResponse(BaseModel):
    """Embedding 响应。"""

    embeddings: list[list[float]]
    model: str
    total_tokens: int = 0
    dimensions: int
    cached: bool = False


# ---------------------------------------------------------------------------
# Usage / Cost
# ---------------------------------------------------------------------------


class UsageRecord(BaseModel):
    """单次调用的 token 用量记录。"""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cached: bool = False


class ModelUsage(BaseModel):
    """单个模型的累计用量。"""

    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class CostSummary(BaseModel):
    """全局成本摘要——``litkb llm-smoke`` 与 pipeline 结束时打印。"""

    total_calls: int = 0
    cached_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    models: dict[str, ModelUsage] = Field(default_factory=dict)

    def human_readable(self) -> str:
        """多行人类可读摘要。"""
        lines = [
            "LLM/Embedding 调用统计:",
            f"  总调用 {self.total_calls} 次"
            f"(缓存命中 {self.cached_calls} 次)",
            f"  总 token: 输入 {self.total_input_tokens:,} / "
            f"输出 {self.total_output_tokens:,}",
        ]
        for name, mu in sorted(self.models.items()):
            lines.append(
                f"  [{name}] {mu.calls} 次"
                f"(缓存 {mu.cached_calls}) · "
                f"输入 {mu.input_tokens:,} / 输出 {mu.output_tokens:,}"
            )
        return "\n".join(lines)
