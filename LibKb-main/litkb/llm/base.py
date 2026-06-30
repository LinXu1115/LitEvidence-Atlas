"""Provider 协议:LLMProvider / EmbeddingProvider。

使用 :class:`typing.Protocol` 而非抽象基类——鸭子类型足矣,
不要求具体实现继承任何东西,方便第三方或测试 mock。
"""

from __future__ import annotations

from typing import Protocol

from litkb.llm.types import (
    EmbeddingRequest,
    EmbeddingResponse,
    LLMRequest,
    LLMResponse,
)


class LLMProvider(Protocol):
    """LLM 补全后端。

    实现者只需提供 ``complete`` 方法;
    重试 / 缓存 / 成本统计由 :class:`~litkb.llm.client.LLMClient` 统一处理。
    """

    def complete(self, request: LLMRequest) -> LLMResponse:
        """执行一次补全并返回响应。

        Raises:
            LLMProviderError: 后端不可达、速率限制、鉴权失败等。
        """
        ...


class EmbeddingProvider(Protocol):
    """Embedding 后端。"""

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """对一批文本生成向量。"""
        ...
