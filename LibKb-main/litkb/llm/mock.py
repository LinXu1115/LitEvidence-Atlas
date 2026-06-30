"""Mock providers:离线测试专用(架构文档 10.2)。

``MockLLMProvider``:
- 默认返回固定 JSON(字段齐全、schema 合法);
- 可注入 ``response_fn`` 自定义返回内容(按请求动态生成);
- 可注入 ``side_effect`` 让特定调用抛异常(测试重试逻辑)。

``MockEmbeddingProvider``:
- 返回归一化的确定性向量(基于文本哈希),维度可配;
- 同一文本多次调用保证结果一致(缓存测试可用)。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from typing import Any

from litkb.llm.types import (
    EmbeddingRequest,
    EmbeddingResponse,
    LLMRequest,
    LLMResponse,
)

# ---------------------------------------------------------------------------
# 默认 mock 响应(结构合法 JSON,含 source_span 与 confidence)
# ---------------------------------------------------------------------------

_DEFAULT_JSON_RESPONSE: dict[str, Any] = {
    "statement": "mock statement for testing",
    "subject": "mock_subject",
    "outcome": "mock_outcome",
    "direction": "no_effect",
    "effect_size": None,
    "context": "mock context",
    "source_span": "mock source span text for testing",
    "confidence": 0.85,
}


class MockLLMProvider:
    """离线测试用 LLM 后端。

    Args:
        default_content: 默认返回文本;若 json_mode 且未指定 response_fn,
            返回 ``_DEFAULT_JSON_RESPONSE`` 的 JSON 序列化。
        response_fn: 可选回调 ``(LLMRequest) -> str``,优先于 default_content。
        side_effects: 按调用顺序消费的异常列表;``None`` 元素表示正常返回。
        model: 报告的模型名。
        tokens_per_call: 每次调用报告的 token 数(输入 + 输出各半)。
    """

    def __init__(
        self,
        *,
        default_content: str = "mock response",
        response_fn: Callable[[LLMRequest], str] | None = None,
        side_effects: list[Exception | None] | None = None,
        model: str = "mock-llm/test",
        tokens_per_call: int = 100,
    ):
        self.default_content = default_content
        self.response_fn = response_fn
        self.side_effects = list(side_effects) if side_effects else []
        self.model = model
        self.tokens_per_call = tokens_per_call
        self.call_count = 0
        self.call_history: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.call_history.append(request)

        # 消费 side_effect
        if self.side_effects:
            effect = self.side_effects.pop(0)
            if effect is not None:
                self.call_count += 1
                raise effect

        self.call_count += 1

        if self.response_fn is not None:
            content = self.response_fn(request)
        elif request.json_mode:
            content = json.dumps(_DEFAULT_JSON_RESPONSE)
        else:
            content = self.default_content

        half = self.tokens_per_call // 2
        return LLMResponse(
            content=content,
            model=request.model or self.model,
            input_tokens=half,
            output_tokens=self.tokens_per_call - half,
        )


def _deterministic_vector(text: str, dimensions: int) -> list[float]:
    """基于文本 SHA256 哈希生成确定性归一化向量。"""
    digest = hashlib.sha256(text.encode()).digest()
    # 扩展哈希到足够长度
    repeats = (dimensions * 4 // len(digest)) + 1
    raw_bytes = (digest * repeats)[: dimensions * 4]
    raw = [
        int.from_bytes(raw_bytes[i * 4 : (i + 1) * 4], "little", signed=True) / (2**31)
        for i in range(dimensions)
    ]
    # L2 归一化
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [x / norm for x in raw]


class MockEmbeddingProvider:
    """离线测试用 Embedding 后端。

    Args:
        dimensions: 输出向量维度。
        model: 报告的模型名。
        tokens_per_text: 每段文本报告的 token 数。
        side_effects: 按调用顺序消费的异常列表。
    """

    def __init__(
        self,
        *,
        dimensions: int = 128,
        model: str = "mock-embed/test",
        tokens_per_text: int = 20,
        side_effects: list[Exception | None] | None = None,
    ):
        self.dimensions = dimensions
        self.model = model
        self.tokens_per_text = tokens_per_text
        self.side_effects = list(side_effects) if side_effects else []
        self.call_count = 0
        self.call_history: list[EmbeddingRequest] = []

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        self.call_history.append(request)

        if self.side_effects:
            effect = self.side_effects.pop(0)
            if effect is not None:
                self.call_count += 1
                raise effect

        self.call_count += 1

        vecs = [_deterministic_vector(t, self.dimensions) for t in request.texts]
        return EmbeddingResponse(
            embeddings=vecs,
            model=request.model or self.model,
            total_tokens=len(request.texts) * self.tokens_per_text,
            dimensions=self.dimensions,
        )
