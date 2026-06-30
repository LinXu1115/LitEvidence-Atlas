"""litkb.llm —— LLM / Embedding 客户端(架构文档 §8 / Tip 2 / Tip 7,W4 交付)。

公开接口:
    类型:LLMRequest / LLMResponse / EmbeddingRequest / EmbeddingResponse / CostSummary
    协议:LLMProvider / EmbeddingProvider
    门面:LLMClient / EmbeddingClient / build_llm_client / build_embedding_client
    缓存:ResponseCache
    统计:CostTracker
    Mock: MockLLMProvider / MockEmbeddingProvider
    错误:LLMError / LLMProviderError / LLMResponseError / LLMJsonValidationError
    后端:OpenAICompatProvider
"""

from litkb.llm.base import EmbeddingProvider, LLMProvider
from litkb.llm.cache import ResponseCache
from litkb.llm.client import (
    EmbeddingClient,
    LLMClient,
    build_embedding_client,
    build_llm_client,
)
from litkb.llm.cost import CostTracker
from litkb.llm.errors import (
    LLMError,
    LLMJsonValidationError,
    LLMProviderError,
    LLMResponseError,
)
from litkb.llm.mock import MockEmbeddingProvider, MockLLMProvider
from litkb.llm.openai_compat import OpenAICompatProvider
from litkb.llm.types import (
    CostSummary,
    EmbeddingRequest,
    EmbeddingResponse,
    LLMRequest,
    LLMResponse,
    ModelUsage,
    UsageRecord,
)

__all__ = [
    # types
    "CostSummary",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "LLMRequest",
    "LLMResponse",
    "ModelUsage",
    "UsageRecord",
    # protocols
    "EmbeddingProvider",
    "LLMProvider",
    # facade
    "EmbeddingClient",
    "LLMClient",
    "build_embedding_client",
    "build_llm_client",
    # cache / cost
    "CostTracker",
    "ResponseCache",
    # errors
    "LLMError",
    "LLMJsonValidationError",
    "LLMProviderError",
    "LLMResponseError",
    # providers
    "MockEmbeddingProvider",
    "MockLLMProvider",
    "OpenAICompatProvider",
]
