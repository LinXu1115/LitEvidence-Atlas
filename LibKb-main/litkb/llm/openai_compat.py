"""OpenAI-兼容 API provider(httpx 同步)。

覆盖所有走 ``/v1/chat/completions`` + ``/v1/embeddings`` 的后端:
- **DeepSeek**:``base_url="https://api.deepseek.com/v1"``
- **Qwen(DashScope 兼容模式)**:``base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"``
- **Ollama**:``base_url="http://localhost:11434/v1"``(API key 不需要)
- **vLLM**:``base_url="http://localhost:8000/v1"``
- **OpenAI**:``base_url="https://api.openai.com/v1"``(默认)

设计:
- 一个类同时实现 ``LLMProvider`` 和 ``EmbeddingProvider``。
- ``json_mode=True`` → ``response_format={"type":"json_object"}``
  (DeepSeek/Qwen/OpenAI 均支持)。
- httpx 超时可配;重试由上层 :class:`~litkb.llm.client.LLMClient` 负责,
  这里只做单次请求。
"""

from __future__ import annotations

import json
import logging

import httpx

from litkb.llm.errors import LLMProviderError, LLMResponseError
from litkb.llm.types import (
    EmbeddingRequest,
    EmbeddingResponse,
    LLMRequest,
    LLMResponse,
)

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 120.0  # 秒;嵌入/长文补全可能比较慢


class OpenAICompatProvider:
    """OpenAI-兼容 LLM + Embedding 后端。

    Args:
        api_key: API 密钥;Ollama 场景可传空字符串。
        base_url: API 根地址(含 ``/v1``);默认 OpenAI。
        default_llm_model: 补全请求的默认模型名。
        default_embedding_model: 嵌入请求的默认模型名。
        timeout: httpx 请求超时(秒)。
        extra_headers: 附加 HTTP 头(某些平台需要,如 DashScope 的
            ``X-DashScope-DataInspection``);可选。
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        default_llm_model: str = "gpt-4o-mini",
        default_embedding_model: str = "text-embedding-3-small",
        default_embedding_dimensions: int | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        extra_headers: dict[str, str] | None = None,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._default_llm_model = default_llm_model
        self._default_embedding_model = default_embedding_model
        self._default_embedding_dimensions = default_embedding_dimensions

        headers: dict[str, str] = {
            "Content-Type": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if extra_headers:
            headers.update(extra_headers)

        self._client = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout),
        )

    # ------------------------------------------------------------------
    # LLMProvider.complete
    # ------------------------------------------------------------------

    def complete(self, request: LLMRequest) -> LLMResponse:
        model = request.model or self._default_llm_model
        body: dict = {
            "model": model,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            body["response_format"] = {"type": "json_object"}

        resp = self._post("/chat/completions", body)
        return self._parse_completion(resp, model)

    # ------------------------------------------------------------------
    # EmbeddingProvider.embed
    # ------------------------------------------------------------------

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        model = request.model or self._default_embedding_model
        body: dict = {
            "model": model,
            "input": request.texts,
        }
        dimensions = request.dimensions or self._default_embedding_dimensions
        if dimensions is not None:
            body["dimensions"] = dimensions

        resp = self._post("/embeddings", body)
        return self._parse_embeddings(resp, model)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _post(self, path: str, body: dict) -> dict:
        """发送 POST 请求并返回解析后的 JSON。"""
        try:
            response = self._client.post(path, json=body)
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                f"请求超时:{self._base_url}{path}", status_code=None
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"HTTP 错误:{exc}", status_code=None
            ) from exc

        if response.status_code != 200:
            # 尝试解析错误消息
            detail = ""
            try:
                err_body = response.json()
                detail = err_body.get("error", {}).get("message", response.text[:500])
            except Exception:  # noqa: BLE001
                detail = response.text[:500]
            raise LLMProviderError(
                f"API 返回 {response.status_code}:{detail}",
                status_code=response.status_code,
            )

        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise LLMResponseError(
                f"响应不是合法 JSON:{response.text[:200]}"
            ) from exc

    @staticmethod
    def _parse_completion(data: dict, model: str) -> LLMResponse:
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(f"无法解析 completion 响应:{exc}") from exc

        usage = data.get("usage", {})
        return LLMResponse(
            content=content,
            model=data.get("model", model),
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            raw=data,
        )

    @staticmethod
    def _parse_embeddings(data: dict, model: str) -> EmbeddingResponse:
        try:
            items = data["data"]
            embeddings = [item["embedding"] for item in items]
        except (KeyError, TypeError) as exc:
            raise LLMResponseError(f"无法解析 embeddings 响应:{exc}") from exc

        if not embeddings:
            raise LLMResponseError("embeddings 响应为空")

        dimensions = len(embeddings[0])
        usage = data.get("usage", {})
        return EmbeddingResponse(
            embeddings=embeddings,
            model=data.get("model", model),
            total_tokens=usage.get("total_tokens", 0),
            dimensions=dimensions,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
