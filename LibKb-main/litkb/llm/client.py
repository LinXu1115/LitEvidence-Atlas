"""LLM / Embedding 门面客户端。

组装 provider + retry + cache + cost tracking + JSON 模式校验。
上层 pipeline(W9 Score / W12 Extract / W16 Grade)只与本模块交互,
不直接接触 provider 或缓存。

JSON 稳定性三件套(Tip 2):
1. temperature=0(调用方通过 LLMRequest 设置);
2. json_mode=True → provider 开启 response_format;
3. 本地 jsonschema 校验 + 失败自动重试(附错误信息)。

重试策略:
- 通信级重试(tenacity):针对 LLMProviderError,指数退避,max_retries 次;
- JSON 校验重试(本模块):校验失败 → 把错误信息追加进 messages 再调 provider,
  最多 json_max_retries 次;超限抛 LLMJsonValidationError。
"""

from __future__ import annotations

import json
import logging

import jsonschema as js
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from litkb.llm.cache import (
    ResponseCache,
    make_embedding_cache_key,
    make_llm_cache_key,
)
from litkb.llm.cost import CostTracker
from litkb.llm.errors import (
    LLMJsonValidationError,
    LLMProviderError,
)
from litkb.llm.types import (
    CostSummary,
    EmbeddingRequest,
    EmbeddingResponse,
    LLMRequest,
    LLMResponse,
    UsageRecord,
)

logger = logging.getLogger(__name__)


class LLMClient:
    """LLM 补全门面。

    Args:
        provider: 实际后端(OpenAICompatProvider / MockLLMProvider …)。
        cache: 响应缓存;``None`` 表示不缓存。
        cost_tracker: 成本统计器。
        max_retries: 通信失败最大重试次数(不含首次)。
        json_max_retries: JSON 校验失败最大重试次数(不含首次)。
    """

    def __init__(
        self,
        provider,
        *,
        cache: ResponseCache | None = None,
        cost_tracker: CostTracker | None = None,
        max_retries: int = 2,
        json_max_retries: int = 2,
    ):
        self._provider = provider
        self._cache = cache
        self._cost = cost_tracker or CostTracker()
        self._max_retries = max_retries
        self._json_max_retries = json_max_retries

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def complete(self, request: LLMRequest) -> LLMResponse:
        """执行补全(带缓存 + 重试 + 成本记录)。"""
        # 缓存查询(temperature > 0 不缓存)
        cache_key = None
        if self._cache and self._cache.enabled and request.temperature == 0:
            cache_key = make_llm_cache_key(request)
            cached = self._cache.get(cache_key)
            if cached is not None:
                resp = LLMResponse.model_validate_json(cached)
                resp.cached = True
                self._record_usage(resp)
                return resp

        # 带重试的 provider 调用
        resp = self._complete_with_retry(request)

        # 缓存写入
        if cache_key is not None and self._cache:
            self._cache.set(cache_key, resp.model_dump_json())

        self._record_usage(resp)
        return resp

    def complete_json(
        self, request: LLMRequest, schema: dict | None = None
    ) -> tuple[LLMResponse, dict]:
        """补全 + JSON 解析 + 可选 schema 校验(Tip 2 三件套)。

        Args:
            request: 必须 ``json_mode=True``。
            schema: 可选 JSON Schema;不为 None 时做本地校验,
                失败自动重试(附错误信息)。

        Returns:
            (response, parsed_json) 元组。

        Raises:
            LLMJsonValidationError: 达到重试上限仍 JSON 解析失败或 schema 校验失败。
            LLMProviderError: provider 层调用重试耗尽后向上传播。
        """
        effective_schema = schema or request.json_schema
        messages = list(request.messages)
        last_content = ""
        all_errors: list[str] = []

        for attempt in range(1 + self._json_max_retries):
            current_request = request.model_copy(update={"messages": messages})
            resp = self.complete(current_request)
            last_content = resp.content

            # 解析 JSON
            try:
                parsed = json.loads(resp.content)
            except json.JSONDecodeError as exc:
                error_msg = f"JSON 解析失败:{exc}"
                all_errors.append(error_msg)
                if attempt < self._json_max_retries:
                    messages = list(request.messages) + [
                        {"role": "assistant", "content": resp.content},
                        {"role": "user", "content": (
                            f"你的回复不是合法 JSON:{error_msg}。"
                            "请只输出合法 JSON,不要包含其他文本。"
                        )},
                    ]
                    continue
                raise LLMJsonValidationError(
                    f"JSON 解析失败(已重试 {attempt} 次)",
                    attempts=attempt + 1,
                    validation_errors=all_errors,
                    last_content=last_content,
                ) from exc

            # Schema 校验
            if effective_schema is not None:
                errors = _validate_json_schema(parsed, effective_schema)
                if errors:
                    all_errors.extend(errors)
                    if attempt < self._json_max_retries:
                        messages = list(request.messages) + [
                            {"role": "assistant", "content": resp.content},
                            {"role": "user", "content": (
                                "你的 JSON 输出存在以下 schema 校验错误:\n"
                                + "\n".join(f"- {e}" for e in errors)
                                + "\n请修正后重新输出合法 JSON。"
                            )},
                        ]
                        continue
                    raise LLMJsonValidationError(
                        f"JSON Schema 校验失败(已重试 {attempt} 次)",
                        attempts=attempt + 1,
                        validation_errors=all_errors,
                        last_content=last_content,
                    )

            return resp, parsed

        # 理论上不会到这里,但 type checker 需要
        raise LLMJsonValidationError(  # pragma: no cover
            "JSON 校验重试耗尽",
            attempts=1 + self._json_max_retries,
            validation_errors=all_errors,
            last_content=last_content,
        )

    def summary(self) -> CostSummary:
        """返回当前成本统计摘要。"""
        return self._cost.summary()

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _complete_with_retry(self, request: LLMRequest) -> LLMResponse:
        """tenacity 重试包装。"""
        @retry(
            retry=retry_if_exception_type(LLMProviderError),
            stop=stop_after_attempt(1 + self._max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            reraise=True,
        )
        def _call():
            return self._provider.complete(request)

        try:
            return _call()
        except RetryError as exc:
            raise exc.last_attempt.result() from exc

    def _record_usage(self, resp: LLMResponse) -> None:
        self._cost.record(UsageRecord(
            model=resp.model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cached=resp.cached,
        ))


class EmbeddingClient:
    """Embedding 门面。

    Args:
        provider: 实际后端。
        cache: 响应缓存;``None`` 表示不缓存。
        cost_tracker: 成本统计器。
        max_retries: 通信失败最大重试次数。
    """

    def __init__(
        self,
        provider,
        *,
        cache: ResponseCache | None = None,
        cost_tracker: CostTracker | None = None,
        max_retries: int = 2,
        max_inputs: int = 25,
    ):
        self._provider = provider
        self._cache = cache
        self._cost = cost_tracker or CostTracker()
        self._max_retries = max_retries
        # 部分供应商(如 Qwen/DashScope embedding)单次请求最多 25 条 input。
        # 超过上限时在客户端透明分批,合并为单个 EmbeddingResponse,
        # 这样 chunk / normalize 等调用方无需各自处理批量上限。
        self._max_inputs = max(1, int(max_inputs))

    def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """执行嵌入(带缓存 + 重试 + 成本记录)。

        当 ``request.texts`` 超过 ``max_inputs`` 时,自动按 ``max_inputs``
        分批请求并合并结果,顺序与输入一致。
        """
        if len(request.texts) > self._max_inputs:
            return self._embed_batched(request)
        return self._embed_one(request)

    def _embed_batched(self, request: EmbeddingRequest) -> EmbeddingResponse:
        texts = request.texts
        step = self._max_inputs
        embeddings: list[list[float]] = []
        total_tokens = 0
        model = request.model or ""
        dimensions = 0
        all_cached = True
        for start in range(0, len(texts), step):
            sub = EmbeddingRequest(
                texts=texts[start : start + step],
                model=request.model,
                dimensions=request.dimensions,
            )
            resp = self._embed_one(sub)
            embeddings.extend(resp.embeddings)
            total_tokens += resp.total_tokens
            model = resp.model
            dimensions = resp.dimensions
            all_cached = all_cached and resp.cached
        return EmbeddingResponse(
            embeddings=embeddings,
            model=model,
            total_tokens=total_tokens,
            dimensions=dimensions,
            cached=all_cached,
        )

    def _embed_one(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """单批(≤ max_inputs)嵌入:缓存 + 重试 + 成本记录。"""
        cache_key = None
        if self._cache and self._cache.enabled:
            cache_key = make_embedding_cache_key(request)
            cached = self._cache.get(cache_key)
            if cached is not None:
                resp = EmbeddingResponse.model_validate_json(cached)
                resp.cached = True
                self._record_usage(resp)
                return resp

        resp = self._embed_with_retry(request)

        if cache_key is not None and self._cache:
            self._cache.set(cache_key, resp.model_dump_json())

        self._record_usage(resp)
        return resp

    def summary(self) -> CostSummary:
        return self._cost.summary()

    def _embed_with_retry(self, request: EmbeddingRequest) -> EmbeddingResponse:
        @retry(
            retry=retry_if_exception_type(LLMProviderError),
            stop=stop_after_attempt(1 + self._max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            reraise=True,
        )
        def _call():
            return self._provider.embed(request)

        try:
            return _call()
        except RetryError as exc:
            raise exc.last_attempt.result() from exc

    def _record_usage(self, resp: EmbeddingResponse) -> None:
        self._cost.record(UsageRecord(
            model=resp.model,
            input_tokens=resp.total_tokens,
            output_tokens=0,
            cached=resp.cached,
        ))


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _validate_json_schema(data: dict, schema: dict) -> list[str]:
    """用 jsonschema 校验,返回人类可读的错误列表(空 = 通过)。"""
    validator = js.Draft202012Validator(schema)
    errors = list(validator.iter_errors(data))
    return [
        f"{'.'.join(str(p) for p in e.absolute_path) or '<根>'}: {e.message}"
        for e in errors
    ]


def build_llm_client(
    *,
    provider,
    cache_dir=None,
    max_retries: int = 2,
    json_max_retries: int = 2,
    cost_tracker: CostTracker | None = None,
) -> LLMClient:
    """便利工厂:组装 LLMClient + cache + cost_tracker。"""
    cache = ResponseCache(cache_dir) if cache_dir else None
    tracker = cost_tracker or CostTracker()
    return LLMClient(
        provider,
        cache=cache,
        cost_tracker=tracker,
        max_retries=max_retries,
        json_max_retries=json_max_retries,
    )


def build_embedding_client(
    *,
    provider,
    cache_dir=None,
    max_retries: int = 2,
    cost_tracker: CostTracker | None = None,
) -> EmbeddingClient:
    """便利工厂:组装 EmbeddingClient + cache + cost_tracker。"""
    cache = ResponseCache(cache_dir) if cache_dir else None
    tracker = cost_tracker or CostTracker()
    return EmbeddingClient(
        provider,
        cache=cache,
        cost_tracker=tracker,
        max_retries=max_retries,
    )
