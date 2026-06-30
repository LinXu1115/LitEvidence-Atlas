"""LLM / Embedding 响应缓存(Tip 7:同输入同 prompt 命中缓存)。

缓存键 = SHA256(model + messages/texts + temperature + json_mode)。
后端用 ``diskcache``(W1 已锁定),键值对存储,支持 TTL。

设计取舍:
- 只缓存**成功**响应;异常不缓存。
- temperature > 0 的请求**不缓存**(非确定性输出缓存无意义)。
- 缓存粒度为完整响应 JSON;不做部分缓存。
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from litkb.llm.types import EmbeddingRequest, LLMRequest

logger = logging.getLogger(__name__)


def _stable_json(obj: Any) -> str:
    """确定性 JSON 序列化(排序键、无空白)。"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def make_llm_cache_key(request: LLMRequest) -> str:
    """LLM 请求 → 缓存键。"""
    payload = _stable_json({
        "m": request.model or "",
        "msg": request.messages,
        "t": request.temperature,
        "j": request.json_mode,
        "mt": request.max_tokens,
    })
    return "llm:" + hashlib.sha256(payload.encode()).hexdigest()


def make_embedding_cache_key(request: EmbeddingRequest) -> str:
    """Embedding 请求 → 缓存键(文本排序后哈希)。"""
    payload = _stable_json({
        "m": request.model or "",
        "d": request.dimensions,
        "texts": sorted(request.texts),
    })
    return "emb:" + hashlib.sha256(payload.encode()).hexdigest()


class ResponseCache:
    """diskcache 封装;可 disable(cache_dir=None 时为无操作模式)。

    Args:
        cache_dir: 缓存目录;``None`` 表示禁用缓存。
        default_ttl: 默认过期时间(秒);``None`` 表示永不过期。
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        *,
        default_ttl: int | None = None,
    ):
        self._ttl = default_ttl
        self._cache: Any = None  # diskcache.Cache | None

        if cache_dir is not None:
            try:
                import diskcache

                self._cache = diskcache.Cache(str(cache_dir))
                logger.debug("ResponseCache: 启用 diskcache @ %s", cache_dir)
            except Exception:  # noqa: BLE001
                logger.warning("ResponseCache: diskcache 初始化失败,缓存已禁用", exc_info=True)

    @property
    def enabled(self) -> bool:
        return self._cache is not None

    def get(self, key: str) -> str | None:
        """命中返回缓存值(JSON 字符串);未命中返回 None。"""
        if self._cache is None:
            return None
        try:
            value = self._cache.get(key)
            if value is not None:
                logger.debug("ResponseCache HIT: %s", key[:24])
            return value
        except Exception:  # noqa: BLE001
            logger.warning("ResponseCache.get 异常", exc_info=True)
            return None

    def set(self, key: str, value: str, *, ttl: int | None = None) -> None:
        """写入缓存。"""
        if self._cache is None:
            return
        try:
            expire = ttl if ttl is not None else self._ttl
            self._cache.set(key, value, expire=expire)
            logger.debug("ResponseCache SET: %s", key[:24])
        except Exception:  # noqa: BLE001
            logger.warning("ResponseCache.set 异常", exc_info=True)

    def close(self) -> None:
        if self._cache is not None:
            try:
                self._cache.close()
            except Exception:  # noqa: BLE001
                pass
