"""成本统计器:per-model token 计数与汇总(Tip 7 成本控制)。

所有 LLM / Embedding 调用经过 :class:`~litkb.llm.client.LLMClient` /
:class:`~litkb.llm.client.EmbeddingClient` 时自动 ``record``。
``summary()`` 生成 :class:`~litkb.llm.types.CostSummary`,
供 ``litkb llm-smoke`` 和 pipeline 结束时打印。

本窗口不实现单价计费(各厂商定价频繁变动,维护成本高);
只统计 token 数——用户拿 token 数自己算成本足矣。
"""

from __future__ import annotations

import threading

from litkb.llm.types import CostSummary, ModelUsage, UsageRecord


class CostTracker:
    """线程安全的 token 用量统计器。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[UsageRecord] = []

    def record(self, usage: UsageRecord) -> None:
        """记录一次调用。"""
        with self._lock:
            self._records.append(usage)

    def summary(self) -> CostSummary:
        """生成累计摘要。"""
        with self._lock:
            records = list(self._records)

        models: dict[str, ModelUsage] = {}
        total_calls = 0
        cached_calls = 0
        total_in = 0
        total_out = 0

        for r in records:
            total_calls += 1
            total_in += r.input_tokens
            total_out += r.output_tokens
            if r.cached:
                cached_calls += 1

            mu = models.get(r.model)
            if mu is None:
                mu = ModelUsage()
                models[r.model] = mu
            mu.calls += 1
            mu.input_tokens += r.input_tokens
            mu.output_tokens += r.output_tokens
            if r.cached:
                mu.cached_calls += 1

        return CostSummary(
            total_calls=total_calls,
            cached_calls=cached_calls,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            models=models,
        )

    def reset(self) -> None:
        """清空记录(测试用)。"""
        with self._lock:
            self._records.clear()
