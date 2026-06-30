"""Few-shot 示例库更新(§6 C;§11 W24)。

把\"人工修正过的高质量提取样本\"并入示例库,并淘汰最旧的以保持示例数恒定(prompt 长度稳定)。
纯函数、领域无关(示例就是 dict;按可配置 key 去重)。注:示例库目前尚未接入 prompt 渲染
(extraction.j2 还没引用),故 fewshot_add 的 apply 写入 ``fewshots/<schema>.json`` 作为存储,
其溯源依赖 feedback_event 日志,而非版本号(few-shot 非 VersionedConfig)。
"""

from __future__ import annotations

from litkb.feedback.types import Suggestion


def update_fewshots(
    current: list[dict],
    corrected: list[dict],
    *,
    max_examples: int = 8,
    key: str = "source_span",
) -> dict:
    """并入新样本并按 ``max_examples`` 截断(淘汰最旧的在前者)。

    Returns:
        {"examples": 新表, "added": 实际新增, "evicted": 被淘汰}。
    """
    seen = {e.get(key) for e in current}
    added = [e for e in corrected if e.get(key) not in seen and e.get(key) is not None]
    merged = current + added
    evicted: list[dict] = []
    if len(merged) > max_examples:
        cut = len(merged) - max_examples
        evicted = merged[:cut]
        merged = merged[cut:]
    return {"examples": merged, "added": added, "evicted": evicted}


def suggest_fewshot(
    current: list[dict],
    corrected: list[dict],
    *,
    schema_id: str,
    max_examples: int = 8,
    key: str = "source_span",
) -> Suggestion | None:
    """无新增则 None;否则产出 fewshot_add 建议(payload 含完整新表与新增项)。"""
    result = update_fewshots(current, corrected, max_examples=max_examples, key=key)
    if not result["added"]:
        return None
    n_add, n_evict = len(result["added"]), len(result["evicted"])
    return Suggestion(
        kind="fewshot_add",
        title=f"{schema_id} few-shot +{n_add}(淘汰 {n_evict},共 {len(result['examples'])})",
        current=f"{len(current)} 例", proposed=f"{len(result['examples'])} 例",
        rationale="把人工修正过的高质量提取样本并入示例库,淘汰最旧者以稳定 prompt 长度。",
        evidence={"added": n_add, "evicted": n_evict, "total": len(result["examples"])},
        payload={"schema_id": schema_id, "examples": result["examples"]},
        appliable=True,
    )
