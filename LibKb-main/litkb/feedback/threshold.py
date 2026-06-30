"""阈值校准(§6 A;§11 W23)。

用人审标签(in-scope / out-of-scope)重算粗筛分数的 PR 曲线,在候选阈值里挑一个最优的
(默认最大化 F1),作为 `scoring.yaml` 的 `stages.rule_stage.pass_threshold` 新建议。纯函数、
仅 stdlib、领域无关(只吃 [(score, 人审是否相关)] 对)。
"""

from __future__ import annotations

from litkb.feedback.types import Suggestion


def pr_curve(labeled: list[tuple[float, bool]]) -> list[dict]:
    """对 ``[(score, is_relevant)]`` 在每个候选阈值算 precision/recall/f1。

    预测口径:``score >= threshold`` 记为\"判定相关\"。候选阈值取所有出现过的分数
    (各分数自身作为阈值即可遍历所有切点)。返回按阈值升序的指标列表。
    """
    if not labeled:
        return []
    total_pos = sum(1 for _, y in labeled if y)
    out: list[dict] = []
    for thr in sorted({s for s, _ in labeled}):
        tp = sum(1 for s, y in labeled if s >= thr and y)
        fp = sum(1 for s, y in labeled if s >= thr and not y)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / total_pos if total_pos else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        out.append(
            {
                "threshold": thr, "precision": precision, "recall": recall,
                "f1": f1, "n_pred_pos": tp + fp,
            }
        )
    return out


def suggest_threshold(
    labeled: list[tuple[float, bool]],
    current: float,
    *,
    min_pairs: int = 10,
    min_gain: float = 0.01,
) -> Suggestion | None:
    """挑选最大化 F1 的阈值;不足量或无明显增益则返回 None(不建议改动)。

    Args:
        labeled: ``[(粗筛分数, 人审是否相关)]``。
        current: 现行 pass_threshold。
        min_pairs: 少于该对数视为样本不足,不建议。
        min_gain: 最优 F1 相对\"现行阈值处 F1\"的最小提升,否则不建议。
    """
    if len(labeled) < min_pairs:
        return None
    curve = pr_curve(labeled)
    if not curve:
        return None
    # 现行阈值处的 F1(用 >= current 的口径在数据上估一遍)
    base = _f1_at(labeled, current)
    # 选 F1 最大者;并列取更接近现值的,避免无谓抖动。
    best = max(curve, key=lambda r: (r["f1"], -abs(r["threshold"] - current)))
    if best["f1"] - base < min_gain or abs(best["threshold"] - current) < 1e-9:
        return None
    return Suggestion(
        kind="threshold_adjust",
        title=f"粗筛阈值 {current:.3f} → {best['threshold']:.3f}",
        current=f"{current:.3f}", proposed=f"{best['threshold']:.3f}",
        rationale=(
            f"在 {len(labeled)} 条人审标签上,阈值 {best['threshold']:.3f} 的 F1="
            f"{best['f1']:.3f}(P={best['precision']:.3f} R={best['recall']:.3f}),"
            f"优于现行处 F1={base:.3f}。"
        ),
        evidence={
            "n_pairs": len(labeled), "f1_current": round(base, 4),
            "f1_proposed": round(best["f1"], 4),
            "precision": round(best["precision"], 4),
            "recall": round(best["recall"], 4),
        },
        payload={
            "pass_threshold": best["threshold"],
            "history_entry": {
                "from": current, "to": best["threshold"],
                "f1": round(best["f1"], 4), "n_pairs": len(labeled),
            },
        },
        appliable=True,
    )


def _f1_at(labeled: list[tuple[float, bool]], thr: float) -> float:
    total_pos = sum(1 for _, y in labeled if y)
    tp = sum(1 for s, y in labeled if s >= thr and y)
    fp = sum(1 for s, y in labeled if s >= thr and not y)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / total_pos if total_pos else 0.0
    return (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
