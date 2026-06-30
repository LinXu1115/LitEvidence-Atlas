"""回归评估指标(§11 W25)。纯函数、领域无关。

relevance 用二分类 precision/recall/f1/accuracy;grading 用整体准确率 + 混淆矩阵。
"""

from __future__ import annotations

from collections import Counter


def binary_prf(y_true: list[bool], y_pred: list[bool]) -> dict:
    """二分类(正类=True)的 P/R/F1/accuracy 及 tp/fp/fn/tn/n。空输入返回 n=0。"""
    n = len(y_true)
    if n == 0:
        return {"n": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0,
                "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if p and not t)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and not p)
    tn = n - tp - fp - fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "n": n, "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(f1, 4), "accuracy": round((tp + tn) / n, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def label_accuracy(pairs: list[tuple[str, str]]) -> dict:
    """多类 ``(gold, pred)`` 的整体准确率 + 混淆矩阵。空输入返回 n=0。"""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "confusion": {}}
    correct = sum(1 for g, p in pairs if g == p)
    confusion = {f"{g}->{p}": c for (g, p), c in Counter(pairs).items()}
    return {"n": n, "accuracy": round(correct / n, 4), "confusion": confusion}
