"""分级混淆矩阵 → hints 建议(§6 D)+ 漂移监控(§6 E);§11 W24。

两者都是纯函数、领域无关。hints 建议为**告警类**(无 feedback_event 枚举,仅报告呈现);
drift 同理。混淆矩阵吃 ``[(自动分级, 人审分级)]`` 对;漂移吃裁决序列(改判即 auto 被推翻)。
"""

from __future__ import annotations

from collections import Counter

from litkb.feedback.types import Suggestion

#: 视为\"推翻自动结果\"的裁决(reject/edit);accept 表示认可。
_OVERTURN = ("reject", "edit")


def confusion_matrix(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    """统计 ``(auto_tier, human_tier)`` 出现次数。"""
    return dict(Counter(pairs))


def suggest_hints(
    pairs: list[tuple[str, str]], *, min_count: int = 2, top_k: int = 5
) -> list[Suggestion]:
    """对高频错分单元(auto≠human)建议给\"正确等级\"补 classifier_hints(告警类)。"""
    cm = confusion_matrix(pairs)
    off = sorted(
        ((k, n) for k, n in cm.items() if k[0] != k[1] and n >= min_count),
        key=lambda kv: (-kv[1], kv[0]),
    )[:top_k]
    out: list[Suggestion] = []
    for (auto, human), n in off:
        out.append(
            Suggestion(
                kind="hints",
                title=f"分级易混:自动判 {auto} 实为 {human}(×{n})",
                current=f"auto={auto}", proposed=f"human={human}",
                rationale=(
                    f"{n} 次把应为 {human} 的证据自动判成 {auto};"
                    f"建议给 {human} 补充区分性 classifier_hints。"
                ),
                evidence={"auto": auto, "human": human, "count": n},
                payload={"tier": human, "confused_with": auto, "count": n},
                appliable=False,
            )
        )
    return out


def reclassification_rate(verdicts: list[str]) -> float:
    """裁决序列里被推翻(reject/edit)的占比;空序列返回 0。"""
    if not verdicts:
        return 0.0
    overturned = sum(1 for v in verdicts if v in _OVERTURN)
    return overturned / len(verdicts)


def drift_alert(
    verdicts: list[str], *, threshold: float = 0.30, min_records: int = 10
) -> Suggestion | None:
    """改判率超阈值则产出漂移告警(告警类);样本不足或未超阈值返回 None。"""
    if len(verdicts) < min_records:
        return None
    rate = reclassification_rate(verdicts)
    if rate <= threshold:
        return None
    return Suggestion(
        kind="drift",
        title=f"近期改判率偏高:{rate:.0%}",
        current=f"{rate:.0%}", proposed=f"≤ {threshold:.0%}",
        rationale=(
            f"近 {len(verdicts)} 条人审中 {rate:.0%} 推翻了自动结果(阈值 {threshold:.0%}),"
            f"可能存在漂移,建议复核近期配置与数据分布。"
        ),
        evidence={"rate": round(rate, 4), "n_records": len(verdicts),
                  "threshold": threshold},
        payload={"rate": round(rate, 4), "n_records": len(verdicts)},
        appliable=False,
    )
