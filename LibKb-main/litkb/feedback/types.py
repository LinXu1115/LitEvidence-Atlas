"""校准建议与报告的数据载体(§6 反馈改进机制;§11 W23/W24)。

`Suggestion` 是校准引擎产出的统一货币:既能渲染成可读 diff 给维护者看,也能(对可落库的
三种 kind)写入 `feedback_event`、并在批准后写回 Domain Pack。纯数据、领域无关。
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: 可落库为 feedback_event 的 kind(受 DB CHECK 约束,见 tables.FEEDBACK_KINDS)。
PERSISTED_KINDS = ("threshold_adjust", "term_suggest", "fewshot_add")
#: 仅作为报告呈现的建议(无对应 feedback_event 枚举,纯告警/提示)。
ADVISORY_KINDS = ("hints", "drift")


@dataclass(frozen=True)
class Suggestion:
    """一条校准建议。

    Attributes:
        kind: threshold_adjust / term_suggest / fewshot_add / hints / drift。
        title: 一句话摘要。
        current / proposed: 现值与建议值的可读表示(供 diff 呈现)。
        rationale: 依据说明。
        evidence: 支撑数字 / 样本(指标、计数、示例)。
        payload: 机器载荷(落库到 feedback_event.payload,并供批准后 apply)。
        appliable: 是否支持\"批准 → 写回 Domain Pack\"(threshold/term/fewshot 为 True)。
    """

    kind: str
    title: str
    current: str = ""
    proposed: str = ""
    rationale: str = ""
    evidence: dict = field(default_factory=dict)
    payload: dict = field(default_factory=dict)
    appliable: bool = False


@dataclass(frozen=True)
class CalibrationReport:
    """一次校准运行的产出。"""

    n_records: int
    suggestions: tuple[Suggestion, ...] = ()
    metrics: dict = field(default_factory=dict)

    def persistable(self) -> tuple[Suggestion, ...]:
        """可落库的建议(kind ∈ PERSISTED_KINDS)。"""
        return tuple(s for s in self.suggestions if s.kind in PERSISTED_KINDS)
