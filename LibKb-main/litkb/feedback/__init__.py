"""litkb.feedback —— 校准引擎 Calibrator(W23/W24;§6 反馈改进机制)。

公开接口(领域无关,可被 CLI 与 UI 复用):
    编排(需 DB session + 已加载的 DomainPack):
        run_calibration(session, pack, *, min_records) -> CalibrationReport
        record_suggestions(session, report) -> list[FeedbackEvent]   # 落库 applied=False
        approve_and_apply(session, pack_dir, feedback_event_id) -> dict  # 写回包 + 版本+1
        render_report(report) -> str                                 # 可读 diff 文本
    纯引擎(无 DB,易测):
        W23-A suggest_threshold / pr_curve        阈值校准(PR 曲线)
        W23-B mine_terms / tokenize               术语挖掘(DF 差分 → glossary 建议)
        W24-C suggest_fewshot / update_fewshots   few-shot 示例库更新
        W24-D suggest_hints / confusion_matrix     分级混淆矩阵 → hints(告警类)
        W24-E drift_alert / reclassification_rate  漂移监控(告警类)
    写回:
        apply_suggestion_to_pack(pack_dir, *, kind, payload) -> dict
    数据类型:
        Suggestion / CalibrationReport / PERSISTED_KINDS / ADVISORY_KINDS

设计底线(Tip 5):反馈不自动改系统,一切经\"建议 → 人批 → 版本号 +1\"。可落库的 kind 仅
threshold_adjust / term_suggest / fewshot_add(受 DB CHECK 约束);hints / drift 仅报告呈现。
"""

from litkb.feedback.calibrate import (
    approve_and_apply,
    record_suggestions,
    render_report,
    run_calibration,
)
from litkb.feedback.fewshot import suggest_fewshot, update_fewshots
from litkb.feedback.grading import (
    confusion_matrix,
    drift_alert,
    reclassification_rate,
    suggest_hints,
)
from litkb.feedback.packio import apply_suggestion_to_pack, payload_problem
from litkb.feedback.terms import mine_terms, tokenize
from litkb.feedback.threshold import pr_curve, suggest_threshold
from litkb.feedback.types import (
    ADVISORY_KINDS,
    PERSISTED_KINDS,
    CalibrationReport,
    Suggestion,
)

__all__ = [
    "ADVISORY_KINDS",
    "PERSISTED_KINDS",
    "CalibrationReport",
    "Suggestion",
    "apply_suggestion_to_pack",
    "approve_and_apply",
    "confusion_matrix",
    "drift_alert",
    "mine_terms",
    "payload_problem",
    "pr_curve",
    "reclassification_rate",
    "record_suggestions",
    "render_report",
    "run_calibration",
    "suggest_fewshot",
    "suggest_hints",
    "suggest_threshold",
    "tokenize",
    "update_fewshots",
]
