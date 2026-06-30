"""校准编排(§6;§11 W23/W24)。

把只读抽取(data)喂给各纯引擎(threshold/terms/grading/fewshot)装成 `CalibrationReport`;
可把可落库建议写入 `feedback_event`(applied=False);批准某条后写回 Domain Pack(版本号 +1)
并置 applied=True。**不自动改配置**——一切经\"建议 → 人批 → 应用\"(Tip 5)。领域无关。
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from litkb.feedback import data, packio
from litkb.feedback.fewshot import suggest_fewshot
from litkb.feedback.grading import drift_alert, suggest_hints
from litkb.feedback.terms import mine_terms
from litkb.feedback.threshold import suggest_threshold
from litkb.feedback.types import CalibrationReport, Suggestion
from litkb.models.tables import FeedbackEvent


def _glossary_terms(pack) -> set[str]:
    out: set[str] = set()
    for term in pack.glossary.terms:
        out.add(term.canonical.lower())
        out.update(a.lower() for a in term.aliases)
    return out


def run_calibration(session: Session, pack, *, min_records: int = 20) -> CalibrationReport:
    """跑 A/B/C/D/E 五项校准,产出报告(不落库、不改配置)。"""
    verdicts = data.overturn_verdicts(session)
    suggestions: list[Suggestion] = []

    rel_pairs = data.relevance_label_pairs(session)
    thr = suggest_threshold(rel_pairs, pack.scoring.stages.rule_stage.pass_threshold)
    if thr:
        suggestions.append(thr)

    suggestions.extend(
        mine_terms(data.reclassified_texts(session), _glossary_terms(pack))
    )

    suggestions.extend(suggest_hints(data.grade_pairs(session)))

    drift = drift_alert(verdicts)
    if drift:
        suggestions.append(drift)

    schema_id = pack.evidence_tiers.aggregation.claim_schema or "claim.v1"
    fs = suggest_fewshot(
        [], data.corrected_extractions(session), schema_id=schema_id
    )
    if fs:
        suggestions.append(fs)

    return CalibrationReport(
        n_records=len(verdicts),
        suggestions=tuple(suggestions),
        metrics={
            "n_relevance_pairs": len(rel_pairs),
            "n_reclassified_docs": len(data.reclassified_texts(session)),
            "min_records": min_records,
            "enough_records": len(verdicts) >= min_records,
        },
    )


def record_suggestions(session: Session, report: CalibrationReport) -> list[FeedbackEvent]:
    """把可落库建议(threshold/term/fewshot)写成 feedback_event(applied=False)。"""
    events: list[FeedbackEvent] = []
    for s in report.persistable():
        event = FeedbackEvent(
            kind=s.kind, payload={**s.payload, "title": s.title}, applied=False
        )
        session.add(event)
        events.append(event)
    session.flush()
    return events


def approve_and_apply(
    session: Session, pack_dir: str, feedback_event_id: int
) -> dict:
    """批准一条 feedback_event:写回 Domain Pack(版本号 +1)+ 置 applied=True。

    Raises:
        ValueError: 事件不存在 / 已应用 / kind 不可应用。
    """
    event = session.get(FeedbackEvent, feedback_event_id)
    if event is None:
        raise ValueError(f"feedback_event #{feedback_event_id} 不存在")
    if event.applied:
        raise ValueError(f"feedback_event #{feedback_event_id} 已应用过")
    result = packio.apply_suggestion_to_pack(
        pack_dir, kind=event.kind, payload=event.payload
    )
    event.applied = True
    session.flush()
    return {**result, "feedback_event_id": feedback_event_id, "kind": event.kind}


def render_report(report: CalibrationReport) -> str:
    """把报告渲染成可读 diff 文本(CLI/UI 用)。"""
    lines = [f"校准报告:基于 {report.n_records} 条人审记录"]
    if not report.metrics.get("enough_records", True):
        need = report.metrics.get("min_records", 20)
        lines.append(f"  注意:记录不足(建议 ≥{need} 条),结论参考性有限。")
    if not report.suggestions:
        lines.append("  暂无建议(数据不足或现状已较优)。")
        return "\n".join(lines)
    lines.append(f"  共 {len(report.suggestions)} 条建议:")
    for i, s in enumerate(report.suggestions, 1):
        flag = "可应用" if s.appliable else "告警"
        lines.append(f"  [{i}] ({s.kind} · {flag}) {s.title}")
        if s.current or s.proposed:
            lines.append(f"        {s.current}  →  {s.proposed}")
        if s.rationale:
            lines.append(f"        依据:{s.rationale}")
    return "\n".join(lines)
