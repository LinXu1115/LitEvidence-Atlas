"""审核动作落库(§5 ⑩ / §11 W21:accept/reject/edit/defer → review_record + 状态副作用)。

每个动作都写一条 ``review_record``(reviewer / verdict / corrected_payload / note);裁决性动作
(accept/reject/edit)同时回写被审对象的状态,使其离开队列:

  - extraction: accept→accepted / reject→rejected / edit→edited(并落地 corrected_payload)
  - entity:     accept→confirmed(候选实体确认后方可被 claim 引用,§5 ⑥ human_confirm)
  - document:   accept→in_scope / reject→out_of_scope(borderline 裁决)
  - claim:      accept→conflicted=false(冲突已裁决)

``defer`` 仅记录、不改状态(留在队列)。校验在触库前完成(未知 verdict / edit 缺修正值 →
ValueError)。领域无关。
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from litkb.models.tables import Claim, Document, Entity, Extraction, ReviewRecord
from litkb.review.queue import RESOLVING_VERDICTS, VERDICTS

_EXTRACTION_STATUS = {"accept": "accepted", "reject": "rejected", "edit": "edited"}


def _apply_side_effect(
    session: Session, target_type: str, target_id: int, verdict: str,
    corrected_payload: dict | None,
) -> None:
    if target_type == "extraction":
        ext = session.get(Extraction, target_id)
        if ext is not None:
            ext.status = _EXTRACTION_STATUS[verdict]
            if verdict == "edit" and corrected_payload:
                ext.payload = corrected_payload
    elif target_type == "entity":
        ent = session.get(Entity, target_id)
        if ent is not None and verdict == "accept":
            ent.status = "confirmed"
    elif target_type == "document":
        doc = session.get(Document, target_id)
        if doc is not None and verdict in ("accept", "reject"):
            doc.relevance_label = "in_scope" if verdict == "accept" else "out_of_scope"
    elif target_type == "claim":
        claim = session.get(Claim, target_id)
        if claim is not None and verdict == "accept":
            claim.conflicted = False


def record_review(
    session: Session,
    *,
    target_type: str,
    target_id: int,
    verdict: str,
    reviewer: str | None = None,
    corrected_payload: dict | None = None,
    note: str | None = None,
    apply_side_effects: bool = True,
) -> ReviewRecord:
    """记录一次审核裁决并(可选)回写对象状态。

    Args:
        session: 数据库会话。
        target_type / target_id: 多态定位(与队列项一致)。
        verdict: accept / reject / edit / defer 之一。
        reviewer / note: 审核者与备注。
        corrected_payload: edit 必填的修正值(也会落地到 extraction.payload)。
        apply_side_effects: 是否对裁决性动作回写对象状态(默认 True)。

    Returns:
        已 flush 的 :class:`ReviewRecord`。

    Raises:
        ValueError: 未知 verdict;或 edit 未给 corrected_payload。
    """
    if verdict not in VERDICTS:
        raise ValueError(f"未知 verdict {verdict!r};可选 {VERDICTS}")
    if verdict == "edit" and not corrected_payload:
        raise ValueError("edit 动作必须提供 corrected_payload(修正值)")

    rec = ReviewRecord(
        target_type=target_type, target_id=target_id, reviewer=reviewer,
        verdict=verdict, corrected_payload=corrected_payload, note=note,
    )
    session.add(rec)
    if apply_side_effects and verdict in RESOLVING_VERDICTS:
        _apply_side_effect(session, target_type, target_id, verdict, corrected_payload)
    session.flush()
    return rec
