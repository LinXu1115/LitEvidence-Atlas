"""校准原料抽取(只读;§6 反馈机制的\"原料 = review_record\")。

从 review_record + 既有表里取出校准引擎所需的标签/文本/分级对/裁决序列。全部只读、领域无关
(只认结构化裁决与状态,不认领域词)。无对应数据时返回空,让上游建议自然为空(诚实降级)。
"""

from __future__ import annotations

from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from litkb.models.tables import Claim, Document, ReviewRecord

_RESOLVING = ("accept", "reject", "edit")


def relevance_label_pairs(session: Session) -> list[tuple[float, bool]]:
    """被人审过的文档 → ``(粗筛分数, 人审是否相关)``;供阈值校准 PR 曲线。

    人审标签:accept=相关、reject=不相关(edit 语义模糊,略去)。同一文档多条裁决取最新
    (id 最大)。仅纳入有 relevance_score 的文档。
    """
    reviews = session.execute(
        select(ReviewRecord.target_id, ReviewRecord.verdict)
        .where(
            ReviewRecord.target_type == "document",
            ReviewRecord.verdict.in_(("accept", "reject")),
        )
        .order_by(ReviewRecord.id)
    ).all()
    verdict_by_doc = {tid: v for tid, v in reviews}  # 后到(id 大)覆盖,即取最新
    if not verdict_by_doc:
        return []
    rows = session.execute(
        select(Document.id, Document.relevance_score).where(
            Document.id.in_(verdict_by_doc), Document.relevance_score.is_not(None)
        )
    ).all()
    return [(score, verdict_by_doc[did] == "accept") for did, score in rows]


def reclassified_texts(session: Session) -> list[str]:
    """被人工 accept(改判为相关)的文档标题;供术语挖掘的正例文本。"""
    ids = session.scalars(
        select(ReviewRecord.target_id).where(
            ReviewRecord.target_type == "document", ReviewRecord.verdict == "accept"
        )
    ).all()
    if not ids:
        return []
    titles = session.scalars(
        select(Document.title).where(
            Document.id.in_(set(ids)), Document.title.is_not(None)
        )
    ).all()
    return [t for t in titles if t]


def overturn_verdicts(session: Session) -> list[str]:
    """全部裁决性裁决(accept/reject/edit)序列;供漂移监控算改判率。"""
    return list(
        session.scalars(
            select(ReviewRecord.verdict).where(ReviewRecord.verdict.in_(_RESOLVING))
        ).all()
    )


def grade_pairs(session: Session, *, tier_field: str = "evidence_tier") -> list[tuple[str, str]]:
    """``(自动分级, 人审分级)`` 对(尽力而为);供分级混淆矩阵。

    从 edit 裁决的 corrected_payload 里取人审分级(键 ``tier_field``),与对象当前自动分级配对
    (claim→aggregate_tier、document→evidence_tier)。无此类数据 → 空。
    """
    recs = session.execute(
        select(
            ReviewRecord.target_type, ReviewRecord.target_id,
            ReviewRecord.corrected_payload,
        ).where(
            ReviewRecord.verdict == "edit",
            ReviewRecord.corrected_payload.is_not(None),
        )
    ).all()
    pairs: list[tuple[str, str]] = []
    for tt, tid, payload in recs:
        human = (payload or {}).get(tier_field)
        if not human:
            continue
        auto = None
        if tt == "claim":
            obj = session.get(Claim, tid)
            auto = obj.aggregate_tier if obj else None
        elif tt == "document":
            obj = session.get(Document, tid)
            auto = obj.evidence_tier if obj else None
        if auto:
            pairs.append((auto, human))
    return pairs


def corrected_extractions(session: Session) -> list[dict]:
    """edit 裁决在提取项上留下的修正 payload;供 few-shot 示例库更新。"""
    payloads = session.scalars(
        select(ReviewRecord.corrected_payload).where(
            and_(
                ReviewRecord.target_type == "extraction",
                ReviewRecord.verdict == "edit",
                ReviewRecord.corrected_payload.is_not(None),
            )
        )
    ).all()
    return [p for p in payloads if p]
