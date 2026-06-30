"""留出集导出:从人审结果抽 golden 样本(§11 W25;只读 DB)。

relevance:有裁决性文档裁决的文档 → 金标 in_scope/out_of_scope(accept/reject),正文取其
chunk 拼接。grading:edit 裁决在 corrected_payload 里给出 tier 的文档 → 金标 tier,方法摘要取
chunk 拼接。领域无关;无数据则返回空。导出后由人复核增删,再纳入 tests/golden/。
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.eval.golden import GoldenRecord
from litkb.models.tables import Chunk, Document, ReviewRecord


def _body(session: Session, doc_id: int, limit: int) -> str:
    texts = session.scalars(
        select(Chunk.text).where(Chunk.document_id == doc_id).order_by(Chunk.order)
    ).all()
    return "\n".join(t for t in texts if t)[:limit]


def collect_golden_from_reviews(
    session: Session, *, kind: str = "relevance", body_chars: int = 2000,
    tier_field: str = "evidence_tier",
) -> list[GoldenRecord]:
    """从人审结果抽 golden 候选(kind=relevance|grading)。"""
    if kind == "relevance":
        reviews = session.execute(
            select(ReviewRecord.target_id, ReviewRecord.verdict)
            .where(
                ReviewRecord.target_type == "document",
                ReviewRecord.verdict.in_(("accept", "reject")),
            )
            .order_by(ReviewRecord.id)
        ).all()
        verdict_by_doc = {tid: v for tid, v in reviews}  # 取最新裁决
        if not verdict_by_doc:
            return []
        rows = session.execute(
            select(Document.id, Document.title).where(Document.id.in_(verdict_by_doc))
        ).all()
        out = []
        for doc_id, title in rows:
            gold = "in_scope" if verdict_by_doc[doc_id] == "accept" else "out_of_scope"
            out.append(
                GoldenRecord(
                    id=f"doc-{doc_id}", kind="relevance", gold=gold,
                    title=title or "", body=_body(session, doc_id, body_chars),
                )
            )
        return out

    if kind == "grading":
        recs = session.execute(
            select(ReviewRecord.target_type, ReviewRecord.target_id,
                   ReviewRecord.corrected_payload)
            .where(ReviewRecord.verdict == "edit",
                   ReviewRecord.corrected_payload.is_not(None))
        ).all()
        out = []
        for tt, tid, payload in recs:
            gold = (payload or {}).get(tier_field)
            if not gold or tt != "document":
                continue
            out.append(
                GoldenRecord(
                    id=f"doc-{tid}", kind="grading", gold=gold,
                    method_summary=_body(session, tid, body_chars),
                )
            )
        return out

    raise ValueError(f"未知 kind {kind!r}(应 relevance|grading)")
