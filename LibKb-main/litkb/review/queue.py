"""统一审核队列(派生视图)+ 出处高亮(§5 ⑩ / §11 W21)。

\"统一队列\"**不是新表**:§3 数据模型只有 9 张表,``review_record`` 已于 W3 落库。队列是对
既有表按各阶段\"待审\"判据做的**只读派生视图**——

  - 冲突声明      claim.conflicted = true            → reason="conflict"
  - 边界相关性    document.relevance_label = borderline → reason="borderline"
  - 候选实体      entity.status = candidate           → reason="candidate"
  - 低置信提取    extraction.status=auto 且 confidence<阈值 → reason="low_confidence"
  - 抽检样本      自动通过的提取项,按 review_sampling 分层抽中 → reason="sampled"

已有\"裁决性\"review_record(accept/reject/edit)的目标视为已结、移出队列;``defer`` 仅记录、
不结案(仍留在队列)。只读、不写库、领域无关(判据全是结构化状态,无领域词汇)。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.models.tables import Chunk, Claim, Document, Entity, Extraction, ReviewRecord
from litkb.review.sampling import effective_sample_rate, should_sample

#: 审核动作(§5 ⑩);RESOLVING 之外的 defer 仅记录不结案。
VERDICTS = ("accept", "reject", "edit", "defer")
RESOLVING_VERDICTS = ("accept", "reject", "edit")

#: 队列覆盖的多态目标类型。
REVIEW_TARGET_TYPES = ("claim", "document", "entity", "extraction")


@dataclass(frozen=True)
class QueueItem:
    """统一队列中的一条待审项(多态)。

    Attributes:
        target_type / target_id: 多态定位,与 review_record 对齐。
        reason: 进入队列的原因(conflict / borderline / candidate / low_confidence / sampled)。
        summary: 人类可读的一句话(声明 / 标题 / 实体名 / 片段)。
        payload: 结构化字段(供 edit 修正;提取项即其 payload)。
        source_span: 原文逐字片段(回溯与 UI 高亮的锚)。
        context_text: span 所在的更大文本(提取项为 chunk 正文),供高亮。
        section_path: 章节路径(若有)。
        confidence: 置信度(提取项)。
    """

    target_type: str
    target_id: int
    reason: str
    summary: str
    payload: dict = field(default_factory=dict)
    source_span: str | None = None
    context_text: str | None = None
    section_path: str | None = None
    confidence: float | None = None


def _resolved_targets(session: Session) -> set[tuple[str, int]]:
    """已被裁决(accept/reject/edit)的 (target_type, target_id) 集合 → 移出队列。"""
    rows = session.execute(
        select(ReviewRecord.target_type, ReviewRecord.target_id).where(
            ReviewRecord.verdict.in_(RESOLVING_VERDICTS)
        )
    ).all()
    return {(t, i) for t, i in rows}


def _truncate(text: str | None, n: int = 120) -> str:
    if not text:
        return ""
    return text if len(text) <= n else text[: n - 1] + "…"


def build_queue(
    session: Session,
    *,
    target_types: tuple[str, ...] | None = None,
    confidence_threshold: float | None = None,
    include_sampled: bool = False,
    sample_rate: float = 0.0,
    limit: int | None = None,
) -> list[QueueItem]:
    """构建统一审核队列(只读)。

    Args:
        session: 数据库会话(只读)。
        target_types: 只取这些类型(\"分 tab\");None → 全部 :data:`REVIEW_TARGET_TYPES`。
        confidence_threshold: 提取项低置信判据阈值;None → 跳过\"低置信提取\"类目。
        include_sampled: 是否把自动通过的提取项按抽样比率纳入(reason="sampled")。
        sample_rate: 抽检基准比率(经 review_sampling.extraction);分层缩放见 sampling 模块。
        limit: 返回上限;None → 全部。

    Returns:
        按类型顺序(claim/document/entity/extraction)拼接的 :class:`QueueItem` 列表,
        已剔除被裁决项。
    """
    types = target_types or REVIEW_TARGET_TYPES
    resolved = _resolved_targets(session)
    out: list[QueueItem] = []

    def _pending(tt: str, tid: int) -> bool:
        return (tt, tid) not in resolved

    if "claim" in types:
        for c in session.scalars(
            select(Claim).where(Claim.conflicted.is_(True)).order_by(Claim.id)
        ).all():
            if _pending("claim", c.id):
                out.append(
                    QueueItem(
                        target_type="claim", target_id=c.id, reason="conflict",
                        summary=_truncate(c.statement),
                        payload={
                            "statement": c.statement, "direction": c.direction,
                            "aggregate_tier": c.aggregate_tier,
                        },
                    )
                )

    if "document" in types:
        for d in session.scalars(
            select(Document)
            .where(Document.relevance_label == "borderline")
            .order_by(Document.id)
        ).all():
            if _pending("document", d.id):
                out.append(
                    QueueItem(
                        target_type="document", target_id=d.id, reason="borderline",
                        summary=_truncate(d.title or f"document#{d.id}"),
                        payload={
                            "title": d.title, "year": d.year,
                            "relevance_label": d.relevance_label,
                            "relevance_score": d.relevance_score,
                        },
                    )
                )

    if "entity" in types:
        for e in session.scalars(
            select(Entity).where(Entity.status == "candidate").order_by(Entity.id)
        ).all():
            if _pending("entity", e.id):
                out.append(
                    QueueItem(
                        target_type="entity", target_id=e.id, reason="candidate",
                        summary=_truncate(e.canonical_name),
                        payload={
                            "canonical_name": e.canonical_name,
                            "category": e.category, "aliases": list(e.aliases or []),
                        },
                    )
                )

    if "extraction" in types:
        rows = session.execute(
            select(Extraction, Chunk)
            .join(Chunk, Chunk.id == Extraction.chunk_id)
            .where(Extraction.status == "auto")
            .order_by(Extraction.id)
        ).all()
        for ext, chunk in rows:
            if not _pending("extraction", ext.id):
                continue
            low = (
                confidence_threshold is not None
                and (ext.confidence is None or ext.confidence < confidence_threshold)
            )
            if low:
                reason = "low_confidence"
            elif include_sampled and should_sample(
                f"extraction:{ext.id}",
                effective_sample_rate(ext.confidence, sample_rate),
            ):
                reason = "sampled"
            else:
                continue
            out.append(
                QueueItem(
                    target_type="extraction", target_id=ext.id, reason=reason,
                    summary=_truncate(ext.source_span),
                    payload=dict(ext.payload or {}),
                    source_span=ext.source_span,
                    context_text=chunk.text,
                    section_path=chunk.section_path,
                    confidence=ext.confidence,
                )
            )

    return out[:limit] if limit is not None else out


def highlight_segments(text: str | None, span: str | None) -> list[tuple[str, bool]]:
    """把 ``text`` 切成 ``[(片段, 是否命中)]``,命中即 ``span`` 在 text 中首次出现的区间。

    用于 CLI/UI 高亮原文 span(source_span 为逐字片段,通常精确命中)。找不到或缺参 →
    返回整段为非命中,UI 仍可正常展示。
    """
    if not text:
        return []
    if not span:
        return [(text, False)]
    i = text.find(span)
    if i < 0:
        return [(text, False)]
    out: list[tuple[str, bool]] = []
    if i > 0:
        out.append((text[:i], False))
    out.append((text[i : i + len(span)], True))
    rest = text[i + len(span) :]
    if rest:
        out.append((rest, False))
    return out
