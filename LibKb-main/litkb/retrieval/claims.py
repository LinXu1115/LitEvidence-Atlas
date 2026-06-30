"""声明级检索视图(§5 ⑧ / §11 W19:claim 检索视图)。

在 W17 聚合出的 ``claim`` 之上提供**只读**的检索视图:按结构化维度(主体/指标实体、
方向、证据等级、是否冲突)与可选的声明文本子串筛选,并**水合每条声明的完整证据链**
``claim → evidence_link → extraction → chunk → document``,使每条声明都能回溯到原文
(文档出处 + section_path + source_span)。这同时是 W19 RAG(answer.py)与 W20 导出
(litkb.export)共用的\"带出处的声明读取\"单一入口,避免各处重复 JOIN。

只读、不写库;领域无关(§1):不含领域词汇,过滤维度都是结构化属性。仅 SQLAlchemy,
触库行为由 integration 层验证;纯结构(dataclass)可离线构造。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from litkb.models.tables import Chunk, Claim, Document, Entity, EvidenceLink, Extraction


@dataclass(frozen=True)
class ClaimEvidence:
    """一条声明的单条支撑证据(出处,§4 证据链)。

    Attributes:
        document_id: 来源文档主键(出处)。
        title / year / doi / source: 来源文档元信息。
        section_path: 证据所在 chunk 的章节路径(如 "3 Results")。
        source_span: 提取时锚定的原文逐字片段(≤40 词;回溯校验的灵魂,Tip 3)。
        tier: 该证据在本声明中的等级(evidence_link.tier,来源文档 evidence_tier)。
        weight: 该证据权重(evidence_link.weight,通常为提取置信度)。
        chunk_id / extraction_id: 进一步定位的主键。
    """

    document_id: int
    title: str | None
    year: int | None
    doi: str | None
    source: str | None
    section_path: str | None
    source_span: str | None
    tier: str | None
    weight: float | None
    chunk_id: int | None
    extraction_id: int
    # EvidenceNet 证据类型(来自 extraction.payload["evidence_type"]);
    # 关系页据此区分「机制性 claim」与「方法/描述性 claim」(如 detection_method)。
    evidence_type: str | None = None


@dataclass(frozen=True)
class ClaimHit:
    """一条带出处的聚合声明(§4 claim + 其证据链)。"""

    claim_id: int
    statement: str
    subject: str | None  # 主体实体 canonical_name
    outcome: str | None  # 指标实体 canonical_name
    direction: str | None
    aggregate_tier: str | None  # best_tier_with_count 合成串,如 "T1×2 / T3×1"
    conflicted: bool
    config_version: str | None
    evidence: tuple[ClaimEvidence, ...] = field(default_factory=tuple)


def _entity_names(session: Session, claims: list[Claim]) -> dict[int, str]:
    ids = {c.subject_entity_id for c in claims if c.subject_entity_id is not None}
    ids |= {c.outcome_entity_id for c in claims if c.outcome_entity_id is not None}
    if not ids:
        return {}
    rows = session.execute(
        select(Entity.id, Entity.canonical_name).where(Entity.id.in_(ids))
    ).all()
    return {eid: name for eid, name in rows}


def _evidence_by_claim(
    session: Session, claim_ids: list[int]
) -> dict[int, list[ClaimEvidence]]:
    """一次查询取回所有相关 claim 的证据链(避免 N+1)。"""
    if not claim_ids:
        return {}
    stmt = (
        select(EvidenceLink, Extraction, Chunk, Document)
        .join(Extraction, Extraction.id == EvidenceLink.extraction_id)
        .join(Chunk, Chunk.id == Extraction.chunk_id)
        .join(Document, Document.id == EvidenceLink.document_id)
        .where(EvidenceLink.claim_id.in_(claim_ids))
        .order_by(EvidenceLink.claim_id, EvidenceLink.id)
    )
    out: dict[int, list[ClaimEvidence]] = defaultdict(list)
    # 去重:同一文档、同一 section、同一段逐字原文(source_span)视为"同一条证据",
    # 无论它被多少条 extraction / evidence_link 锚定。evidence_link 上有
    # UNIQUE(claim_id, extraction_id),所以重复并不是重复 link,而是多条不同的
    # extraction 命中了同一句原文(例如都锚到标题句);不去重就会让前端出现十几张
    # 一模一样的证据卡。对每个去重键只保留权重最高的一条作为代表。无 source_span 时
    # 退回用 extraction_id 作键,避免把"恰好都没有逐字片段"的不同证据误并成一条。
    seen: dict[int, dict[tuple, int]] = defaultdict(dict)
    for link, ext, chunk, doc in session.execute(stmt).all():
        _payload = ext.payload if isinstance(ext.payload, dict) else {}
        span = (ext.source_span or "").strip()
        section = (chunk.section_path or "").strip()
        key = (doc.id, section, span or f"\x00ext:{ext.id}")
        candidate = ClaimEvidence(
            document_id=doc.id,
            title=doc.title,
            year=doc.year,
            doi=doc.doi,
            source=doc.source,
            section_path=chunk.section_path,
            source_span=ext.source_span,
            tier=link.tier,
            weight=link.weight,
            chunk_id=chunk.id,
            extraction_id=ext.id,
            evidence_type=_payload.get("evidence_type"),
        )
        bucket = out[link.claim_id]
        pos = seen[link.claim_id].get(key)
        if pos is None:
            seen[link.claim_id][key] = len(bucket)
            bucket.append(candidate)
        elif (candidate.weight or 0.0) > (bucket[pos].weight or 0.0):
            # 已有同一段原文的证据 → 用权重更高的这条替换为代表
            bucket[pos] = candidate
    return out


def search_claims(
    session: Session,
    *,
    query: str | None = None,
    entity_id: int | None = None,
    direction: str | None = None,
    tier: str | None = None,
    conflicted: bool | None = None,
    restrict_document_ids: set[int] | None = None,
    limit: int | None = None,
) -> list[ClaimHit]:
    """检索带出处的聚合声明(只读)。

    Args:
        session: 数据库会话(只读)。
        query: 声明文本子串(对 claim.statement 大小写无关包含匹配);``None`` 不过滤。
        entity_id: 仅返回 subject 或 outcome 指向该实体的声明。
        direction: 仅返回该方向(increase/decrease/no_effect/mixed)的声明。
        tier: 仅返回\"至少有一条该等级证据\"的声明(经 evidence_link.tier)。
        conflicted: 仅返回方向冲突(True)或无冲突(False)的声明;``None`` 不过滤。
        restrict_document_ids: 仅返回\"至少有一条证据来自这些文档\"的声明;``None`` 不过滤。
            审核闸口用它把浏览/检索的声明限制在「已批准入库」的文档范围内
            (传入空集合表示没有已发布文档 → 返回空)。
        limit: 最多返回多少条;``None`` 返回全部(导出场景)。

    Returns:
        按 claim_id 升序的 :class:`ClaimHit` 列表,每条已水合证据链(出处)。
    """
    stmt = select(Claim)
    if query:
        stmt = stmt.where(Claim.statement.ilike(f"%{query}%"))
    if entity_id is not None:
        stmt = stmt.where(
            or_(
                Claim.subject_entity_id == entity_id,
                Claim.outcome_entity_id == entity_id,
            )
        )
    if direction is not None:
        stmt = stmt.where(Claim.direction == direction)
    if conflicted is not None:
        stmt = stmt.where(Claim.conflicted.is_(conflicted))
    if tier is not None:
        stmt = stmt.where(
            Claim.id.in_(
                select(EvidenceLink.claim_id).where(EvidenceLink.tier == tier)
            )
        )
    if restrict_document_ids is not None:
        # 限制在「已批准入库」文档范围内:只保留有证据指向这些文档的声明。
        # 空集合 → in_([]) 匹配不到任何行 → 返回空(尚无已发布文档)。
        stmt = stmt.where(
            Claim.id.in_(
                select(EvidenceLink.claim_id).where(
                    EvidenceLink.document_id.in_(restrict_document_ids)
                )
            )
        )
    stmt = stmt.order_by(Claim.id)
    if limit is not None:
        stmt = stmt.limit(limit)

    claims = list(session.scalars(stmt).all())
    if not claims:
        return []

    names = _entity_names(session, claims)
    evidence = _evidence_by_claim(session, [c.id for c in claims])

    return [
        ClaimHit(
            claim_id=c.id,
            statement=c.statement,
            subject=names.get(c.subject_entity_id) if c.subject_entity_id else None,
            outcome=names.get(c.outcome_entity_id) if c.outcome_entity_id else None,
            direction=c.direction,
            aggregate_tier=c.aggregate_tier,
            conflicted=bool(c.conflicted),
            config_version=c.config_version,
            evidence=tuple(evidence.get(c.id, [])),
        )
        for c in claims
    ]
