"""声明级聚合 Claim aggregation(§5 ⑦ 第二步,W17)。

把 ``graded`` 文档里的声明类提取(claim schema)按"同一 (subject 实体, outcome 实体) 对"
跨文献聚合成 claim 知识单元:

  - 分组键:提取的 subject/outcome 文本经实体注册表解析到的 **已确认** 实体对
    (§5 ⑥:候选实体确认后才能被 claim 引用;未确认者跳过,待人审后重跑)。
  - 每条提取 → 一条 evidence_link(claim ↔ extraction),携带其来源文档的 evidence_tier。
  - aggregate_tier 按 ``aggregation.rule`` 汇总(best_tier_with_count:最高等级 +
    各级计数,如 T1×2 / T3×5)。
  - direction 互相矛盾(同时出现 increase 与 decrease)且 ``conflict_flag`` →
    ``conflicted=true`` + 进人审(§7)。

幂等:claim 以实体对为身份 upsert;evidence_link 以 (claim, extraction) 唯一去重;
冲突 review_record 仅在无未决项时入队。重跑只补齐,不重复。

分层:
    - 纯函数 aggregate_tier_label / detect_conflict / pick_direction:无 DB,全量离线单测;
    - aggregate_run() 编排:解析实体、分组、写 claim/evidence_link/review_record
      + pipeline_run 快照。

领域无关(§1):哪个 schema/字段承载声明、聚合规则、冲突开关全来自 domains/
(evidence_tiers.yaml 的 aggregation;normalization 的规则用于实体 surface 归一)。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.models.tables import (
    Chunk,
    Claim,
    Document,
    Entity,
    EvidenceLink,
    Extraction,
    PipelineRun,
    ReviewRecord,
)
from litkb.pipeline.extract import split_schema_id
from litkb.pipeline.normalize import apply_rules, normalize_surface
from litkb.pipeline.types import RunStats

#: 视为方向冲突的对立集合(§3.5 conflict_flag 语义:同一声明出现相反方向)。
_OPPOSING = frozenset({"increase", "decrease"})


# ---------------------------------------------------------------------------
# 纯函数层(stdlib,全量离线单测)
# ---------------------------------------------------------------------------


def aggregate_tier_label(tiers: Sequence[str | None], tier_order: Sequence[str]) -> str:
    """best_tier_with_count:按 tier_order(最高级在前)输出 "T1×2 / T3×5"。

    忽略 None(未分级);未知 tier(不在 tier_order)排到末尾按字典序,保证可复现。
    """
    counts = Counter(t for t in tiers if t)
    if not counts:
        return ""
    rank = {tid: i for i, tid in enumerate(tier_order)}
    ordered = sorted(counts, key=lambda t: (rank.get(t, len(tier_order)), t))
    return " / ".join(f"{t}×{counts[t]}" for t in ordered)


def detect_conflict(directions: Sequence[str], *, conflict_flag: bool) -> bool:
    """方向冲突:开启 conflict_flag 且同时出现 increase 与 decrease。"""
    return conflict_flag and _OPPOSING <= set(directions)


def pick_direction(directions: Sequence[str]) -> str | None:
    """代表方向:取众数;并列第一 → None(无明确共识)。"""
    counts = Counter(d for d in directions if d)
    if not counts:
        return None
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None
    return top[0][0]


# ---------------------------------------------------------------------------
# 实体解析(复用 W14/W15 的 surface 归一;只认已确认实体)
# ---------------------------------------------------------------------------


def _confirmed_index(session: Session, rules) -> dict[str, int]:
    """已确认实体的 surface → entity_id 映射(canonical + aliases;merged_into 头部解析)。"""
    by_id = {e.id: e for e in session.scalars(select(Entity))}
    index: dict[str, int] = {}
    for e in by_id.values():
        if e.status != "confirmed" or e.merged_into is not None:
            continue
        for name in [e.canonical_name, *(e.aliases or [])]:
            key = normalize_surface(apply_rules(name, rules))
            if key:
                index.setdefault(key, e.id)
    return index


def _resolve(text: object, rules, index: dict[str, int]) -> int | None:
    """提取里的 subject/outcome 文本 → 已确认实体 id(按 surface 精确匹配),否则 None。"""
    if not isinstance(text, str) or not text.strip():
        return None
    return index.get(normalize_surface(apply_rules(text, rules)))


# ---------------------------------------------------------------------------
# 编排:aggregate_run
# ---------------------------------------------------------------------------


@dataclass
class _Row:
    """一条参与聚合的提取(已解析实体对 + 来源文档 tier)。"""

    extraction: Extraction
    document_id: int
    tier: str | None
    subject_id: int
    outcome_id: int


def aggregate_run(
    session: Session,
    *,
    pack: DomainPack,
    doc_ids: Sequence[int] | None = None,
) -> RunStats:
    """跨 ``graded`` 文档聚合声明:实体对分组 → upsert claim + evidence_link + 冲突标记。

    Args:
        session: 数据库会话(调用方负责 commit/rollback)。
        pack: 领域包;提供 aggregation(claim schema/字段、规则、冲突开关)、tiers 次序、
            normalization 规则(实体 surface 归一)、config_version。
        doc_ids: 限定参与聚合的文档子集;为 ``None`` 时取全部 ``graded`` 文档。

    Returns:
        RunStats 计数:claims / evidence_links / conflicted / skipped_unconfirmed。
        ``aggregation.claim_schema`` 未配置 → no-op(返回空统计)。
    """
    stats = RunStats(stage="aggregate")
    stamp = config_version_stamp(pack)
    agg = pack.evidence_tiers.aggregation
    tier_order = [t.id for t in pack.evidence_tiers.tiers]

    run = PipelineRun(
        stage="aggregate",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "rule": agg.rule,
            "conflict_flag": agg.conflict_flag,
            "claim_schema": agg.claim_schema,
        },
    )
    session.add(run)

    if agg.claim_schema is None:
        run.status = "succeeded"
        run.finished_at = datetime.now(UTC)
        run.stats = stats.as_dict()
        session.flush()
        stats.run_id = run.id
        return stats

    schema_name, schema_ver = split_schema_id(agg.claim_schema)
    rules = pack.normalization.rules
    index = _confirmed_index(session, rules)

    # 取 graded 文档的声明类提取(排除 rejected),带上来源文档 id 与 tier
    q = (
        select(Extraction, Chunk.document_id, Document.evidence_tier)
        .join(Chunk, Extraction.chunk_id == Chunk.id)
        .join(Document, Chunk.document_id == Document.id)
        .where(
            Document.status == "graded",
            Extraction.schema_id == schema_name,
            Extraction.schema_version == schema_ver,
            Extraction.status.in_(("auto", "accepted", "edited")),
        )
    )
    if doc_ids is not None:
        q = q.where(Document.id.in_(doc_ids))
    q = q.order_by(Extraction.id)

    # 解析实体对 → 分组
    groups: dict[tuple[int, int], list[_Row]] = {}
    for ext, document_id, tier in session.execute(q).all():
        payload = ext.payload or {}
        subject_id = _resolve(payload.get(agg.subject_field), rules, index)
        outcome_id = _resolve(payload.get(agg.outcome_field), rules, index)
        if subject_id is None or outcome_id is None:
            stats.bump("skipped_unconfirmed")  # 主体/指标未对齐到已确认实体
            continue
        row = _Row(ext, document_id, tier, subject_id, outcome_id)
        groups.setdefault((subject_id, outcome_id), []).append(row)

    for (subject_id, outcome_id), rows in groups.items():
        directions = [
            str(r.extraction.payload.get(agg.direction_field))
            for r in rows
            if r.extraction.payload.get(agg.direction_field)
        ]
        conflicted = detect_conflict(directions, conflict_flag=agg.conflict_flag)
        # 代表声明:取置信度最高的提取的 statement
        best = max(rows, key=lambda r: (r.extraction.confidence or 0.0))
        statement = str(best.extraction.payload.get(agg.statement_field, "")) or "(no statement)"

        claim = session.scalars(
            select(Claim).where(
                Claim.subject_entity_id == subject_id,
                Claim.outcome_entity_id == outcome_id,
            )
        ).first()
        if claim is None:
            claim = Claim(subject_entity_id=subject_id, outcome_entity_id=outcome_id)
            session.add(claim)
            stats.bump("claims")
        claim.statement = statement
        claim.direction = pick_direction(directions)
        claim.aggregate_tier = aggregate_tier_label([r.tier for r in rows], tier_order)
        claim.conflicted = conflicted
        claim.config_version = stamp
        session.flush()

        # evidence_link:每条提取一条,(claim, extraction) 唯一去重(幂等)
        existing_ext_ids = set(
            session.scalars(
                select(EvidenceLink.extraction_id).where(EvidenceLink.claim_id == claim.id)
            )
        )
        for r in rows:
            if r.extraction.id in existing_ext_ids:
                continue
            session.add(
                EvidenceLink(
                    claim_id=claim.id,
                    extraction_id=r.extraction.id,
                    document_id=r.document_id,
                    tier=r.tier,
                    weight=r.extraction.confidence,
                )
            )
            stats.bump("evidence_links")

        if conflicted:
            stats.bump("conflicted")
            pending = session.scalars(
                select(ReviewRecord).where(
                    ReviewRecord.target_type == "claim",
                    ReviewRecord.target_id == claim.id,
                    ReviewRecord.verdict.is_(None),
                )
            ).first()
            if pending is None:
                session.add(
                    ReviewRecord(
                        target_type="claim",
                        target_id=claim.id,
                        verdict=None,
                        note=(
                            f"方向冲突:同一声明出现相反方向 {sorted(set(directions))};"
                            "需人工裁决(§7 conflicted 强制人审)"
                        ),
                    )
                )

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
