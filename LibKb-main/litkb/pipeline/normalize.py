"""实体对齐 Normalizer(§5 ⑥,W14 规则层 + W15 向量层)。

职责:消费 ``status='extracted'`` 文档的 extraction → 取 payload 中承载实体提及的
字段(由 ``normalization.entity_fields`` 指定,领域无关)→ 三步对齐到 entity 注册表:

  1. **规则归一**(normalization.yaml ``rules``):case_fold / regex / unit_normalize
     → 得到比较用 surface(alias_map 在字符串层是 no-op,别名解析由注册表承担)。
  2. **注册表精确/别名匹配**(W14):surface 命中既有实体的 canonical 或任一 alias
     → 该提及已对齐,不新建。
  3. **embedding 候选匹配**(W15):精确未命中 → 嵌入提及与同类已确认实体名,余弦相似度:
       - ≥ ``auto_merge_threshold`` → 自动并入该实体(加 alias),记 feedback_event(可回滚);
       - ≥ ``embedding_candidate_threshold`` → 建候选实体 + review_record(标注合并候选,进人审);
       - 否则 → 全新实体:``new_entity_policy`` 为 human_confirm 则建 candidate + 进人审,
         为 auto_create 则直接 confirmed。

注册表初始内容由 glossary 种子项填充(canonical/aliases/category → confirmed 实体),
幂等可重复执行(§5 ⑥\"防实体爆炸\":新实体一律人工确认)。

实体合并保留 ``merged_into`` 链(§5 ⑥),:func:`merge_entities` /
:func:`unmerge_entities` 提供\"合并 + 可回滚\"(审核台 W21 消费)。

分层:
    - 纯函数 normalize_surface / apply_rules / cosine_similarity / rank_candidates /
      plan_alias_merge:仅依赖 stdlib + numpy,无数据库/网络,全量离线单测;
    - 注册表 DB 操作 + normalize_run() 编排:写库 + 状态 + pipeline_run 快照 + 失败隔离。

领域无关(§1):规则、阈值、实体字段全在 domains/(normalization.yaml + glossary);
embedding client 由调用方注入(CLI 用 OpenAICompatProvider;离线/集成用 Mock)。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.config.models import NormalizationRule
from litkb.llm import EmbeddingClient, EmbeddingRequest
from litkb.models.tables import (
    Chunk,
    Document,
    Entity,
    Extraction,
    FeedbackEvent,
    PipelineRun,
    ReviewRecord,
)
from litkb.pipeline.types import RunStats

# unit_normalize:数字与紧随其后的百分号/单位间的空白折叠(保守:仅去成对空格)
_NUM_UNIT_SPACE_RE = re.compile(r"(?<=\d)\s+(?=%)")


# ---------------------------------------------------------------------------
# 纯函数层:归一 / 相似度 / 候选排序 / 别名归并(stdlib + numpy,全量离线单测)
# ---------------------------------------------------------------------------


def normalize_surface(text: str) -> str:
    """实体比较用 surface:NFKC + 折叠空白 + casefold(容忍全角/空白/大小写差异)。"""
    folded = unicodedata.normalize("NFKC", text)
    return " ".join(folded.split()).casefold()


def apply_rules(text: str, rules: Sequence[NormalizationRule]) -> str:
    """按 normalization.yaml 顺序应用规范化规则,返回变换后的展示文本。

    - case_fold:casefold(大小写归一)
    - regex:re.sub(pattern, replace)
    - unit_normalize:折叠\"数字 空格 %\"为\"数字%\"并归一空白(保守,不臆测单位换算)
    - alias_map:字符串层 no-op(同义词→规范名由注册表精确/别名匹配承担)
    """
    out = text
    for rule in rules:
        if rule.type == "case_fold":
            out = out.casefold()
        elif rule.type == "regex":
            out = re.sub(rule.pattern, rule.replace, out)
        elif rule.type == "unit_normalize":
            out = _NUM_UNIT_SPACE_RE.sub("", out)
            out = " ".join(out.split())
        # alias_map:无字符串副作用(见 docstring)
    return out


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """两向量余弦相似度(-1–1);任一为零向量 → 0.0。"""
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def rank_candidates(
    query_vec: Sequence[float],
    candidates: Sequence[tuple[int, Sequence[float]]],
    *,
    min_score: float,
) -> list[tuple[int, float]]:
    """对 (entity_id, vector) 候选按对 query 的余弦相似度排序,保留 ≥ min_score。

    Returns:
        [(entity_id, score)],分数降序;同分按 entity_id 升序(稳定可复现)。
    """
    scored = [
        (eid, round(cosine_similarity(query_vec, vec), 6)) for eid, vec in candidates
    ]
    hits = [(eid, s) for eid, s in scored if s >= min_score]
    hits.sort(key=lambda t: (-t[1], t[0]))
    return hits


def plan_alias_merge(existing_aliases: Sequence[str], new_aliases: Sequence[str]) -> list[str]:
    """计算应追加的别名:按 surface 去重,跳过已存在(含与既有等价)的项。

    既用于\"提及→既有实体\"的别名补充,也用于实体合并时折叠 source 的名称/别名。
    """
    seen = {normalize_surface(a) for a in existing_aliases}
    add: list[str] = []
    for alias in new_aliases:
        key = normalize_surface(alias)
        if not key or key in seen:
            continue
        seen.add(key)
        add.append(alias)
    return add


# ---------------------------------------------------------------------------
# 注册表索引(运行内的内存视图,避免逐提及查库)
# ---------------------------------------------------------------------------


@dataclass
class _RegistryIndex:
    """运行内注册表视图:surface→entity 精确索引 + 已确认实体的向量缓存。"""

    by_surface: dict[tuple[str, str | None], Entity] = field(default_factory=dict)
    #: 全局 surface→entity(类别无关回退,用于 mention 无类别时)
    by_surface_any: dict[str, Entity] = field(default_factory=dict)

    def add(self, entity: Entity) -> None:
        """把实体的 canonical 与全部 alias 的 surface 注册进索引。"""
        for name in [entity.canonical_name, *(entity.aliases or [])]:
            key = normalize_surface(name)
            if not key:
                continue
            self.by_surface.setdefault((key, entity.category), entity)
            self.by_surface_any.setdefault(key, entity)

    def lookup(self, surface: str, category: str | None) -> Entity | None:
        """先按 (surface, category) 精确命中;mention 无类别时回退到类别无关命中。"""
        hit = self.by_surface.get((surface, category))
        if hit is not None:
            return hit
        if category is None:
            return self.by_surface_any.get(surface)
        return None


def _resolve(entity: Entity, by_id: dict[int, Entity]) -> Entity:
    """沿 merged_into 链解析到链头(合并后引用追溯;最多防环 16 跳)。"""
    seen: set[int] = set()
    cur = entity
    hops = 0
    while cur.merged_into is not None and cur.merged_into in by_id and hops < 16:
        if cur.id in seen:
            break
        seen.add(cur.id)
        cur = by_id[cur.merged_into]
        hops += 1
    return cur


# ---------------------------------------------------------------------------
# 注册表 DB 操作(W14 CRUD + 合并/回滚)
# ---------------------------------------------------------------------------


def seed_entities_from_glossary(session: Session, pack: DomainPack) -> int:
    """用 glossary 种子项填充注册表(confirmed 实体);幂等,返回新建数。

    每个术语 → Entity(canonical_name=canonical, category, aliases, status='confirmed')。
    以 (canonical surface, category) 去重:已存在则跳过(不覆盖人工编辑过的别名)。
    """
    existing = session.scalars(select(Entity)).all()
    seen = {(normalize_surface(e.canonical_name), e.category) for e in existing}
    created = 0
    for term in pack.glossary.terms:
        key = (normalize_surface(term.canonical), term.category)
        if key in seen:
            continue
        session.add(
            Entity(
                canonical_name=term.canonical,
                category=term.category,
                aliases=list(term.aliases),
                status="confirmed",
            )
        )
        seen.add(key)
        created += 1
    if created:
        session.flush()
    return created


def add_alias(session: Session, entity: Entity, alias: str) -> bool:
    """把 alias 追加到实体(按 surface 去重);新增返回 True。"""
    to_add = plan_alias_merge(
        [entity.canonical_name, *(entity.aliases or [])], [alias]
    )
    if not to_add:
        return False
    entity.aliases = [*(entity.aliases or []), *to_add]
    session.flush()
    return True


def merge_entities(session: Session, *, source: Entity, target: Entity) -> list[str]:
    """把 source 合并进 target:source.merged_into=target.id,折叠名称/别名到 target。

    Returns:
        实际追加到 target 的别名列表(供 :func:`unmerge_entities` 精确回滚)。
    """
    added = plan_alias_merge(
        [target.canonical_name, *(target.aliases or [])],
        [source.canonical_name, *(source.aliases or [])],
    )
    if added:
        target.aliases = [*(target.aliases or []), *added]
    source.merged_into = target.id
    session.flush()
    return added


def unmerge_entities(
    session: Session, *, source: Entity, target: Entity, added_aliases: Sequence[str]
) -> None:
    """回滚 :func:`merge_entities`:清 source.merged_into,从 target 移除合并时追加的别名。"""
    source.merged_into = None
    if added_aliases:
        drop = {normalize_surface(a) for a in added_aliases}
        target.aliases = [
            a for a in (target.aliases or []) if normalize_surface(a) not in drop
        ]
    session.flush()


# ---------------------------------------------------------------------------
# 提及收集
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Mention:
    """一个待对齐的实体提及(已去重的 surface 维度)。"""

    raw: str          # 规则归一后的展示文本(新建实体的 canonical_name)
    surface: str      # 比较键(normalize_surface 后)
    category: str | None


def _collect_mentions(
    extractions: Sequence[Extraction],
    pack: DomainPack,
) -> list[_Mention]:
    """从 extraction.payload 按 entity_fields 抽取实体提及,去重(surface, category)。"""
    rules = pack.normalization.rules
    entity_fields = pack.normalization.entity_fields
    seen: set[tuple[str, str | None]] = set()
    mentions: list[_Mention] = []
    for ext in extractions:
        dollar_id = f"{ext.schema_id}.v{ext.schema_version}"
        specs = entity_fields.get(dollar_id, [])
        payload = ext.payload or {}
        for spec in specs:
            value = payload.get(spec.field)
            if not isinstance(value, str) or not value.strip():
                continue
            display = apply_rules(value, rules).strip()
            surface = normalize_surface(display)
            if not surface:
                continue
            key = (surface, spec.category)
            if key in seen:
                continue
            seen.add(key)
            mentions.append(_Mention(raw=display, surface=surface, category=spec.category))
    return mentions


# ---------------------------------------------------------------------------
# 编排:normalize_run
# ---------------------------------------------------------------------------


def normalize_run(
    session: Session,
    *,
    pack: DomainPack,
    embedding_client: EmbeddingClient,
    doc_ids: Sequence[int] | None = None,
    batch_size: int | None = None,
) -> RunStats:
    """把 ``extracted`` 文档 extraction 的实体提及对齐到注册表(规则 + 精确 + 向量)。

    流程:种子注册表 → 收集提及 → 精确/别名匹配 → 未命中走 embedding 候选匹配(自动并入 /
    合并候选 / 全新实体)。幂等:重跑时既有别名/候选会被精确命中,不重复入队。

    Args:
        session: 数据库会话。batch_size=None 时不内部 commit(调用方提交)。
        pack: 领域包;提供 normalization(rules/matching/entity_fields)、glossary 种子、
            config_version。
        embedding_client: 注入的 EmbeddingClient(真实或 MockEmbeddingProvider)。
        doc_ids: 文档 ID 子集;None → 全部 ``extracted`` 文档。
        batch_size: 每处理这么多提及 commit 一次(断点续跑);None → 不内部 commit。

    Returns:
        RunStats:seeded(种子实体)/ mentions / matched(精确命中)/ auto_merged /
        merge_candidate / new_candidate / new_confirmed / needs_review(进队列)。
    """
    stats = RunStats(stage="normalize")
    stamp = config_version_stamp(pack)
    matching = pack.normalization.matching
    cand_thr = matching.embedding_candidate_threshold
    merge_thr = matching.auto_merge_threshold
    policy = matching.new_entity_policy

    run = PipelineRun(
        stage="normalize",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "embedding_candidate_threshold": cand_thr,
            "auto_merge_threshold": merge_thr,
            "new_entity_policy": policy,
        },
    )
    session.add(run)

    # 1) 种子注册表(glossary → confirmed 实体)
    stats.bump("seeded", seed_entities_from_glossary(session, pack))

    # 2) 收集提及
    consume = ["extracted"]
    doc_q = select(Document.id).where(Document.status.in_(consume))
    if doc_ids is not None:
        doc_q = doc_q.where(Document.id.in_(doc_ids))
    target_doc_ids = list(session.scalars(doc_q))
    extractions: list[Extraction] = []
    if target_doc_ids:
        chunk_ids_sq = select(Chunk.id).where(Chunk.document_id.in_(target_doc_ids))
        extractions = list(
            session.scalars(
                select(Extraction)
                .where(Extraction.chunk_id.in_(chunk_ids_sq))
                .order_by(Extraction.id)
            )
        )
    mentions = _collect_mentions(extractions, pack)

    # 3) 构建注册表索引(全部未合并实体进精确索引;confirmed 进向量候选池)
    entities = list(session.scalars(select(Entity).where(Entity.merged_into.is_(None))))
    index = _RegistryIndex()
    for e in entities:
        index.add(e)
    confirmed = [e for e in entities if e.status == "confirmed"]

    # 4) 精确/别名匹配 pass:命中即对齐,未命中留待向量匹配
    unmatched: list[_Mention] = []
    for m in mentions:
        stats.bump("mentions")
        if index.lookup(m.surface, m.category) is not None:
            stats.bump("matched")
        else:
            unmatched.append(m)

    # 5) 向量匹配 pass(W15):批量嵌入 confirmed 实体名 + 未命中提及
    if unmatched and confirmed:
        ent_resp = embedding_client.embed(
            EmbeddingRequest(texts=[e.canonical_name for e in confirmed])
        )
        ent_vecs = {e.id: vec for e, vec in zip(confirmed, ent_resp.embeddings, strict=True)}
        men_resp = embedding_client.embed(EmbeddingRequest(texts=[m.raw for m in unmatched]))
        men_vecs = list(men_resp.embeddings)
    else:
        ent_vecs = {}
        men_vecs = [None] * len(unmatched)

    processed = 0
    for m, mvec in zip(unmatched, men_vecs, strict=True):
        # 注册表在 pass 内增长:先复查精确命中(同 surface 提及已去重,主要为新建候选回收)
        if index.lookup(m.surface, m.category) is not None:
            stats.bump("matched")
            continue

        # 同类已确认实体作为合并目标(mention 无类别 → 全体 confirmed)
        pool: list[tuple[int, Sequence[float]]] = []
        for e in confirmed:
            if e.id not in ent_vecs:
                continue
            if m.category is not None and e.category != m.category:
                continue
            pool.append((e.id, ent_vecs[e.id]))
        ranked = (
            rank_candidates(mvec, pool, min_score=cand_thr)
            if mvec is not None and pool
            else []
        )
        best = ranked[0] if ranked else None

        if best is not None and best[1] >= merge_thr:
            # 自动并入既有实体:加 alias + feedback_event(可回滚)
            target = next(e for e in confirmed if e.id == best[0])
            if add_alias(session, target, m.raw):
                index.add(target)
                session.add(
                    FeedbackEvent(
                        kind="term_suggest",
                        payload={
                            "action": "auto_alias",
                            "entity_id": target.id,
                            "alias": m.raw,
                            "surface": m.surface,
                            "score": best[1],
                            "config_version": stamp,
                        },
                        applied=True,
                    )
                )
            stats.bump("auto_merged")
        elif best is not None:
            # 合并候选:建 candidate + review_record(标注疑似合并目标,进人审)
            ent = _create_entity(session, m, status="candidate")
            index.add(ent)
            session.flush()
            session.add(
                ReviewRecord(
                    target_type="entity",
                    target_id=ent.id,
                    verdict=None,
                    note=(
                        f"实体合并候选:疑似既有实体 #{best[0]}"
                        f"(相似度 {best[1]});确认合并或保留为独立实体"
                    ),
                )
            )
            stats.bump("merge_candidate")
            stats.bump("needs_review")
        else:
            # 全新实体:human_confirm → candidate + 进人审;auto_create → 直接 confirmed
            if policy == "auto_create":
                ent = _create_entity(session, m, status="confirmed")
                index.add(ent)
                confirmed.append(ent)
                if mvec is not None:
                    ent_vecs[ent.id] = mvec
                stats.bump("new_confirmed")
            else:
                ent = _create_entity(session, m, status="candidate")
                index.add(ent)
                session.flush()
                session.add(
                    ReviewRecord(
                        target_type="entity",
                        target_id=ent.id,
                        verdict=None,
                        note="全新实体(注册表无匹配);确认后转为 confirmed",
                    )
                )
                stats.bump("new_candidate")
                stats.bump("needs_review")

        processed += 1
        if batch_size is not None and processed % batch_size == 0:
            session.commit()

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    if batch_size is not None:
        session.commit()
    return stats


def _create_entity(session: Session, mention: _Mention, *, status: str) -> Entity:
    """新建实体(canonical_name 取规则归一后的展示文本)。"""
    ent = Entity(
        canonical_name=mention.raw,
        category=mention.category,
        aliases=[],
        status=status,
    )
    session.add(ent)
    return ent
