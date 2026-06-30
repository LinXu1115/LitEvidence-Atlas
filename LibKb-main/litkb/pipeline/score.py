"""相关性评分 Scorer —— 第一阶段:规则粗筛(§5 ④-1,W9)。

职责:消费 ``status='cleaned'`` 文档 → glossary 加权术语命中 + 位置加权
(标题×3 / 摘要×2 / 正文×1)+ negative_terms 扣分 → 归一为 0–1 分 →
低于 ``pass_threshold`` 直接 ``out_of_scope``(零 LLM 成本),否则 ``rule_passed``
(等待 W10 LLM 精筛)。

两阶段漏斗(§5 ④):W9 只做廉价规则粗筛;W10 在通过粗筛的文档上做 LLM 精筛与
三分类(in_scope/borderline/out_of_scope)。Tip 7:粗筛把 LLM 调用压到一小部分。

分层:
    - 纯函数(count_occurrences / score_text):仅依赖 re,无数据库/网络,全量离线单测
    - score_rule_run():编排写库 + 状态流转 + pipeline_run 快照

领域无关(§1):术语、权重、阈值全部来自 ``domains/`` 配置(pack.glossary /
pack.scoring),核心代码零领域知识。位置权重与归一饱和常数为代码默认(可由
后续校准窗口 W23 暴露为配置)。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.config.models import GlossaryTerm, NegativeTerm
from litkb.models.tables import Chunk, Document, PipelineRun
from litkb.pipeline.types import RunStats

# 位置权重(§3.2 注:标题×3,摘要×2,正文×1)。非配置项 → 代码默认,可后续校准暴露。
POSITION_WEIGHTS: dict[str, float] = {"title": 3.0, "abstract": 2.0, "body": 1.0}

# 归一饱和常数 K:raw>0 时 score=raw/(raw+K),给出 0–1 单调饱和分。
# K=1 时 raw≈0.176 → 0.15(贴近示例 pass_threshold),单个低权命中可被阈值过滤。
RULE_SCORE_SATURATION = 1.0

# 摘要章节识别(用于位置加权;§5 ④ 摘要×2)。无匹配时摘要桶为空,降级不影响打分。
_ABSTRACT_RE = re.compile(r"(?:^|\b)(abstract|摘要)\b", re.IGNORECASE)

# 词边界可用性:纯 ASCII 字母数字 +(内部)空格/连字符 → 用 \b 边界匹配,避免
# "CI" 命中 "specific";含 CJK/标点/括号的词 → 退化为 casefold 子串计数。
_BOUNDARY_ELIGIBLE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9 \-]*[A-Za-z0-9])?$")


# ---------------------------------------------------------------------------
# 纯函数:术语计数 + 加权打分
# ---------------------------------------------------------------------------


def _compile_matcher(term: str) -> re.Pattern[str] | str:
    """为一个术语/别名构造匹配器:返回编译正则(词边界)或 casefold 子串。"""
    if _BOUNDARY_ELIGIBLE.match(term):
        # 转义后把内部空格放宽为 \s+(吸收多空格/换行),两端加词边界
        escaped = re.escape(term).replace(r"\ ", r"\s+")
        return re.compile(rf"\b{escaped}\b", re.IGNORECASE)
    return term.casefold()


def count_occurrences(text: str, matcher: re.Pattern[str] | str) -> int:
    """统计 matcher 在 text 中的非重叠出现次数(正则用 findall,子串用 count)。"""
    if not text:
        return 0
    if isinstance(matcher, re.Pattern):
        return len(matcher.findall(text))
    return text.casefold().count(matcher)


def _term_matchers(term: GlossaryTerm) -> list[re.Pattern[str] | str]:
    """一个 glossary 术语的全部匹配器:canonical + aliases(同义,计数相加)。"""
    forms = [term.canonical, *term.aliases]
    return [_compile_matcher(f) for f in forms]


@dataclass
class RuleScore:
    """规则粗筛打分结果(纯数据)。"""

    score: float          # 归一后 0–1
    positive: float       # 加权正向命中累计(未归一)
    negative: float       # 负向扣分累计(≤ 0)
    matched: dict[str, int] = field(default_factory=dict)  # canonical → 总命中次数

    def as_dict(self) -> dict:
        return {
            "score": self.score,
            "positive": round(self.positive, 4),
            "negative": round(self.negative, 4),
            "matched": self.matched,
        }


def score_text(
    *,
    title: str,
    abstract: str,
    body: str,
    terms: Sequence[GlossaryTerm],
    negative_terms: Sequence[NegativeTerm],
    position_weights: Mapping[str, float] = POSITION_WEIGHTS,
    saturation: float = RULE_SCORE_SATURATION,
) -> RuleScore:
    """加权术语命中打分(§5 ④-1 weighted_term_match)。

    正向:Σ_term term.weight × Σ_section pos_weight[section] × count(term∪aliases)。
    负向:Σ_neg neg.weight(<0) × count(neg.term,全文,位置权重 1)。
    归一:raw = 正向 + 负向;raw>0 → score = raw/(raw+K),否则 0。
    """
    sections = {"title": title or "", "abstract": abstract or "", "body": body or ""}

    positive = 0.0
    matched: dict[str, int] = {}
    for term in terms:
        matchers = _term_matchers(term)
        total_hits = 0
        for sect_name, sect_text in sections.items():
            w_pos = position_weights.get(sect_name, 1.0)
            sect_hits = sum(count_occurrences(sect_text, m) for m in matchers)
            if sect_hits:
                positive += term.weight * w_pos * sect_hits
                total_hits += sect_hits
        if total_hits:
            matched[term.canonical] = total_hits

    full_text = "\n".join(sections.values())
    negative = 0.0
    for neg in negative_terms:
        matcher = _compile_matcher(neg.term)
        hits = count_occurrences(full_text, matcher)
        if hits:
            negative += neg.weight * hits  # neg.weight < 0 → 扣分

    raw = positive + negative
    score = round(raw / (raw + saturation), 4) if raw > 0 else 0.0
    return RuleScore(score=score, positive=positive, negative=negative, matched=matched)


# ---------------------------------------------------------------------------
# 编排层(写库)
# ---------------------------------------------------------------------------


def _split_sections(doc_title: str | None, chunks: Sequence[Chunk]) -> tuple[str, str, str]:
    """把文档拆成 (title, abstract, body) 三个位置桶。

    title 取 document.title;abstract 取 section_path 命中 abstract/摘要 的 chunk;
    其余 chunk 归入 body。摘要识别失败时摘要桶为空(位置加权自然降级)。
    """
    abstract_parts: list[str] = []
    body_parts: list[str] = []
    for chunk in chunks:
        path = chunk.section_path or ""
        if _ABSTRACT_RE.search(path):
            abstract_parts.append(chunk.text)
        else:
            body_parts.append(chunk.text)
    return (doc_title or "", "\n".join(abstract_parts), "\n".join(body_parts))


def score_rule_run(
    session: Session,
    *,
    pack: DomainPack,
    doc_ids: Sequence[int] | None = None,
    include_out_of_scope: bool = False,
) -> RunStats:
    """规则粗筛一批 ``cleaned`` 文档:加权打分 → 阈值分流 → 状态流转。

    Args:
        session: 数据库会话(调用方负责 commit/rollback)。
        pack: 领域包;提供 glossary、scoring.rule_stage.pass_threshold、config_version。
        doc_ids: 指定文档 ID 子集;为 ``None`` 时按状态过滤。
        include_out_of_scope: True 时同时重筛 ``out_of_scope`` 文档(阈值下调后"复活",
            §5 ④"保留记录,可随阈值调整复活")。

    Returns:
        RunStats 计数:rule_passed / out_of_scope / scored / revived。
    """
    stats = RunStats(stage="score_rule")
    stamp = config_version_stamp(pack)
    rule_stage = pack.scoring.stages.rule_stage
    threshold = rule_stage.pass_threshold
    terms = pack.glossary.terms
    negative_terms = pack.glossary.negative_terms

    run = PipelineRun(
        stage="score_rule",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "method": rule_stage.method,
            "pass_threshold": threshold,
            "position_weights": dict(POSITION_WEIGHTS),
            "saturation": RULE_SCORE_SATURATION,
        },
    )
    session.add(run)

    consume = ["cleaned"]
    if include_out_of_scope:
        consume.append("out_of_scope")
    query = select(Document).where(Document.status.in_(consume))
    if doc_ids is not None:
        query = query.where(Document.id.in_(doc_ids))
    query = query.order_by(Document.id)
    docs = session.scalars(query).all()

    for doc in docs:
        was_rejected = doc.status == "out_of_scope"
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.order)
        ).all()
        title, abstract, body = _split_sections(doc.title, chunks)
        result = score_text(
            title=title, abstract=abstract, body=body,
            terms=terms, negative_terms=negative_terms,
        )

        doc.relevance_score = result.score
        doc.config_version = stamp
        stats.bump("scored")

        if result.score < threshold:
            doc.status = "out_of_scope"
            doc.relevance_label = "out_of_scope"
            stats.bump("out_of_scope")
        else:
            doc.status = "rule_passed"
            doc.relevance_label = None  # 三分类标签留给 W10 LLM 精筛
            stats.bump("rule_passed")
            if was_rejected:
                stats.bump("revived")

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
