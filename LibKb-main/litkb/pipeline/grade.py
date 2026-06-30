"""证据分级 Grader(§5 ⑦ 第一步,W16)。

按研究类型把每篇 ``extracted`` 文献映射到 evidence_tiers 的一个等级,落库 tier + rationale。
研究类型是 study(document)级属性(一篇文献一个研究设计),故 tier 落在 document 上;
W17 聚合时再把它写进每条 evidence_link.tier。

两步(§5 ⑦):
  1. **规则线索**:用 classifier_hints 的关键词在方法摘要里做大小写无关计数(纯函数,离线)。
  2. **LLM 判别**:把 tiers/hints/方法摘要渲染进 grading.j2,LLM 在 tier id 枚举内返回
     ``{"tier", "reason"}``(json_mode + schema 把 tier 约束到已定义集合,失败自动重试)。
  规则计数同时喂进 prompt 作为线索;最终 tier 取 LLM 判别,rationale 取其 reason。

分层:
    - 纯函数 scan_classifier_hints / render_grading_prompt / grading_schema:无 DB/网络,全量离线单测;
    - grade_run() 编排:写 document.evidence_tier/tier_rationale + status='graded'
      + pipeline_run 快照 + 失败隔离。

领域无关(§1):tiers / classifier_hints / grading.j2 全在 domains/;LLM client 注入。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import jinja2
from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.llm import LLMClient, LLMError, LLMRequest
from litkb.models.tables import Chunk, Document, PipelineRun
from litkb.pipeline.score import _split_sections
from litkb.pipeline.types import RunStats

#: 方法摘要兜底截断(字符);LLM 判研究设计够用,且控成本(Tip 7)。
_METHOD_SUMMARY_CHARS = 2500


# ---------------------------------------------------------------------------
# 纯函数层(stdlib + jinja2,全量离线单测)
# ---------------------------------------------------------------------------


def scan_classifier_hints(text: str, classifier_hints: dict[str, list[str]]) -> dict[str, int]:
    """大小写无关地统计每个 tier 的特征线索命中数(规则初评)。

    Returns:
        {tier_id: 命中关键词次数};无命中的 tier 不出现在结果里。
    """
    haystack = text.casefold()
    counts: dict[str, int] = {}
    for tier_id, keywords in classifier_hints.items():
        hits = sum(haystack.count(kw.casefold()) for kw in keywords if kw.strip())
        if hits:
            counts[tier_id] = hits
    return counts


def render_grading_prompt(pack: DomainPack, *, method_summary: str) -> str:
    """渲染领域 grading.j2(变量约定:tiers / hints / method_summary)。"""
    template = jinja2.Environment(autoescape=False).from_string(  # noqa: S701 纯文本 prompt
        pack.prompts["grading"].source
    )
    return template.render(
        tiers=pack.evidence_tiers.tiers,
        hints=pack.evidence_tiers.classifier_hints,
        method_summary=method_summary,
    )


def grading_schema(tier_ids: Sequence[str]) -> dict:
    """grading.j2 的输出 JSON Schema:tier 限定在已定义 tier id 内 + 一句话 reason。"""
    return {
        "type": "object",
        "required": ["tier", "reason"],
        "properties": {
            "tier": {"type": "string", "enum": list(tier_ids)},
            "reason": {"type": "string"},
        },
        "additionalProperties": True,
    }


@dataclass
class GradeResult:
    """一篇文档的分级结果(纯数据)。"""

    tier: str        # evidence_tiers 中的 tier id
    reason: str      # 一句话理由(落 document.tier_rationale)


def grade_one(client: LLMClient, pack: DomainPack, *, method_summary: str) -> GradeResult:
    """对单篇文档分级:渲染 grading.j2 → LLM(JSON+schema+重试)→ 解析 {tier, reason}。"""
    prompt = render_grading_prompt(pack, method_summary=method_summary)
    tier_ids = [t.id for t in pack.evidence_tiers.tiers]
    request = LLMRequest(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        json_mode=True,
        json_schema=grading_schema(tier_ids),
    )
    _resp, parsed = client.complete_json(request)
    tier = str(parsed["tier"])
    reason = str(parsed.get("reason", ""))
    return GradeResult(tier=tier, reason=reason)


def _method_summary(doc_title: str | None, chunks: Sequence[Chunk]) -> str:
    """组装分级输入:摘要(若有)+ 正文首段,截断到 _METHOD_SUMMARY_CHARS。

    领域无关:不靠特定语言的"Methods"标题猜方法节;研究设计常见于摘要/导言,
    交由 classifier_hints(领域配置)+ LLM 判别。
    """
    _title, abstract, body = _split_sections(doc_title, chunks)
    summary = (abstract + "\n" + body) if abstract.strip() else body
    return summary[:_METHOD_SUMMARY_CHARS]


# ---------------------------------------------------------------------------
# 编排:grade_run
# ---------------------------------------------------------------------------


def grade_run(
    session: Session,
    *,
    pack: DomainPack,
    client: LLMClient,
    doc_ids: Sequence[int] | None = None,
) -> RunStats:
    """对一批 ``extracted`` 文档做证据分级:研究类型 → tier + rationale → status='graded'。

    Args:
        session: 数据库会话(调用方负责 commit/rollback)。
        pack: 领域包;提供 evidence_tiers(tiers/classifier_hints)、grading prompt、config_version。
        client: 注入的 LLMClient(真实 provider 或 MockLLMProvider;离线/集成用后者)。
        doc_ids: 指定文档 ID 子集;为 ``None`` 时消费全部 ``status='extracted'``。

    Returns:
        RunStats 计数:graded / failed + 各 tier 计数。
        单文档 LLM 失败 → 记录错误并保持 extracted(可重跑),不阻塞整批(Tip 9)。
    """
    stats = RunStats(stage="grade")
    stamp = config_version_stamp(pack)
    tier_ids = [t.id for t in pack.evidence_tiers.tiers]

    run = PipelineRun(
        stage="grade",
        status="running",
        config_snapshot={"config_version": stamp, "tiers": tier_ids},
    )
    session.add(run)

    query = select(Document).where(Document.status == "extracted")
    if doc_ids is not None:
        query = query.where(Document.id.in_(doc_ids))
    query = query.order_by(Document.id)
    docs = session.scalars(query).all()

    for doc in docs:
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.order)
        ).all()
        summary = _method_summary(doc.title, chunks)
        try:
            result = grade_one(client, pack, method_summary=summary)
        except LLMError as exc:
            # 单文档失败隔离:保持 extracted,可重跑;不阻塞整批(Tip 9)
            stats.bump("failed")
            stats.errors.append(f"doc #{doc.id}: LLM grading failed: {exc}")
            continue

        doc.evidence_tier = result.tier
        doc.tier_rationale = result.reason
        doc.tier_config_version = stamp
        doc.status = "graded"
        stats.bump("graded")
        stats.bump(result.tier)

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
