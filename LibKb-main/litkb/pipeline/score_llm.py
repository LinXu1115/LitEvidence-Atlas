"""相关性评分 Scorer —— 第二阶段:LLM 精筛(§5 ④-2,W10)。

职责:消费 ``status='rule_passed'`` 文档(已过规则粗筛)→ 渲染领域 relevance
prompt(注入领域名 + rubric + glossary + 标题/摘要)→ LLM 结构化评分
``{score:1-5, reason}`` → 三分类落库 in_scope / borderline / out_of_scope →
borderline 进人审队列(以 ``status='borderline'`` 标记;审核台见 W21/W22)。

两阶段漏斗(§5 ④):W9 廉价规则粗筛已把候选压到一小部分;W10 只在通过粗筛者上
花 LLM 成本(Tip 7)。temperature=0 + JSON 模式 + schema 校验自动重试(Tip 2,
由 W4 的 LLMClient.complete_json 承担)。

分层:
    - 纯函数 render_relevance_prompt / classify_relevance / score_one(LLM 经注入
      client,离线用 MockLLMProvider)——无数据库
    - score_llm_run():编排写库 + 状态流转 + pipeline_run 快照 + 成本统计(单文档
      LLM 失败不阻塞整批,Tip 9)

领域无关(§1):prompt 模板、rubric、阈值全部来自 ``domains/`` 配置;核心只做渲染、
调用与解析,不含领域词汇。relevance_score 统一存 0–1(LLM 1–5 归一为 (s-1)/4),
与 W9 规则分同尺度,语义由 status 区分阶段。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import jinja2
from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.config.models import LLMStage
from litkb.llm import LLMClient, LLMError, LLMRequest
from litkb.models.tables import Chunk, Document, PipelineRun
from litkb.pipeline.score import _split_sections
from litkb.pipeline.types import RunStats

# LLM 精筛输出 JSON Schema(与 relevance.j2 约定:score 1–5 + reason)。
RELEVANCE_SCHEMA: dict = {
    "type": "object",
    "required": ["score", "reason"],
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
        "reason": {"type": "string"},
    },
    "additionalProperties": True,
}

# 摘要缺失时用正文首段兜底的截断长度(字符)。
_LEAD_FALLBACK_CHARS = 1500


@dataclass
class RelevanceResult:
    """一篇文档的 LLM 精筛结果(纯数据)。"""

    label: str          # in_scope / borderline / out_of_scope
    score: int          # LLM 原始 1–5
    reason: str         # 一句话理由(当前不落库,见 HANDOFF TODO)
    normalized: float   # (score-1)/4 → 0–1,写入 relevance_score


def render_relevance_prompt(
    pack: DomainPack, *, title: str, abstract: str
) -> str:
    """渲染领域 relevance.j2(领域无关:模板与变量约定全在 domains/)。"""
    template = jinja2.Environment(autoescape=False).from_string(  # noqa: S701 纯文本 prompt
        pack.prompts["relevance"].source
    )
    return template.render(
        domain_name=pack.meta.name,
        rubric=pack.scoring.stages.llm_stage.rubric,
        glossary_terms=pack.glossary.terms,
        title=title,
        abstract=abstract,
    )


def classify_relevance(score: int, llm_stage: LLMStage) -> str:
    """1–5 分 → 三分类(§3.2:in_scope_min / borderline_range)。"""
    lo, hi = llm_stage.borderline_range
    if score >= llm_stage.in_scope_min:
        return "in_scope"
    if lo <= score <= hi:
        return "borderline"
    return "out_of_scope"


def score_one(
    client: LLMClient, pack: DomainPack, *, title: str, abstract: str
) -> RelevanceResult:
    """对单篇文档做 LLM 精筛:渲染 → 调用(JSON+schema+重试)→ 解析 → 分类。"""
    prompt = render_relevance_prompt(pack, title=title, abstract=abstract)
    request = LLMRequest(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        json_mode=True,
        json_schema=RELEVANCE_SCHEMA,
    )
    _resp, parsed = client.complete_json(request)
    score = max(1, min(5, int(parsed["score"])))  # schema 已限,双保险夹取
    reason = str(parsed.get("reason", ""))
    label = classify_relevance(score, pack.scoring.stages.llm_stage)
    return RelevanceResult(
        label=label, score=score, reason=reason, normalized=round((score - 1) / 4, 4)
    )


def _relevance_inputs(doc_title: str | None, chunks: Sequence[Chunk]) -> tuple[str, str]:
    """组装精筛输入 (title, abstract_or_lead):摘要缺失时退化为正文首段截断。"""
    title, abstract, body = _split_sections(doc_title, chunks)
    lead = abstract if abstract.strip() else body[:_LEAD_FALLBACK_CHARS]
    return title, lead


def score_llm_run(
    session: Session,
    *,
    pack: DomainPack,
    client: LLMClient,
    doc_ids: Sequence[int] | None = None,
) -> RunStats:
    """LLM 精筛一批 ``rule_passed`` 文档:评分 → 三分类 → 状态流转。

    Args:
        session: 数据库会话(调用方负责 commit/rollback)。
        pack: 领域包;提供 relevance prompt、llm_stage 阈值、config_version。
        client: 注入的 LLMClient(真实 provider 或 MockLLMProvider;离线测试用后者)。
        doc_ids: 指定文档 ID 子集;为 ``None`` 时消费全部 ``status='rule_passed'``。

    Returns:
        RunStats 计数:scored / in_scope / borderline / out_of_scope / failed。
        单文档 LLM 失败 → 记录错误并保持 rule_passed(可重跑),不阻塞整批(Tip 9)。
    """
    stats = RunStats(stage="score_llm")
    stamp = config_version_stamp(pack)
    llm_stage = pack.scoring.stages.llm_stage

    run = PipelineRun(
        stage="score_llm",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "in_scope_min": llm_stage.in_scope_min,
            "borderline_range": list(llm_stage.borderline_range),
        },
    )
    session.add(run)

    query = select(Document).where(Document.status == "rule_passed")
    if doc_ids is not None:
        query = query.where(Document.id.in_(doc_ids))
    query = query.order_by(Document.id)
    docs = session.scalars(query).all()

    for doc in docs:
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.order)
        ).all()
        title, abstract = _relevance_inputs(doc.title, chunks)

        try:
            result = score_one(client, pack, title=title, abstract=abstract)
        except LLMError as exc:
            # 单文档失败隔离:保持 rule_passed,可重跑;不阻塞整批(Tip 9)
            stats.bump("failed")
            stats.errors.append(f"doc #{doc.id}: LLM relevance failed: {exc}")
            continue

        doc.relevance_score = result.normalized
        doc.relevance_label = result.label
        doc.status = result.label  # in_scope / borderline / out_of_scope
        doc.config_version = stamp
        stats.bump("scored")
        stats.bump(result.label)

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
