"""结构化信息提取 Extractor 核心(§5 ⑤,W12)。

职责:消费 ``status='chunked'`` 文档的 chunk → 对每个目标 schema 渲染
``extraction.j2``(注入 schema 定义 + chunk 文本)→ LLM 仅输出 JSON 数组 →
JSON Schema 校验 + 带错误信息自动重试(LLMClient.complete_json)→ 写 extraction
表(status=auto,四版本戳齐全 D4/Tip 6)。

W12 = Extractor 核心(§11):schema 驱动 + 结构合法性(JSON Schema 校验 + 重试)。
source_span 模糊锚定校验、置信度阈值分流人审、批量断点续跑属 W13(§5 ⑤ check2/3)。

LLM 对每个 chunk 输出 0..N 条提取物(数组),故用"数组包装 schema"
(``{type:array, items:<对象 schema>}``)整体校验;单条对象 schema 来自
``pack.schemas[*].json_schema``(已含 additionalProperties:false 与证据可追溯必填)。

分层:
    - 纯函数 render_extraction_prompt / _array_schema / extract_chunk(LLM 经注入
      client;离线用 MockLLMProvider)——无数据库
    - extract_run():编排写库 + 状态流转 + pipeline_run 快照 + 单 chunk×schema 失败隔离

领域无关(§1):schema 与 prompt 全在 domains/;核心只渲染 / 调用 / 校验 / 落库。
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import jinja2
from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.llm import LLMClient, LLMError, LLMRequest
from litkb.models.tables import Chunk, Document, Extraction, PipelineRun, ReviewRecord
from litkb.pipeline.types import RunStats

# JSON Schema draft(与 ExtractionSchema 元校验一致)
_DRAFT = "https://json-schema.org/draft/2020-12/schema"

# 解析 "$id" 形如 "claim.v1" → (schema_id="claim", schema_version=1)
_SCHEMA_ID_RE = re.compile(r"^(?P<name>.+)\.v(?P<ver>\d+)$")

# W13:source_span 模糊锚定阈值(difflib partial ratio,0–1;用 stdlib 避免引 rapidfuzz)
ANCHOR_MIN_SCORE = 0.85
# 锚定失败时 confidence 降级系数(降级后多半跌破阈值 → 进人审)
_ANCHOR_FAIL_PENALTY = 0.5


def split_schema_id(dollar_id: str) -> tuple[str, int]:
    """把 schema 的 ``$id``(如 "claim.v1")拆成 (名称, 整数版本);无版本后缀 → (原值, 1)。"""
    m = _SCHEMA_ID_RE.match(dollar_id)
    if m:
        return m.group("name"), int(m.group("ver"))
    return dollar_id, 1


def _array_schema(object_schema: dict) -> dict:
    """把单条对象 schema 包装为"0..N 条数组"schema 供整体校验。

    剥离对象 schema 的 ``$schema`` / ``$id``(它们是文档级元数据,作为子 schema 时多余),
    保留 type/required/properties/additionalProperties 等约束。
    """
    item = {k: v for k, v in object_schema.items() if k not in ("$schema", "$id")}
    return {"$schema": _DRAFT, "type": "array", "items": item}


def render_extraction_prompt(
    pack: DomainPack, object_schema: dict, chunk_text: str
) -> str:
    """渲染领域 extraction.j2(领域无关:模板与 schema 全在 domains/)。"""
    schema_json = json.dumps(object_schema, ensure_ascii=False, indent=2)
    template = jinja2.Environment(autoescape=False).from_string(  # noqa: S701 纯文本 prompt
        pack.prompts["extraction"].source
    )
    return template.render(schema_json=schema_json, chunk_text=chunk_text)


def extract_chunk(
    client: LLMClient, pack: DomainPack, schema_dollar_id: str, chunk_text: str
) -> list[dict]:
    """对单个 chunk 按某 schema 提取:渲染 → LLM JSON 数组 → schema 校验 + 重试。

    Returns:
        提取对象列表(0..N);空数组表示该 chunk 无可提取内容。

    Raises:
        LLMError(含 LLMJsonValidationError):重试耗尽仍非法 JSON / schema 不通过。
    """
    eschema = pack.schemas[schema_dollar_id]
    ext_cfg = pack.pipeline.extraction
    prompt = render_extraction_prompt(pack, eschema.json_schema, chunk_text)
    request = LLMRequest(
        messages=[{"role": "user", "content": prompt}],
        model=ext_cfg.model,
        temperature=ext_cfg.temperature,
        json_mode=True,
        json_schema=_array_schema(eschema.json_schema),
    )
    _resp, parsed = client.complete_json(request)
    # 数组包装 schema 已保证 parsed 是 list[对象];防御性兜底
    return list(parsed) if isinstance(parsed, list) else []


# ---------------------------------------------------------------------------
# 引文锚定 + 置信度策略(§5 ⑤ check2/3,W13);纯函数,仅依赖 stdlib difflib
# ---------------------------------------------------------------------------


def normalize_for_anchor(text: str) -> str:
    """锚定归一:折叠空白 + casefold(容忍空白/大小写差异)。"""
    return " ".join(text.split()).casefold()


def _partial_ratio(short: str, long: str) -> float:
    """short 在 long 中的最佳对齐相似度(0–1),模拟 rapidfuzz partial_ratio。"""
    if not short:
        return 0.0
    if len(short) >= len(long):
        return difflib.SequenceMatcher(None, short, long, autojunk=False).ratio()
    best = 0.0
    matcher = difflib.SequenceMatcher(None, short, long, autojunk=False)
    for block in matcher.get_matching_blocks():
        start = max(0, block.b - block.a)
        window = long[start : start + len(short)]
        ratio = difflib.SequenceMatcher(None, short, window, autojunk=False).ratio()
        if ratio > best:
            best = ratio
    return best


def anchor_source_span(
    source_span: str, chunk_text: str, *, min_score: float = ANCHOR_MIN_SCORE
) -> tuple[bool, float]:
    """source_span 能否在 chunk 原文中(容忍空白)模糊匹配到。

    Returns:
        (anchored, score):归一后子串命中 → (True, 1.0);否则取最佳 partial ratio。
    """
    ns = normalize_for_anchor(source_span)
    nc = normalize_for_anchor(chunk_text)
    if not ns:
        return (False, 0.0)
    if ns in nc:
        return (True, 1.0)
    score = round(_partial_ratio(ns, nc), 4)
    return (score >= min_score, score)


@dataclass
class ExtractionVerdict:
    """对单条提取物的锚定 + 置信度裁决(纯数据)。"""

    confidence: float | None   # 锚定失败已降级
    anchored: bool
    anchor_score: float
    needs_review: bool
    review_reason: str | None


def evaluate_extraction(
    *,
    source_span: str,
    confidence: float | None,
    chunk_text: str,
    confidence_threshold: float,
    anchor_min_score: float = ANCHOR_MIN_SCORE,
) -> ExtractionVerdict:
    """check2(锚定)+ check3(置信度阈值)→ 是否进人审 + 降级后的 confidence。"""
    anchored, score = anchor_source_span(
        source_span, chunk_text, min_score=anchor_min_score
    )
    conf = confidence
    reasons: list[str] = []
    if not anchored:
        reasons.append(f"source_span 锚定失败(score={score})")
        if conf is not None:
            conf = round(conf * _ANCHOR_FAIL_PENALTY, 4)
    if conf is not None and conf < confidence_threshold:
        reasons.append(f"confidence {conf} < 阈值 {confidence_threshold}")
    return ExtractionVerdict(
        confidence=conf,
        anchored=anchored,
        anchor_score=score,
        needs_review=bool(reasons),
        review_reason="; ".join(reasons) or None,
    )


def extract_run(
    session: Session,
    *,
    pack: DomainPack,
    client: LLMClient,
    schema_ids: Sequence[str] | None = None,
    doc_ids: Sequence[int] | None = None,
    retry_failed: bool = False,
    batch_size: int | None = None,
) -> RunStats:
    """提取一批 ``chunked`` 文档的 chunk:提取 → 锚定+置信度裁决 → 写库 → 状态流转。

    W12 核心 + W13 锚定与批处理:
      - check1:JSON Schema 校验 + 重试(extract_chunk)
      - check2:source_span 模糊锚定;失败 → 降 confidence + 进人审
      - check3:confidence < pipeline.yaml 阈值 → 进人审队列(写 review_record)
      - 批处理 / 断点续跑:batch_size 不为 None 时每批 commit(进度持久化);
        retry_failed 时同时重试 ``extract_failed`` 文档(其无既有提取物,不会重复)

    Args:
        session: 数据库会话。batch_size=None 时不内部 commit(调用方提交,W12 行为)。
        pack: 领域包;提供 schemas、extraction 运行参数(含 confidence_threshold)、config_version。
        client: 注入的 LLMClient(真实 provider 或 MockLLMProvider)。
        schema_ids: 目标 schema 的 ``$id`` 子集;None → pack.schemas 全部。
        doc_ids: 文档 ID 子集;None → 全部符合状态的文档。
        retry_failed: True 时把 ``extract_failed`` 一并纳入(失败重试)。
        batch_size: 每处理这么多文档 commit 一次(断点续跑);None → 不内部 commit。

    Returns:
        RunStats:extracted / extract_failed(文档)/ extractions(行)/
        needs_review(进队列行)/ anchor_failed / chunk_schema_failed(已隔离,Tip 9)。
    """
    stats = RunStats(stage="extract")
    stamp = config_version_stamp(pack)
    ext_cfg = pack.pipeline.extraction
    threshold = ext_cfg.confidence_threshold
    targets = list(schema_ids) if schema_ids is not None else list(pack.schemas)

    run = PipelineRun(
        stage="extract",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "schema_ids": targets,
            "model": ext_cfg.model,
            "temperature": ext_cfg.temperature,
            "confidence_threshold": threshold,
            "anchor_min_score": ANCHOR_MIN_SCORE,
        },
    )
    session.add(run)

    consume = ["chunked"]
    if retry_failed:
        consume.append("extract_failed")
    query = select(Document).where(Document.status.in_(consume))
    if doc_ids is not None:
        query = query.where(Document.id.in_(doc_ids))
    query = query.order_by(Document.id)
    docs = session.scalars(query).all()

    # 预解析 schema_id/version(避免每行重复解析)
    parsed_ids = {sid: split_schema_id(pack.schemas[sid].schema_id) for sid in targets}

    processed = 0
    for doc in docs:
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.order)
        ).all()
        had_success = False
        had_failure = False

        for chunk in chunks:
            for sid in targets:
                try:
                    items = extract_chunk(client, pack, sid, chunk.text)
                except LLMError as exc:
                    had_failure = True
                    stats.bump("chunk_schema_failed")
                    stats.errors.append(
                        f"chunk #{chunk.id} schema {sid}: extraction failed: {exc}"
                    )
                    continue

                had_success = True
                name, version = parsed_ids[sid]
                for item in items:
                    verdict = evaluate_extraction(
                        source_span=str(item.get("source_span", "")),
                        confidence=item.get("confidence"),
                        chunk_text=chunk.text,
                        confidence_threshold=threshold,
                    )
                    extraction = Extraction(
                        chunk_id=chunk.id,
                        schema_id=name,
                        schema_version=version,
                        payload=item,
                        source_span=str(item.get("source_span", "")),
                        confidence=verdict.confidence,
                        status="auto",
                        prompt_version=None,  # 提示词暂无显式版本(见 HANDOFF TODO)
                        model_id=ext_cfg.model,
                        config_version=stamp,
                    )
                    session.add(extraction)
                    stats.bump("extractions")
                    if not verdict.anchored:
                        stats.bump("anchor_failed")
                    if verdict.needs_review:
                        session.flush()  # 取 extraction.id 作为 review 目标
                        session.add(
                            ReviewRecord(
                                target_type="extraction",
                                target_id=extraction.id,
                                verdict=None,  # 待人审(队列信号)
                                note=verdict.review_reason,
                            )
                        )
                        stats.bump("needs_review")

        if not chunks:
            stats.bump("skipped")
            continue
        if had_failure and not had_success:
            doc.status = "extract_failed"
            stats.bump("extract_failed")
        else:
            doc.status = "extracted"
            stats.bump("extracted")
        doc.config_version = stamp

        processed += 1
        if batch_size is not None and processed % batch_size == 0:
            session.commit()  # 批处理断点续跑:已完成批次持久化

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    if batch_size is not None:
        session.commit()
    return stats
