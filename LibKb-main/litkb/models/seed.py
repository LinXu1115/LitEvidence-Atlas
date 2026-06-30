"""demo-seed:向数据库灌入最小演示数据(13.5;经确认归属 W3)。

目的:开发期不跨窗口传库文件,任何窗口 ``litkb init && litkb demo-seed``
即可获得一套贯穿全部 9 张表证据链的小样本,供后续窗口手动验证查询/导出。

幂等:以固定 ``DEMO_FILE_HASH`` 判断是否已播种;重跑直接返回零计数。
所有产出记录写入 config_version 戳(Tip 6;来源 = DomainPack 各 version 字段)。
"""

from __future__ import annotations

import re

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
    FeedbackEvent,
    PipelineRun,
    ReviewRecord,
)

# 64 个 '0':显然非真实 SHA-256,既当幂等标记,也避免与真实文献撞 hash
DEMO_FILE_HASH = "0" * 64


def seed_demo(session: Session, pack: DomainPack) -> dict[str, int]:
    """灌入演示数据;返回各表新增行数(已播种时全为 0)。

    调用方负责 commit/rollback;本函数只 add + flush。
    """
    already = session.scalar(select(Document.id).where(Document.file_hash == DEMO_FILE_HASH))
    if already is not None:
        return {}

    stamp = config_version_stamp(pack)
    tier_name = pack.evidence_tiers.tiers[0].id if pack.evidence_tiers.tiers else None
    # schema_id 形如 "claim.v2"(§3.3 $id 约定):版本号从后缀解析
    schema_id = sorted(pack.schemas)[0] if pack.schemas else "demo.v1"
    version_match = re.search(r"\.v(\d+)$", schema_id)
    schema_version = int(version_match.group(1)) if version_match else 1

    doc = Document(
        doi="10.0000/litkb.demo",
        title="[DEMO] A minimal seeded document",
        year=2026,
        source="demo-seed",
        file_hash=DEMO_FILE_HASH,
        file_path=None,  # 演示数据无对应 PDF
        status="parsed",
        relevance_score=0.91,
        relevance_label="relevant",
        config_version=stamp,
    )
    chunk1 = Chunk(
        document=doc,
        section_path="1 Introduction",
        text="[DEMO] First seeded chunk. Treatment X improved outcome Y in the pilot study.",
        token_count=14,
        order=0,
    )
    chunk2 = Chunk(
        document=doc,
        section_path="3.2 Results",
        text="[DEMO] Second seeded chunk. The effect of X on Y was positive and significant.",
        token_count=14,
        order=1,
    )
    subject = Entity(
        canonical_name="[DEMO] Treatment X", category="intervention", status="confirmed"
    )
    outcome = Entity(canonical_name="[DEMO] Outcome Y", category="outcome", status="confirmed")
    extraction = Extraction(
        chunk=chunk1,
        schema_id=schema_id,
        schema_version=schema_version,
        payload={"subject": "[DEMO] Treatment X", "outcome": "[DEMO] Outcome Y"},
        source_span="Treatment X improved outcome Y in the pilot study.",
        confidence=0.88,
        status="auto",
        prompt_version=1,
        model_id="demo-seed/none",
        config_version=stamp,
    )
    claim = Claim(
        statement="[DEMO] Treatment X improves Outcome Y.",
        # subject/outcome 外键在 flush 取得实体 id 后回填(见下)
        direction="positive",
        aggregate_tier=tier_name,
        conflicted=False,
        config_version=stamp,
    )
    session.add_all([doc, chunk1, chunk2, subject, outcome, extraction, claim])
    session.flush()  # 取得各 id,供下方显式外键行使用

    claim.subject_entity_id = subject.id
    claim.outcome_entity_id = outcome.id
    link = EvidenceLink(
        claim_id=claim.id,
        extraction_id=extraction.id,
        document_id=doc.id,
        tier=tier_name,
        weight=1.0,
    )
    review = ReviewRecord(
        target_type="extraction",
        target_id=extraction.id,
        reviewer="demo-seed",
        verdict="accepted",
        note="[DEMO] seeded review record",
    )
    feedback = FeedbackEvent(
        kind="term_suggest",
        payload={"term": "[DEMO] outcome Y", "reason": "seeded example"},
        applied=False,
    )
    run = PipelineRun(
        stage="demo-seed",
        status="succeeded",
        config_snapshot={"config_version": stamp},
        stats={"documents": 1, "chunks": 2},
    )
    session.add_all([link, review, feedback, run])
    session.flush()

    return {
        "document": 1,
        "chunk": 2,
        "entity": 2,
        "extraction": 1,
        "claim": 1,
        "evidence_link": 1,
        "review_record": 1,
        "feedback_event": 1,
        "pipeline_run": 1,
    }
