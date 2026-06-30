"""全部 ORM 表(架构文档 §4,9 张)。

证据链:Document ─1:N→ Chunk ─1:N→ Extraction ─N:1→ Claim ─1:N→ EvidenceLink。
ReviewRecord / FeedbackEvent 通过多态外键(target_type + target_id)可挂任意对象,
因此数据库层不对其建 FK(§4 原文设计)。

与 §4 字面的全部偏差已在 W3 计划中以 D1–D11 编号经用户确认:
- D1  时间戳列(TimestampMixin / CreatedAtMixin)
- D2  document.file_path(§4 存储选型:"数据库只存路径")
- D3  chunk.embedding 为无定维 vector、可空;embedding_model 记录模型 ID(§5 ④');
      向量索引推迟到 W11(嵌入模型选定、维度落定之后)
- D4  extraction 加 prompt_version / model_id / config_version(§12 Tip 6 四版本戳)
- D5  claim 加 config_version
- D6  evidence_link 代理主键 id + UNIQUE(claim_id, extraction_id)
- D7  pipeline_run 加 finished_at / status(断点续跑判据,Tip 9)
- D8  状态枚举用 String + CHECK(不用 PG 原生 ENUM)
- D9  document.doi 部分唯一索引(WHERE doi IS NOT NULL);file_hash 全表 UNIQUE
- D10 aliases 用 TEXT[];各 payload/快照用 JSONB

W5 追加(均经用户确认):
- D12 document.parse_status 改名 status(§9 状态机;迁移 0002 RENAME COLUMN)
- D13 document.dup_of_id(FK→document.id,ON DELETE SET NULL;第 3 级去重疑似指向)
- D14 原始文件内容寻址落盘 <data_dir>/store/<hash[:2]>/<hash>.pdf(collect.py,非表结构)
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from litkb.models.base import Base, CreatedAtMixin, TimestampMixin

# 方言自适应列类型(本地 SQLite 零依赖 / 云端 PostgreSQL 原配),见 litkb/models/types.py。
# 这样同一套 ORM 既能用 `Base.metadata.create_all` 在 SQLite 上建表(无需 Docker/pgvector),
# 也能在 PostgreSQL 上经 alembic 迁移建出 JSONB / ARRAY / pgvector 列。
from litkb.models.types import (
    PortableBigInteger,
    PortableEmbedding,
    PortableJSON,
    PortableStringArray as _StrArray,
)

# 兼容别名:下方表定义沿用 JSONB / ARRAY / Vector 这些名字,实际指向可移植类型,
# 既少改动、又一眼能看出语义。
JSONB = PortableJSON
Vector = PortableEmbedding


def ARRAY(_inner=None):  # noqa: N802 - 保持与原 ARRAY(Text()) 调用形态一致
    return _StrArray()

# 状态枚举字面量(§4 原文;D8:CHECK 约束而非原生 ENUM)
EXTRACTION_STATUSES = ("auto", "accepted", "rejected", "edited")
ENTITY_STATUSES = ("confirmed", "candidate")
FEEDBACK_KINDS = ("threshold_adjust", "term_suggest", "fewshot_add")

# D15(W11):嵌入向量维度落定。pgvector 的 HNSW/IVFFlat 索引要求列定维,
# 故 W11 把 D3 的无定维 vector 收敛为 vector(EMBEDDING_DIM) 并建索引(迁移 0003)。
# 该值须与所用嵌入模型输出维度一致(settings 默认 text-embedding-3-small = 1536);
# 改用他维模型(如本地 384/768)需:改此常量 + 新迁移重设列类型 + 重新嵌入。
EMBEDDING_DIM = 1536

# D12:document.status 应用层常量(不进 DB CHECK,枚举随窗口增长)。
# W5 引入 collected / dup_suspect;"parsed" 为 demo-seed 既有值;
# W6 新增 parse_low_quality / parse_failed;W8 新增 cleaned / lang_mismatch;
# W9 新增 rule_passed(通过粗筛,待 LLM)/ out_of_scope(规则或 LLM 判定不相关);
# W10 新增 in_scope / borderline(LLM 三分类;borderline 进人审队列);
# W11 新增 chunked(结构感知切片 + embedding 入库完成);
# W12 新增 extracted(提取完成)/ extract_failed(全部提取 JSON 校验失败);
# W16 新增 graded(证据分级完成,evidence_tier 已落库);
# 后续窗口按 §9 状态机扩展。
DOCUMENT_STATUSES = (
    "collected", "dup_suspect", "parsed", "parse_low_quality", "parse_failed",
    "cleaned", "lang_mismatch", "rule_passed", "out_of_scope",
    "in_scope", "borderline", "chunked", "extracted", "extract_failed",
    "graded",
)


def _in_clause(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{v}'" for v in values)
    return f"{column} IN ({quoted})"


class Document(TimestampMixin, Base):
    """一篇文献;file_hash 用于去重(§4)。"""

    __tablename__ = "document"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    doi: Mapped[str | None] = mapped_column(String(255))
    title: Mapped[str | None] = mapped_column(Text)
    year: Mapped[int | None] = mapped_column(Integer)
    source: Mapped[str | None] = mapped_column(String(255))
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    file_path: Mapped[str | None] = mapped_column(Text)  # D2:库内只存路径,文件按 hash 寻址
    # D12:§4 原文 parse_status,W5 裁决改名为 §9 的 status(全生命周期状态机)。
    # 不加 DB CHECK——枚举随 W6/W8/W9 逐窗口增长,应用层 DOCUMENT_STATUSES 约束。
    status: Mapped[str | None] = mapped_column(String(32))
    # D13:第 3 级去重的疑似指向;ON DELETE SET NULL(目标删除不连坐)
    dup_of_id: Mapped[int | None] = mapped_column(
        PortableBigInteger, ForeignKey("document.id", ondelete="SET NULL")
    )
    relevance_score: Mapped[float | None] = mapped_column(Float)
    relevance_label: Mapped[str | None] = mapped_column(String(32))
    config_version: Mapped[str | None] = mapped_column(String(255))  # D11 字符串戳
    # W16 证据分级:研究类型→tier(study 级属性);rationale 落库供人工抽检/回传错判。
    evidence_tier: Mapped[str | None] = mapped_column(String(64))
    tier_rationale: Mapped[str | None] = mapped_column(Text)
    tier_config_version: Mapped[str | None] = mapped_column(String(255))  # Tip 6 可重跑追踪

    # passive_deletes: ORM 不尝试 SET NULL,交给 DB 的 ON DELETE CASCADE(W3-fix)
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", passive_deletes=True
    )

    __table_args__ = (
        UniqueConstraint("file_hash"),  # D9
        # D9:DOI 允许缺失;存在时唯一(部分唯一索引)
        Index(
            "uq_document_doi_notnull", "doi", unique=True,
            postgresql_where=text("doi IS NOT NULL"),
        ),
    )


class Chunk(CreatedAtMixin, Base):
    """结构感知切片;section_path 如 "3.2 Results"(§4)。"""

    __tablename__ = "chunk"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("document.id", ondelete="CASCADE"), nullable=False
    )
    section_path: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int | None] = mapped_column(Integer)
    order: Mapped[int] = mapped_column(Integer, nullable=False)
    # D3→D15:W11 把无定维 vector 收敛为定维 vector(EMBEDDING_DIM),建 HNSW 余弦索引
    embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model: Mapped[str | None] = mapped_column(String(255))  # §5 ④':模型 ID 入记录

    document: Mapped[Document] = relationship(back_populates="chunks")
    extractions: Mapped[list[Extraction]] = relationship(
        back_populates="chunk", passive_deletes=True
    )

    __table_args__ = (
        UniqueConstraint("document_id", "order"),
        Index("ix_chunk_document_id", "document_id"),
        # 注:pgvector 的 HNSW 余弦索引(ix_chunk_embedding_hnsw)是 PostgreSQL 专有,
        # 不放进 ORM(否则 SQLite 的 create_all 会试图在普通列上建无意义索引);
        # 云端 PostgreSQL 仍由 alembic 迁移 0003 建出该向量索引。
    )


class Extraction(TimestampMixin, Base):
    """LLM 原始产出,人审前后状态分明(§4);四版本戳齐全(D4 / Tip 6)。"""

    __tablename__ = "extraction"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("chunk.id", ondelete="CASCADE"), nullable=False
    )
    schema_id: Mapped[str] = mapped_column(String(255), nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    source_span: Mapped[str] = mapped_column(Text, nullable=False)  # 系统的灵魂(Tip 3)
    confidence: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="auto", server_default=text("'auto'")
    )
    prompt_version: Mapped[int | None] = mapped_column(Integer)  # D4
    model_id: Mapped[str | None] = mapped_column(String(255))  # D4
    config_version: Mapped[str | None] = mapped_column(String(255))  # D4

    chunk: Mapped[Chunk] = relationship(back_populates="extractions")

    __table_args__ = (
        CheckConstraint(_in_clause("status", EXTRACTION_STATUSES), name="status_enum"),
        Index("ix_extraction_chunk_id", "chunk_id"),
        Index("ix_extraction_status", "status"),
    )


class Entity(TimestampMixin, Base):
    """实体注册表;支持合并与回滚(§4)。"""

    __tablename__ = "entity"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    canonical_name: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(String(255))
    aliases: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, default=list
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, server_default="candidate")
    merged_into: Mapped[int | None] = mapped_column(ForeignKey("entity.id", ondelete="SET NULL"))

    __table_args__ = (
        CheckConstraint(_in_clause("status", ENTITY_STATUSES), name="status_enum"),
        UniqueConstraint("canonical_name", "category"),
    )


class Claim(TimestampMixin, Base):
    """跨文献聚合后的知识单元(§4)。"""

    __tablename__ = "claim"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    subject_entity_id: Mapped[int | None] = mapped_column(
        ForeignKey("entity.id", ondelete="SET NULL")
    )
    outcome_entity_id: Mapped[int | None] = mapped_column(
        ForeignKey("entity.id", ondelete="SET NULL")
    )
    direction: Mapped[str | None] = mapped_column(String(32))
    aggregate_tier: Mapped[str | None] = mapped_column(String(64))
    conflicted: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    config_version: Mapped[str | None] = mapped_column(String(255))  # D5

    evidence_links: Mapped[list[EvidenceLink]] = relationship(
        back_populates="claim", passive_deletes=True
    )

    __table_args__ = (
        Index("ix_claim_subject_entity_id", "subject_entity_id"),
        Index("ix_claim_outcome_entity_id", "outcome_entity_id"),
    )


class EvidenceLink(CreatedAtMixin, Base):
    """声明与证据的多对多桥(§4);代理主键供多态审核指向(D6)。"""

    __tablename__ = "evidence_link"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    claim_id: Mapped[int] = mapped_column(
        ForeignKey("claim.id", ondelete="CASCADE"), nullable=False
    )
    extraction_id: Mapped[int] = mapped_column(
        ForeignKey("extraction.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[int] = mapped_column(
        ForeignKey("document.id", ondelete="CASCADE"), nullable=False
    )
    tier: Mapped[str | None] = mapped_column(String(64))
    weight: Mapped[float | None] = mapped_column(Float)

    claim: Mapped[Claim] = relationship(back_populates="evidence_links")

    __table_args__ = (
        UniqueConstraint("claim_id", "extraction_id"),  # D6
        Index("ix_evidence_link_document_id", "document_id"),
        Index("ix_evidence_link_extraction_id", "extraction_id"),
    )


class ReviewRecord(CreatedAtMixin, Base):
    """人工审核记录——反馈机制的原料(§4);多态外键,无 DB 级 FK。"""

    __tablename__ = "review_record"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    target_type: Mapped[str] = mapped_column(String(32), nullable=False)
    target_id: Mapped[int] = mapped_column(PortableBigInteger, nullable=False)
    reviewer: Mapped[str | None] = mapped_column(String(255))
    verdict: Mapped[str | None] = mapped_column(String(32))
    corrected_payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    note: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_review_record_target", "target_type", "target_id"),)


class FeedbackEvent(CreatedAtMixin, Base):
    """改进动作的审计日志(§4);建议 → 人批 → 应用(Tip 5)。"""

    __tablename__ = "feedback_event"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    applied: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))

    __table_args__ = (CheckConstraint(_in_clause("kind", FEEDBACK_KINDS), name="kind_enum"),)


class PipelineRun(Base):
    """每次批处理的快照,便于复现(§4);finished_at/status 供断点续跑(D7)。"""

    __tablename__ = "pipeline_run"

    id: Mapped[int] = mapped_column(PortableBigInteger, primary_key=True)
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        server_default=text("CURRENT_TIMESTAMP"),
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # D7
    status: Mapped[str | None] = mapped_column(String(32))  # D7
    config_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    stats: Mapped[dict[str, Any] | None] = mapped_column(JSONB)

    __table_args__ = (Index("ix_pipeline_run_stage", "stage"),)
