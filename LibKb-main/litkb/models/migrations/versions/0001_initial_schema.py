"""W3 初始表结构:CREATE EXTENSION vector + §4 全部 9 张表

Revision ID: 0001
Revises:
Create Date: 2026-06-12

迁移脚本即唯一真相(13.5):本文件冻结 W3 时点的表结构;
之后任何结构演进都走新迁移,不回头改这里。
约束/索引名与 litkb/models/base.py 的命名约定逐一对应(offline 测试强制比对)。
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # pgvector 扩展(W3 验收点);IF NOT EXISTS 保证幂等
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "document",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("doi", sa.String(255)),
        sa.Column("title", sa.Text()),
        sa.Column("year", sa.Integer()),
        sa.Column("source", sa.String(255)),
        sa.Column("file_hash", sa.String(64), nullable=False),
        sa.Column("file_path", sa.Text()),
        sa.Column("parse_status", sa.String(32)),
        sa.Column("relevance_score", sa.Float()),
        sa.Column("relevance_label", sa.String(32)),
        sa.Column("config_version", sa.String(255)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_document"),
        sa.UniqueConstraint("file_hash", name="uq_document_file_hash"),
    )
    op.create_index(
        "uq_document_doi_notnull",
        "document",
        ["doi"],
        unique=True,
        postgresql_where=sa.text("doi IS NOT NULL"),
    )

    op.create_table(
        "entity",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("canonical_name", sa.Text(), nullable=False),
        sa.Column("category", sa.String(255)),
        sa.Column(
            "aliases", ARRAY(sa.Text()), server_default=sa.text("'{}'::text[]"), nullable=False
        ),
        sa.Column("status", sa.String(16), server_default="candidate", nullable=False),
        sa.Column("merged_into", sa.BigInteger()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_entity"),
        sa.CheckConstraint(
            "status IN ('confirmed', 'candidate')", name="status_enum"
        ),
        sa.UniqueConstraint("canonical_name", "category", name="uq_entity_canonical_name"),
        sa.ForeignKeyConstraint(
            ["merged_into"], ["entity.id"], name="fk_entity_merged_into_entity",
            ondelete="SET NULL",
        ),
    )

    op.create_table(
        "chunk",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("section_path", sa.Text()),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer()),
        sa.Column("order", sa.Integer(), nullable=False),
        # D3:无定维 vector;向量索引推迟 W11(嵌入模型/维度选定后)
        sa.Column("embedding", Vector()),
        sa.Column("embedding_model", sa.String(255)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_chunk"),
        sa.UniqueConstraint("document_id", "order", name="uq_chunk_document_id"),
        sa.ForeignKeyConstraint(
            ["document_id"], ["document.id"], name="fk_chunk_document_id_document",
            ondelete="CASCADE",
        ),
    )
    op.create_index("ix_chunk_document_id", "chunk", ["document_id"])

    op.create_table(
        "extraction",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("chunk_id", sa.BigInteger(), nullable=False),
        sa.Column("schema_id", sa.String(255), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("payload", JSONB(), nullable=False),
        sa.Column("source_span", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float()),
        sa.Column("status", sa.String(16), server_default="auto", nullable=False),
        sa.Column("prompt_version", sa.Integer()),
        sa.Column("model_id", sa.String(255)),
        sa.Column("config_version", sa.String(255)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_extraction"),
        sa.CheckConstraint(
            "status IN ('auto', 'accepted', 'rejected', 'edited')",
            name="status_enum",
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"], ["chunk.id"], name="fk_extraction_chunk_id_chunk", ondelete="CASCADE"
        ),
    )
    op.create_index("ix_extraction_chunk_id", "extraction", ["chunk_id"])
    op.create_index("ix_extraction_status", "extraction", ["status"])

    op.create_table(
        "claim",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("statement", sa.Text(), nullable=False),
        sa.Column("subject_entity_id", sa.BigInteger()),
        sa.Column("outcome_entity_id", sa.BigInteger()),
        sa.Column("direction", sa.String(32)),
        sa.Column("aggregate_tier", sa.String(64)),
        sa.Column("conflicted", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("config_version", sa.String(255)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_claim"),
        sa.ForeignKeyConstraint(
            ["subject_entity_id"], ["entity.id"], name="fk_claim_subject_entity_id_entity",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["outcome_entity_id"], ["entity.id"], name="fk_claim_outcome_entity_id_entity",
            ondelete="SET NULL",
        ),
    )
    op.create_index("ix_claim_subject_entity_id", "claim", ["subject_entity_id"])
    op.create_index("ix_claim_outcome_entity_id", "claim", ["outcome_entity_id"])

    op.create_table(
        "evidence_link",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("claim_id", sa.BigInteger(), nullable=False),
        sa.Column("extraction_id", sa.BigInteger(), nullable=False),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("tier", sa.String(64)),
        sa.Column("weight", sa.Float()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_evidence_link"),
        sa.UniqueConstraint("claim_id", "extraction_id", name="uq_evidence_link_claim_id"),
        sa.ForeignKeyConstraint(
            ["claim_id"], ["claim.id"], name="fk_evidence_link_claim_id_claim",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["extraction_id"], ["extraction.id"],
            name="fk_evidence_link_extraction_id_extraction", ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["document.id"], name="fk_evidence_link_document_id_document",
            ondelete="CASCADE",
        ),
    )
    op.create_index("ix_evidence_link_document_id", "evidence_link", ["document_id"])
    op.create_index("ix_evidence_link_extraction_id", "evidence_link", ["extraction_id"])

    op.create_table(
        "review_record",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("target_type", sa.String(32), nullable=False),
        sa.Column("target_id", sa.BigInteger(), nullable=False),
        sa.Column("reviewer", sa.String(255)),
        sa.Column("verdict", sa.String(32)),
        sa.Column("corrected_payload", JSONB()),
        sa.Column("note", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_review_record"),
    )
    op.create_index("ix_review_record_target", "review_record", ["target_type", "target_id"])

    op.create_table(
        "feedback_event",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("payload", JSONB(), nullable=False),
        sa.Column("applied", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_feedback_event"),
        sa.CheckConstraint(
            "kind IN ('threshold_adjust', 'term_suggest', 'fewshot_add')",
            name="kind_enum",
        ),
    )

    op.create_table(
        "pipeline_run",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("stage", sa.String(64), nullable=False),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("status", sa.String(32)),
        sa.Column("config_snapshot", JSONB()),
        sa.Column("stats", JSONB()),
        sa.PrimaryKeyConstraint("id", name="pk_pipeline_run"),
    )
    op.create_index("ix_pipeline_run_stage", "pipeline_run", ["stage"])


def downgrade() -> None:
    # 依赖逆序删表;扩展不删(可能被库内其他对象使用,且 init 幂等不受影响)
    op.drop_table("evidence_link")
    op.drop_table("review_record")
    op.drop_table("feedback_event")
    op.drop_table("pipeline_run")
    op.drop_table("extraction")
    op.drop_table("claim")
    op.drop_table("chunk")
    op.drop_table("entity")
    op.drop_table("document")
