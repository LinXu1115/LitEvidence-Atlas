"""W11 向量化:chunk.embedding 定维 + HNSW 余弦索引(D15)

Revision ID: 0003
Revises: 0002
Create Date: 2026-06-13

D3 原把 embedding 设为无定维 vector,并把"向量索引"显式推迟到 W11
(嵌入模型与维度落定之后)。本迁移即该落定点:
- 将 chunk.embedding 从 vector 收敛为 vector(EMBEDDING_DIM);
  litkb init 在空表上执行,ALTER TYPE 无数据风险。
- 建 HNSW 余弦索引 ix_chunk_embedding_hnsw(W18 混合检索消费)。

维度取自 litkb.models.tables.EMBEDDING_DIM(单一真相),须与嵌入模型一致;
更换他维模型需新迁移重设列类型并重嵌(见 tables.py D15 注释)。
"""

from alembic import op

from litkb.models.tables import EMBEDDING_DIM

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        f"ALTER TABLE chunk ALTER COLUMN embedding TYPE vector({EMBEDDING_DIM})"
    )
    op.create_index(
        "ix_chunk_embedding_hnsw",
        "chunk",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_chunk_embedding_hnsw", table_name="chunk")
    op.execute("ALTER TABLE chunk ALTER COLUMN embedding TYPE vector")
