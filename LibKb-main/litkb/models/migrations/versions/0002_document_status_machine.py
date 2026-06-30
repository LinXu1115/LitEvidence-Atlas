"""W5 文档状态机:parse_status 改名 status(D12)+ dup_of_id 疑似指向(D13)

Revision ID: 0002
Revises: 0001
Create Date: 2026-06-13

D12:§4 原文 parse_status 与 §9 "状态机驱动(document.status)" 矛盾,
经用户确认裁决为 status——字段承载全生命周期,不止解析阶段。
RENAME COLUMN 非破坏性,W3/W4 演示数据无损。
不加 DB CHECK:该枚举随 W6/W8/W9 逐窗口增长,改为应用层
DOCUMENT_STATUSES 常量约束(与 D8 的封闭枚举不同)。

D13:第 3 级去重(标题模糊匹配)的疑似行需指向匹配文档,
否则审核员无从裁决(Tip 3 可追溯性同理)。
ON DELETE SET NULL:目标删除不连坐疑似行。
约束名 fk_document_dup_of_id_document 与 base.py 命名约定一致
(offline 测试强制比对)。
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column("document", "parse_status", new_column_name="status")
    op.add_column("document", sa.Column("dup_of_id", sa.BigInteger(), nullable=True))
    op.create_foreign_key(
        "fk_document_dup_of_id_document",
        "document",
        "document",
        ["dup_of_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint("fk_document_dup_of_id_document", "document", type_="foreignkey")
    op.drop_column("document", "dup_of_id")
    op.alter_column("document", "status", new_column_name="parse_status")
