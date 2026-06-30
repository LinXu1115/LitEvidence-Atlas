"""W16 证据分级:document 增 evidence_tier / tier_rationale / tier_config_version

Revision ID: 0004
Revises: 0003
Create Date: 2026-06-13

研究类型分级是 study(document)级属性:一篇文献一个研究类型 → 一个 evidence tier。
W17 聚合时把该 tier 写到每条 evidence_link.tier;但 W16 的分级结果(tier + 一句话
rationale)需在 W17 之前就有可查询的归属地(§11 W16 验收:"rationale 落库 + 人工抽检")。
现有表无此归属地(evidence_link 须 W17 建 claim 后才存在,且无 rationale 列),故在
document 上加三列(全部可空、纯增量、不破坏既有行;空库 litkb init 无数据风险):

- evidence_tier:分级结果 tier id(如 T1),引用 evidence_tiers.yaml 的 tier。
- tier_rationale:LLM 给出的一句话理由,供人工抽检/回传错判(◆ 调优窗口)。
- tier_config_version:分级时的 config_version 戳(Tip 6:产出记录版本,便于判断需重跑)。

降级删除三列。
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("document", sa.Column("evidence_tier", sa.String(length=64), nullable=True))
    op.add_column("document", sa.Column("tier_rationale", sa.Text(), nullable=True))
    op.add_column(
        "document", sa.Column("tier_config_version", sa.String(length=255), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("document", "tier_config_version")
    op.drop_column("document", "tier_rationale")
    op.drop_column("document", "evidence_tier")
