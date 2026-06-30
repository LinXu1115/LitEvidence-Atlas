"""litkb.models —— ORM 模型 + Alembic 迁移(架构文档 §4 / §9,W3 交付)。

公开接口:
    Base / get_engine / get_sessionmaker
    9 张表的 ORM 类(Document … PipelineRun)
迁移位于 litkb/models/migrations/(alembic.ini 在仓库根)。
"""

from litkb.models.base import Base, get_engine, get_sessionmaker
from litkb.models.bootstrap import SchemaReport, ensure_schema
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

__all__ = [
    "Base",
    "Chunk",
    "Claim",
    "Document",
    "Entity",
    "EvidenceLink",
    "Extraction",
    "FeedbackEvent",
    "PipelineRun",
    "ReviewRecord",
    "SchemaReport",
    "ensure_schema",
    "get_engine",
    "get_sessionmaker",
]
