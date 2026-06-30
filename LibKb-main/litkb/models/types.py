"""可移植列类型:同一套 ORM 既能跑 PostgreSQL(云端原配),也能跑 SQLite(本地零依赖)。

背景:原始 schema 用了三个 PostgreSQL 专有类型——pgvector 的 ``Vector``、
``JSONB`` 与 ``ARRAY(Text)``。它们让本地分发必须先起一个 Postgres+pgvector 的
Docker 容器。本模块用 :class:`~sqlalchemy.types.TypeDecorator` 把这三者收敛成
「方言自适应」类型:

- 在 ``postgresql`` 上仍编译为 ``Vector`` / ``JSONB`` / ``ARRAY(Text)``(行为不变);
- 在其它方言(主要是 ``sqlite``)上退化为通用 ``JSON``,从而无需 Postgres、
  无需 Docker 即可建表与读写。

设计要点:
- pgvector 只在 PostgreSQL 分支里**惰性导入**,故 SQLite 环境完全不依赖该包能否安装。
- 853 工作流导入 litkb schema 时 ``embedding`` 恒为 ``None``、``aliases`` 为字符串数组、
  各 ``payload`` 为 dict——这些都能在通用 ``JSON`` 上无损往返。
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import JSON, BigInteger, Integer, Text
from sqlalchemy.types import TypeDecorator


class PortableBigInteger(TypeDecorator):
    """PostgreSQL 上是 ``BigInteger``,SQLite 上退化为 ``Integer``。

    背景:SQLite 的自增主键只对「INTEGER PRIMARY KEY」生效。若主键声明为
    BIGINT,SQLite 不会把它当成 rowid 别名,INSERT 时 id 不会自动生成,
    导致 ``NOT NULL constraint failed: <table>.id``。把大整数列在 SQLite 上
    编译为 ``INTEGER``,主键即恢复自增;PostgreSQL 仍用 64 位 ``BIGINT``,
    行为不变。普通(非主键)大整数列同样安全:SQLite 的 INTEGER 本身即 64 位。
    """

    impl = BigInteger
    cache_ok = True

    def load_dialect_impl(self, dialect):  # noqa: D401
        if dialect.name == "postgresql":
            return dialect.type_descriptor(BigInteger())
        return dialect.type_descriptor(Integer())


class PortableJSON(TypeDecorator):
    """PostgreSQL 上是 ``JSONB``,其它方言(SQLite)上是通用 ``JSON``。"""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):  # noqa: D401
        if dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import JSONB

            return dialect.type_descriptor(JSONB())
        return dialect.type_descriptor(JSON())


class PortableStringArray(TypeDecorator):
    """PostgreSQL 上是 ``ARRAY(Text)``,其它方言上是承载字符串列表的通用 ``JSON``。

    通用 ``JSON`` 会把 Python ``list[str]`` 序列化为 JSON 数组并原样读回,
    因此应用层拿到的依旧是 ``list[str]``,无需改动调用方。
    """

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):  # noqa: D401
        if dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import ARRAY

            return dialect.type_descriptor(ARRAY(Text()))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Any, dialect) -> Any:
        # SQLite/JSON 分支:None 落库为 NULL;非 None 统一成 list 再交给 JSON 序列化。
        if dialect.name == "postgresql":
            return value
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    def process_result_value(self, value: Any, dialect) -> Any:
        if value is None:
            return [] if dialect.name != "postgresql" else None
        return list(value) if not isinstance(value, list) else value


class PortableEmbedding(TypeDecorator):
    """PostgreSQL 上是 pgvector 的 ``Vector(dim)``,其它方言上退化为通用 ``JSON``。

    pgvector 仅在 PostgreSQL 分支里惰性导入;SQLite 本地分发不需要它。
    向量维度优先用构造时传入的 ``dim``,否则取 :data:`litkb.models.tables.EMBEDDING_DIM`。
    """

    impl = JSON
    cache_ok = True

    def __init__(self, dim: int | None = None, *args, **kwargs):
        # 不把 dim 透传给 impl(JSON 不接受位置维度参数);仅在 PG 分支用它定维。
        super().__init__()
        self._dim = dim

    def load_dialect_impl(self, dialect):  # noqa: D401
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            dim = self._dim
            if dim is None:
                from litkb.models.tables import EMBEDDING_DIM

                dim = EMBEDDING_DIM
            return dialect.type_descriptor(Vector(dim))
        return dialect.type_descriptor(JSON())
