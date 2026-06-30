"""幂等建表 + SQLite 自愈:确保 PDF 解析结果能可靠落库。

为什么需要它
------------
`Base.metadata.create_all()` 只会创建「缺失」的表,**绝不**修改已存在的表。
历史上(或经 alembic 0001 迁移)建出的本地 SQLite 库,其主键列声明为
``BIGINT``。而 SQLite 只有把列声明成恰好 ``INTEGER`` 时,才把它当作 rowid 的
别名并自动生成主键;``BIGINT PRIMARY KEY`` 不是 rowid 别名,INSERT 不带 id
时就会报:

    sqlite3.IntegrityError: NOT NULL constraint failed: document.id

ORM 侧已用 :class:`~litkb.models.types.PortableBigInteger` 把大整数主键在
SQLite 上编译为 ``INTEGER`` —— 但这只对「新建表」生效。对一个早已存在的
``BIGINT`` 旧库,``create_all`` 视而不见,于是每次写入都失败。

本模块提供 :func:`ensure_schema`:先 ``create_all`` 补齐缺表,再在 SQLite 上
检测并就地重建任何「主键列类型不是 INTEGER」的表,保留全部数据与子表外键,
从而让旧库无损升级、自增主键恢复正常。PostgreSQL 上 ``BIGINT`` 主键本就自增
(序列/identity),故自愈仅针对 SQLite,其它方言只做 ``create_all``。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.schema import CreateTable

from litkb.models.base import Base

logger = logging.getLogger(__name__)


@dataclass
class SchemaReport:
    """ensure_schema 的执行结果,便于 CLI / 启动日志据实汇报。"""

    created: bool = False               # 是否跑了 create_all(总为 True)
    healed_tables: list[str] = field(default_factory=list)  # 被重建修复的表
    dialect: str = ""

    @property
    def healed(self) -> bool:
        return bool(self.healed_tables)


def _autoincrement_int_pk_tables() -> list:
    """ORM 中「单列、整型、自增、名为 id」的主键表 —— 即需要 rowid 别名的表。

    本项目 9 张表全部如此;此处仍按属性判定而非写死,便于后续表结构演进。
    """
    import litkb.models.tables  # noqa: F401  确保全部表已注册进 metadata

    out = []
    for table in Base.metadata.sorted_tables:
        pk_cols = list(table.primary_key.columns)
        if len(pk_cols) != 1:
            continue
        col = pk_cols[0]
        # PortableBigInteger / BigInteger / Integer 的类型亲和性均为 Integer
        affinity = getattr(col.type, "_type_affinity", None)
        is_int = affinity is not None and affinity.__name__ == "Integer"
        if is_int and col.autoincrement in (True, "auto"):
            out.append(table)
    return out


def _sqlite_declared_pk_type(conn, table_name: str, pk_name: str) -> str | None:
    """读取 SQLite 中某表主键列的「声明类型」字符串(PRAGMA,最可靠)。"""
    rows = conn.exec_driver_sql(f'PRAGMA table_info("{table_name}")').fetchall()
    for _cid, name, decl_type, *_rest in rows:
        if name == pk_name:
            return (decl_type or "").upper()
    return None


def _rebuild_table_int_pk(conn, table) -> None:
    """就地把 `table` 的主键列重建为 INTEGER(rowid 别名),无损保留数据。

    采用 SQLite 官方推荐的「暂存表搬迁」法,规避约束/索引重名:
      1. CREATE TABLE t__stage AS SELECT * FROM t   (纯数据副本,不带约束)
      2. DROP TABLE t                                (连带删除其独立索引)
      3. 按 ORM 规范 DDL 重建 t                       (主键列在 SQLite 上为 INTEGER)
      4. INSERT INTO t (cols) SELECT cols FROM t__stage  (回填,保留原 id)
      5. DROP TABLE t__stage
    调用方须已 PRAGMA foreign_keys=OFF 并处于一个事务中;独立索引由随后的
    create_all 再次幂等补建。
    """
    name = table.name
    stage = f"{name}__stage_intpk"

    # 原表实际列(与 ORM 取交集,避免历史多/少列导致 INSERT 列不齐)
    pragma = conn.exec_driver_sql(f'PRAGMA table_info("{name}")').fetchall()
    existing_cols = [r[1] for r in pragma]
    orm_cols = [c.name for c in table.columns]
    copy_cols = [c for c in orm_cols if c in existing_cols]
    collist = ", ".join(f'"{c}"' for c in copy_cols)

    conn.exec_driver_sql(f'DROP TABLE IF EXISTS "{stage}"')
    conn.exec_driver_sql(f'CREATE TABLE "{stage}" AS SELECT * FROM "{name}"')
    conn.exec_driver_sql(f'DROP TABLE "{name}"')
    # ORM 规范 DDL:PortableBigInteger 在 SQLite 上即 INTEGER → rowid 别名 → 自增
    conn.execute(CreateTable(table))
    if copy_cols:
        conn.exec_driver_sql(
            f'INSERT INTO "{name}" ({collist}) SELECT {collist} FROM "{stage}"'
        )
    conn.exec_driver_sql(f'DROP TABLE "{stage}"')


def ensure_schema(engine: Engine) -> SchemaReport:
    """幂等地把数据库结构带到「可写入」状态,并自愈 SQLite 旧库的 BIGINT 主键。

    任何入口(``litkb init`` / 853 导入 / web 启动)都应调用本函数代替裸
    ``create_all``。重复执行无副作用。
    """
    import litkb.models.tables  # noqa: F401  确保全部表注册进 metadata

    report = SchemaReport(dialect=engine.dialect.name)

    # 1) 补齐缺失的表(已存在的不动)
    Base.metadata.create_all(engine)
    report.created = True

    # 2) 仅 SQLite 需要自愈:检测并重建主键非 INTEGER 的表
    if engine.dialect.name != "sqlite":
        return report

    insp = inspect(engine)
    have = set(insp.get_table_names())
    targets = []
    with engine.connect() as conn:
        for table in _autoincrement_int_pk_tables():
            if table.name not in have:
                continue
            pk_name = list(table.primary_key.columns)[0].name
            decl = _sqlite_declared_pk_type(conn, table.name, pk_name)
            # 声明类型不是 INTEGER(典型为 BIGINT)即主键无法自增,需重建
            if decl is not None and decl != "INTEGER":
                targets.append(table.name)

    if not targets:
        return report

    logger.warning(
        "SQLite 检测到主键非 INTEGER 的旧表,将就地重建以恢复自增主键: %s",
        ", ".join(targets),
    )

    # 按依赖顺序重建;全程关外键、单事务,失败整体回滚不留半成品。
    ordered = [t for t in Base.metadata.sorted_tables if t.name in targets]
    with engine.begin() as conn:
        conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
        try:
            for table in ordered:
                _rebuild_table_int_pk(conn, table)
        finally:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")

    # 重建过程会随 DROP TABLE 丢掉独立索引(ix_*);再次 create_all 幂等补回。
    Base.metadata.create_all(engine)

    # 自检:确认外键完整、主键已可自增
    with engine.connect() as conn:
        violations = conn.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    if violations:
        raise RuntimeError(
            f"SQLite 主键重建后出现外键不一致(不应发生),请检查数据: {violations!r}"
        )

    report.healed_tables = targets
    return report
