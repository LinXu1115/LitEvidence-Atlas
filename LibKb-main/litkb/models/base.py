"""ORM 基座:DeclarativeBase + 命名约定 + engine/session 工厂。

命名约定(naming convention)让所有约束/索引名确定且可预测,
Alembic 迁移里 drop/alter 才能按名引用——这是迁移可维护性的前提。
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Engine, MetaData, create_engine, event, func
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

# 约束命名约定(SQLAlchemy 官方推荐模板)
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """litkb 全部 ORM 模型的公共基类。"""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class TimestampMixin:
    """created_at / updated_at(D1):服务端默认时间,updated_at 随 UPDATE 刷新。"""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class CreatedAtMixin:
    """仅 created_at(不可变记录:链接 / 审核 / 反馈等追加型表)。"""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


# 进程级 Engine 缓存。Web 服务下每个请求甚至每篇文档都会取 Engine,
# 若每次新建并 dispose,远程连接池需反复握手,极慢。
_DEFAULT_ENGINE: Engine | None = None

# 默认引擎是否已完成「自动建表 + SQLite 自愈」。仅对默认(缓存)引擎做一次,
# 保证任何入口(web / CLI / 853 导入 / 临时脚本)首次触库即得到可写入的结构,
# 无需手动 `litkb init`。显式 db_url 的一次性引擎不在此列,由调用方自管。
_DEFAULT_SCHEMA_READY = False


def _auto_init_default_engine(engine: Engine) -> None:
    """首次创建默认引擎时,对本地 SQLite 自动建表并自愈历史 BIGINT 主键旧库。

    仅 SQLite、仅一次、失败不致命(记录日志并允许下次重试)。可用
    ``LITKB_AUTO_INIT_DB=0`` 关闭(云端 PostgreSQL 走 alembic 时建议关)。
    """
    global _DEFAULT_SCHEMA_READY
    if _DEFAULT_SCHEMA_READY or engine.dialect.name != "sqlite":
        return

    from litkb.settings import get_settings

    if not getattr(get_settings(), "auto_init_db", True):
        return

    _DEFAULT_SCHEMA_READY = True  # 先置位,避免 ensure_schema 内部再触发重入
    try:
        from litkb.models.bootstrap import ensure_schema

        report = ensure_schema(engine)
        if report.healed:
            import logging

            logging.getLogger(__name__).warning(
                "SQLite 旧库主键已自动修复(BIGINT→INTEGER): %s",
                ", ".join(report.healed_tables),
            )
    except Exception:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).exception("默认引擎自动建库失败,稍后重试")
        _DEFAULT_SCHEMA_READY = False  # 允许下次取引擎时再试一次


@event.listens_for(Engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, connection_record):  # noqa: ANN001
    """SQLite 连接上启用外键约束与 WAL。

    本地零依赖部署用 SQLite。SQLite 默认**不**强制外键,而 litkb 的删除链路依赖
    ``ON DELETE CASCADE``(如重导同一 PDF 时先删旧 Document,子表 Chunk/Extraction/…
    需级联删除)。这里在每条 SQLite 连接上打开 ``foreign_keys``,并用 WAL 提升并发读。
    对 PostgreSQL 连接此监听器自动跳过(isinstance 判别)。
    """
    import sqlite3

    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def _engine_kwargs(db_url: str) -> dict:
    """按方言给出合适的 create_engine 参数。

    - SQLite:跨线程共享(FastAPI 用 to_thread 触库),故 ``check_same_thread=False``;
      不传 PostgreSQL 专有的 ``connect_timeout`` / 连接池规格。
    - 其它(PostgreSQL):保留连接池与 10 秒连接超时(连不上时快速失败,而非挂死)。
    """
    if str(db_url).startswith("sqlite"):
        return {
            "pool_pre_ping": True,
            "connect_args": {"check_same_thread": False},
        }
    return {
        "pool_pre_ping": True,
        "pool_recycle": 1800,
        "pool_size": 5,
        "max_overflow": 5,
        "connect_args": {"connect_timeout": 10},
    }


def _ensure_sqlite_parent_dir(db_url: str) -> None:
    """SQLite:确保数据库文件的父目录存在,避免 unable to open database file。

    任何入口(init / 导入 / web)第一次触库都会经过 get_engine,在此统一兜底建目录,
    使其与命令运行目录无关。对非 sqlite(PostgreSQL 等)直接跳过。
    """
    if not str(db_url).startswith("sqlite"):
        return
    from pathlib import Path

    from sqlalchemy.engine import make_url

    url = make_url(str(db_url))
    if url.database and url.database not in (":memory:", ""):
        db_path = Path(url.database)
        if not db_path.is_absolute():
            db_path = (Path.cwd() / db_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)


def get_engine(db_url: str | None = None) -> Engine:
    """获取 Engine;缺省取 Settings(LITKB_DB_URL)并进程级缓存复用。

    显式传入 db_url 时新建一次性 Engine(测试/CLI 用,保持隔离);
    缺省调用复用同一个带连接池的 Engine,避免每请求重复建连。
    引擎参数按方言自适应(SQLite 本地零依赖 / PostgreSQL 云端原配)。
    """
    if db_url is not None:
        _ensure_sqlite_parent_dir(db_url)
        return create_engine(db_url, **_engine_kwargs(db_url))

    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        from litkb.settings import get_settings

        url = get_settings().db_url
        _ensure_sqlite_parent_dir(url)
        _DEFAULT_ENGINE = create_engine(url, **_engine_kwargs(url))
    # 首次取用默认引擎即确保结构就绪(SQLite 自动建表+自愈;幂等,仅一次)。
    _auto_init_default_engine(_DEFAULT_ENGINE)
    return _DEFAULT_ENGINE


def get_sessionmaker(engine: Engine | None = None) -> sessionmaker[Session]:
    """构造 Session 工厂;engine 缺省由 :func:`get_engine` 提供。"""
    return sessionmaker(bind=engine or get_engine(), expire_on_commit=False)
