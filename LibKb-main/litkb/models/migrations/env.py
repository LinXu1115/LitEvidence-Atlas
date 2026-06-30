"""Alembic 环境:URL 取自 Settings(LITKB_DB_URL),metadata 取自 ORM Base。

离线模式(--sql)只渲染 SQL、不建连接——offline 测试层据此在会话内
校验迁移内容(架构文档 10.2:offline 不碰数据库)。
"""

from alembic import context
from sqlalchemy import create_engine

import litkb.models.tables  # noqa: F401  确保全部表注册进 metadata
from litkb.models import Base

config = context.config
target_metadata = Base.metadata


def _db_url() -> str:
    # 优先级:alembic -x db_url=... > 程序化注入的 sqlalchemy.url > Settings
    x_args = context.get_x_argument(as_dictionary=True)
    if "db_url" in x_args:
        return x_args["db_url"]
    from_ini = config.get_main_option("sqlalchemy.url")
    if from_ini:
        return from_ini
    from litkb.settings import get_settings

    return get_settings().db_url


def run_migrations_offline() -> None:
    context.configure(
        url=_db_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_db_url(), pool_pre_ping=True)
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
