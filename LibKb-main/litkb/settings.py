"""全局运行配置:全部由环境变量 / .env 驱动,前缀 LITKB_。

密钥规则(架构文档 13.3):LLM 密钥只走环境变量 LITKB_LLM_API_KEY,代码永不硬编码。
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# 每个用户通用的本地数据目录:~/.litkb
# 不随命令运行目录变化,任何用户、任何工作目录下都指向同一个本地数据库文件。
LITKB_HOME = Path.home() / ".litkb"
DEFAULT_DB_PATH = LITKB_HOME / "litkb.db"
DEFAULT_DB_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


class Settings(BaseSettings):
    """litkb 全局配置。

    字段默认值与 docker-compose.yml / .env.example 保持一致,
    保证零配置即可对接本地开发环境。
    """

    model_config = SettingsConfigDict(
        env_prefix="LITKB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_url: str = DEFAULT_DB_URL
    # 本地 SQLite:首次取用默认引擎时自动建表 + 自愈旧库(BIGINT 主键→INTEGER)。
    # 置 0 可关闭(如云端 PostgreSQL 由 alembic 管控结构、或测试需手动建库时)。
    auto_init_db: bool = True
    llm_api_key: str | None = None
    data_dir: Path = LITKB_HOME
    grobid_url: str = "http://localhost:8070"

    # W4: LLM / Embedding 客户端配置
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    embedding_base_url: str | None = None  # None → 与 llm_base_url 相同
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int | None = 1536
    embedding_api_key: str | None = None  # None → 与 llm_api_key 相同
    llm_cache_dir: Path | None = LITKB_HOME / "llm_cache"
    # 嵌入供应商单次请求最多多少条 input;部分 OpenAI-compatible provider
    # 实际上限为 10。EmbeddingClient 会在超过该上限时透明分批。
    embedding_max_inputs: int = 10
    llm_max_retries: int = 2
    llm_json_max_retries: int = 2
    llm_timeout: float = 120.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程级单例;测试中可用 ``get_settings.cache_clear()`` 重置。"""
    return Settings()
