"""litkb.config —— Domain Pack 加载与校验(架构文档 §3,W2 交付)。

公开接口(HANDOFF 约定):
    load_domain_pack(path) -> DomainPack
"""

from litkb.config.errors import ConfigIssue, DomainPackError
from litkb.config.loader import config_version_stamp, load_domain_pack
from litkb.config.models import DomainPack

__all__ = [
    "ConfigIssue",
    "DomainPack",
    "DomainPackError",
    "config_version_stamp",
    "load_domain_pack",
]
