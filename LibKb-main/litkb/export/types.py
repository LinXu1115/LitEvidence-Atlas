"""导出数据载体(§11 W20:导出四件套)。

导出层只读、不引入新表:把 W19 的\"带出处声明\" :class:`~litkb.retrieval.claims.ClaimHit`
连同**配置版本戳**与**快照时间**打包成 :class:`ExportBundle`,再由 formatters 渲染成
markdown / jsonl / csv / bibtex。版本与快照随包嵌入(§1\"一切可版本化\"),供下游判断
导出对应哪一版配置、何时生成。

纯结构(dataclass),可全量离线构造与单测。
"""

from __future__ import annotations

from dataclasses import dataclass

from litkb.retrieval.claims import ClaimHit


@dataclass(frozen=True)
class ExportBundle:
    """一次导出的完整快照。

    Attributes:
        claims: 待导出的带出处声明(W19 ``ClaimHit``,已含证据链)。
        config_version: 领域配置版本戳(config_version_stamp;可为 None)。
        snapshot_at: 导出生成时刻的 ISO-8601 字符串(UTC)。
    """

    claims: tuple[ClaimHit, ...]
    config_version: str | None
    snapshot_at: str
