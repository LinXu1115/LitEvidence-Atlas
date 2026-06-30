"""导出编排(§11 W20):从库读取带出处的声明 → 打包(嵌版本+快照)→ 写盘四件套。

只读 + 写文件,**不写库、不引入新表**(与 W18/W19 同为消费侧)。声明读取复用 W19 的
:func:`~litkb.retrieval.claims.search_claims`(单一\"带出处声明\"入口),渲染复用
:mod:`litkb.export.formatters` 的纯函数。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.orm import Session

from litkb.config import config_version_stamp
from litkb.config.models import DomainPack
from litkb.export.formatters import FILE_EXTENSIONS, FORMATTERS
from litkb.export.types import ExportBundle
from litkb.retrieval.claims import search_claims


def collect_bundle(session: Session, *, pack: DomainPack | None = None) -> ExportBundle:
    """读取全部带出处声明,连同配置版本戳与当前 UTC 快照打包。"""
    claims = search_claims(session)  # limit=None → 全部
    config_version = config_version_stamp(pack) if pack is not None else None
    snapshot_at = datetime.now(UTC).isoformat()
    return ExportBundle(
        claims=tuple(claims), config_version=config_version, snapshot_at=snapshot_at
    )


@dataclass(frozen=True)
class ExportStats:
    """一次导出的结果摘要。"""

    n_claims: int
    snapshot_at: str
    config_version: str | None
    written: dict[str, Path] = field(default_factory=dict)

    def human_readable(self) -> str:
        files = ", ".join(f"{fmt}={p.name}" for fmt, p in self.written.items())
        return (
            f"导出 {self.n_claims} 条声明 · 快照 {self.snapshot_at} · "
            f"版本 {self.config_version or '-'} · 文件:{files}"
        )


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def export_run(
    session: Session,
    *,
    out_dir: str | Path,
    pack: DomainPack | None = None,
    formats: list[str] | None = None,
    basename: str = "litkb_export",
) -> ExportStats:
    """导出四件套(或指定子集)到 ``out_dir``。

    Args:
        session: 数据库会话(只读)。
        out_dir: 输出目录(不存在则创建)。
        pack: 领域包;提供则在产出里嵌入其 config_version 戳,且 ``formats`` 缺省取
            ``pack.pipeline.export.formats``。
        formats: 要导出的格式子集(markdown/jsonl/csv/bibtex);``None`` 时取 pack 配置,
            pack 也为 None 时导出全部四种。
        basename: 输出文件名主干(扩展名按格式自动决定)。

    Returns:
        :class:`ExportStats`(声明数、快照、版本、各格式落盘路径)。

    Raises:
        ValueError: 指定了未知格式名。
    """
    bundle = collect_bundle(session, pack=pack)

    if formats is not None:
        chosen = list(formats)
    elif pack is not None:
        chosen = list(pack.pipeline.export.formats)
    else:
        chosen = list(FORMATTERS)
    chosen = _dedupe_keep_order(chosen)

    unknown = [f for f in chosen if f not in FORMATTERS]
    if unknown:
        raise ValueError(
            f"未知导出格式 {unknown};可选:{sorted(FORMATTERS)}"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for fmt in chosen:
        text = FORMATTERS[fmt](bundle)
        target = out_path / f"{basename}.{FILE_EXTENSIONS[fmt]}"
        target.write_text(text, encoding="utf-8")
        written[fmt] = target

    return ExportStats(
        n_claims=len(bundle.claims),
        snapshot_at=bundle.snapshot_at,
        config_version=bundle.config_version,
        written=written,
    )
