"""导出渲染器(§11 W20):把 :class:`~litkb.export.types.ExportBundle` 渲染成
markdown 综述 / jsonl / csv / bibtex。**纯函数、仅 stdlib**(json / csv / io / re),
可全量离线单测;每种格式都嵌入配置版本戳与快照时间,且力求能被下游工具直接打开
(jsonl 逐行合法 JSON、csv 标准转义、bibtex 合法条目、markdown 标准标题)。
"""

from __future__ import annotations

import csv
import io
import json
import re

from litkb.export.types import ExportBundle
from litkb.retrieval.claims import ClaimEvidence, ClaimHit

#: 逻辑格式名 → 文件扩展名。
FILE_EXTENSIONS: dict[str, str] = {
    "markdown": "md",
    "jsonl": "jsonl",
    "csv": "csv",
    "bibtex": "bib",
}


def _evidence_dict(ev: ClaimEvidence) -> dict:
    return {
        "document_id": ev.document_id,
        "title": ev.title,
        "year": ev.year,
        "doi": ev.doi,
        "source": ev.source,
        "section_path": ev.section_path,
        "source_span": ev.source_span,
        "tier": ev.tier,
        "weight": ev.weight,
        "chunk_id": ev.chunk_id,
    }


def _claim_dict(c: ClaimHit) -> dict:
    return {
        "type": "claim",
        "claim_id": c.claim_id,
        "statement": c.statement,
        "subject": c.subject,
        "outcome": c.outcome,
        "direction": c.direction,
        "aggregate_tier": c.aggregate_tier,
        "conflicted": c.conflicted,
        "config_version": c.config_version,
        "evidence": [_evidence_dict(e) for e in c.evidence],
    }


def to_jsonl(bundle: ExportBundle) -> str:
    """JSONL:首行 meta 记录,其后每行一条声明(均为合法 JSON,逐行可 ``json.loads``)。"""
    meta = {
        "type": "meta",
        "generator": "litkb",
        "config_version": bundle.config_version,
        "snapshot_at": bundle.snapshot_at,
        "n_claims": len(bundle.claims),
    }
    lines = [json.dumps(meta, ensure_ascii=False)]
    lines += [json.dumps(_claim_dict(c), ensure_ascii=False) for c in bundle.claims]
    return "\n".join(lines) + "\n"


#: csv 列顺序(一行一条声明;证据明细见 jsonl / markdown)。
CSV_COLUMNS = (
    "claim_id", "subject", "outcome", "direction", "aggregate_tier",
    "conflicted", "n_evidence", "statement", "config_version", "snapshot_at",
)


def to_csv(bundle: ExportBundle) -> str:
    """CSV:一行一条声明;用 :mod:`csv` 标准转义,首行表头。"""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(CSV_COLUMNS)
    for c in bundle.claims:
        writer.writerow([
            c.claim_id,
            c.subject or "",
            c.outcome or "",
            c.direction or "",
            c.aggregate_tier or "",
            "true" if c.conflicted else "false",
            len(c.evidence),
            c.statement,
            c.config_version or "",
            bundle.snapshot_at,
        ])
    return buf.getvalue()


_KEY_SANITIZE = re.compile(r"[^0-9A-Za-z]+")


def _bibtex_key(ev: ClaimEvidence) -> str:
    """生成稳定且合法的 bibtex cite key(无空格/特殊符号)。"""
    base = ev.doi if ev.doi else f"doc{ev.document_id}"
    key = _KEY_SANITIZE.sub("_", base).strip("_")
    return key or f"doc{ev.document_id}"


def _bibtex_escape(value: str) -> str:
    # 大括号包裹标题足以保护大小写/特殊字符;去掉内部裸大括号避免破坏分隔。
    return value.replace("{", "").replace("}", "")


def to_bibtex(bundle: ExportBundle) -> str:
    """BibTeX:所有被引文档去重成条目(参考文献),含 title/year/doi;顶部注释记版本与快照。"""
    # 按 document_id 去重(同一文档可能支撑多条声明)。
    docs: dict[int, ClaimEvidence] = {}
    for c in bundle.claims:
        for ev in c.evidence:
            docs.setdefault(ev.document_id, ev)

    out: list[str] = [
        f"% litkb export · config_version={bundle.config_version or '-'}"
        f" · snapshot_at={bundle.snapshot_at}",
        f"% entries={len(docs)}",
        "",
    ]
    used_keys: set[str] = set()
    for _doc_id, ev in sorted(docs.items()):
        key = _bibtex_key(ev)
        # 保证 key 唯一(极少数 doi 清洗后相同)。
        uniq, n = key, 2
        while uniq in used_keys:
            uniq, n = f"{key}_{n}", n + 1
        used_keys.add(uniq)

        entry_type = "article" if ev.year is not None else "misc"
        fields: list[str] = []
        fields.append(f"  title = {{{_bibtex_escape(ev.title or 'Untitled')}}}")
        if ev.year is not None:
            fields.append(f"  year = {{{ev.year}}}")
        if ev.doi:
            fields.append(f"  doi = {{{_bibtex_escape(ev.doi)}}}")
        if ev.source:
            fields.append(f"  journal = {{{_bibtex_escape(ev.source)}}}")
        out.append(f"@{entry_type}{{{uniq},")
        out.append(",\n".join(fields))
        out.append("}")
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


_DIRECTION_LABEL = {
    "increase": "↑ 升高", "decrease": "↓ 降低",
    "no_effect": "≈ 无效应", "mixed": "± 混合",
}


def _markdown_claim(c: ClaimHit) -> list[str]:
    lines = [f"### {c.statement}"]
    meta_bits = []
    if c.subject:
        meta_bits.append(f"主体:{c.subject}")
    if c.outcome:
        meta_bits.append(f"指标:{c.outcome}")
    if c.direction:
        meta_bits.append(f"方向:{_DIRECTION_LABEL.get(c.direction, c.direction)}")
    if c.aggregate_tier:
        meta_bits.append(f"证据等级:{c.aggregate_tier}")
    if c.conflicted:
        meta_bits.append("⚠️ 方向冲突")
    if meta_bits:
        lines.append("- " + " · ".join(meta_bits))
    if c.evidence:
        lines.append("- 出处:")
        for ev in c.evidence:
            cite = ev.title or f"文档#{ev.document_id}"
            extra = []
            if ev.year is not None:
                extra.append(str(ev.year))
            if ev.doi:
                extra.append(f"DOI:{ev.doi}")
            if ev.section_path:
                extra.append(ev.section_path)
            tag = f"[{ev.tier}] " if ev.tier else ""
            suffix = f"（{' · '.join(extra)}）" if extra else ""
            lines.append(f"  - {tag}{cite}{suffix}")
    lines.append("")
    return lines


def to_markdown(bundle: ExportBundle) -> str:
    """Markdown 综述:版本/快照头 + 按主体实体分组的声明(每条带出处列表)。"""
    out: list[str] = [
        "# 文献知识库导出",
        "",
        f"> 配置版本:{bundle.config_version or '-'} · "
        f"快照时间:{bundle.snapshot_at} · 声明数:{len(bundle.claims)}",
        "",
    ]
    if not bundle.claims:
        out.append("（无聚合声明）")
        out.append("")
        return "\n".join(out)

    # 按主体实体分组(无主体归入\"未归类\"),组内按 claim_id。
    groups: dict[str, list[ClaimHit]] = {}
    for c in bundle.claims:
        groups.setdefault(c.subject or "未归类", []).append(c)
    for subject in sorted(groups):
        out.append(f"## {subject}")
        out.append("")
        for c in sorted(groups[subject], key=lambda x: x.claim_id):
            out.extend(_markdown_claim(c))
    return "\n".join(out).rstrip("\n") + "\n"


#: 逻辑格式名 → 渲染函数(纯函数;run.py 据此写盘)。
FORMATTERS = {
    "markdown": to_markdown,
    "jsonl": to_jsonl,
    "csv": to_csv,
    "bibtex": to_bibtex,
}
