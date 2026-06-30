from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RELEVANT_DIR = Path(
    os.environ.get("LITKB_RELEVANT_DIR", str(Path.home() / "Downloads" / "relevant"))
)
UPLOAD_ROOT = ROOT / "data" / "uploads" / "backend_relevant_batch"
REPORT_PATH = ROOT / "ingest-batch-report.txt"


def _load_env_value(name: str, default: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    env_path = ROOT / ".env"
    if not env_path.exists():
        return default
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            return value.strip().strip('"').strip("'") or default
    return default


def _safe_name(path: Path, idx: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._-")
    return f"{idx:02d}_{stem or 'paper'}.pdf"


def _clean_for_frontend(text: Any, limit: int | None = None) -> str:
    s = "" if text is None else str(text)
    s = "".join(
        ch
        for ch in s
        if ch not in "\x00" and (ord(ch) >= 32 or ch in "\n\t\r")
    )
    s = re.sub(r"\s+", " ", s).strip()
    if limit is not None and len(s) > limit:
        return s[: limit - 1].rstrip() + "..."
    return s


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [_clean_for_frontend(v, 120) for v in value if _clean_for_frontend(v, 120)]
    if isinstance(value, str) and value.strip():
        parts = re.split(r";|\band\b|,", value)
        return [_clean_for_frontend(p, 120) for p in parts if _clean_for_frontend(p, 120)]
    return []


def _looks_bad_title(title: str | None) -> bool:
    title = _clean_for_frontend(title)
    if not title or len(title) < 8:
        return True
    if "\\" in title:
        return True
    if re.fullmatch(r"[\d\s._-]{8,}", title):
        return True
    if re.fullmatch(r"\d{8,}.*\d+\.{2}\d+", title):
        return True
    if re.fullmatch(r"[A-Za-z]{2,}\d+\s+\d+(?:\.\.|-)\d+", title):
        return True
    low = title.lower()
    if re.fullmatch(r"pdf record \d+", low):
        return True
    return any(tok in low for tok in ("untitled", "microsoft word", ".pdf"))


def _bad_snippet(text: str) -> bool:
    low = text.lower()
    bad_tokens = (
        r"c:\users\\",
        "received:",
        "accepted:",
        "published:",
        "for correspondence",
        "competing interests",
        "funding:",
        "research article",
    )
    if any(tok in low for tok in bad_tokens):
        return True
    return len(text.split()) < 18


def _metadata_for_doc(meta_by_doc: dict[int, dict[str, Any]], doc_id: int) -> dict[str, Any]:
    meta = dict(meta_by_doc.get(doc_id) or {})
    for key, value in list(meta.items()):
        if isinstance(value, str):
            meta[key] = _clean_for_frontend(value)
    return meta


def _call_no(doc_id: int) -> str:
    return f"PDF {doc_id:03d}"


def _direction_label(direction: str | None) -> str:
    mapping = {
        "increase": "increases",
        "decrease": "decreases",
        "no_effect": "has no clear effect on",
        "mixed": "has mixed evidence for",
    }
    return mapping.get(str(direction or "").lower(), direction or "relates to")


def _best_axis(text: str) -> str:
    low = text.lower()
    if "outcome" in low or "heat" in low or "temperature" in low:
        return "coupled"
    return "mechanical"


async def _run_one(server: Any, pdf: Path, idx: int, domain: str) -> dict[str, Any]:
    target_dir = UPLOAD_ROOT / f"{idx:02d}"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_pdf = target_dir / _safe_name(pdf, idx)
    shutil.copy2(pdf, target_pdf)

    task_id = f"batch-{idx:02d}-{uuid.uuid4().hex[:8]}"
    server._new_task(task_id, pdf.name, mode="deterministic")
    await server._run_pipeline(task_id, target_pdf, mode="deterministic", domain=domain)
    task = server._tasks[task_id]
    result = task.get("result") or {}
    return {
        "idx": idx,
        "source": pdf.name,
        "task_id": task_id,
        "status": task.get("status"),
        "doc_id": task.get("doc_id"),
        "doc_status": result.get("doc_status") or task.get("doc_status"),
        "n_chunks": result.get("n_chunks"),
        "claims_count": result.get("claims_count"),
        "error": task.get("error"),
        "result": result,
    }


def _rows_from_db(
    meta_by_doc: dict[int, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    from sqlalchemy import func, select

    from litkb.models import get_engine, get_sessionmaker
    from litkb.models.tables import Chunk, Claim, Document, EvidenceLink
    from litkb.retrieval.claims import search_claims

    engine = get_engine()
    sf = get_sessionmaker(engine)
    with sf() as session:
        docs = list(session.scalars(select(Document).order_by(Document.id)).all())
        hits = search_claims(session)
        claim_counts: dict[int, int] = {int(d.id): 0 for d in docs}
        tier_mix: dict[int, dict[str, int]] = {int(d.id): {} for d in docs}
        evidence_rows = session.execute(select(EvidenceLink)).scalars().all()
        for link in evidence_rows:
            did = int(link.document_id)
            claim_counts[did] = claim_counts.get(did, 0) + 1
            key = str(link.tier or "").lower()
            if key:
                tier_mix.setdefault(did, {})[key] = tier_mix.setdefault(did, {}).get(key, 0) + 1

        papers: list[dict[str, Any]] = []
        meta_by_doc = meta_by_doc or {}
        for doc in docs:
            meta = _metadata_for_doc(meta_by_doc, int(doc.id))
            chunks = list(
                session.scalars(
                    select(Chunk)
                    .where(Chunk.document_id == doc.id)
                    .order_by(Chunk.order)
                    .limit(8)
                ).all()
            )
            abstract = _clean_for_frontend(meta.get("abstract"), 1400)
            for chunk in chunks:
                path = (chunk.section_path or "").lower()
                candidate = _clean_for_frontend(chunk.text, 1400)
                if not abstract and "abstract" in path and not _bad_snippet(candidate):
                    abstract = candidate
                    break
            if not abstract and chunks:
                for chunk in chunks:
                    candidate = _clean_for_frontend(chunk.text, 1400)
                    if candidate and not _bad_snippet(candidate):
                        abstract = candidate
                        break

            body = []
            for chunk in chunks[:5]:
                heading = _clean_for_frontend(chunk.section_path) or f"Section {chunk.order + 1}"
                para = _clean_for_frontend(chunk.text, 1800)
                if para and not _bad_snippet(para):
                    body.append({"sn": str(chunk.order + 1), "h": heading, "paras": [para]})

            title = _clean_for_frontend(meta.get("title"), 240)
            if not title or _looks_bad_title(title):
                db_title = _clean_for_frontend(doc.title, 240)
                title = "" if _looks_bad_title(db_title) else db_title
            if not title:
                title = f"PDF record {doc.id}"
            axis = _best_axis(" ".join([title, abstract]))
            authors = _as_list(meta.get("authors")) or ["local corpus"]
            venue = _clean_for_frontend(meta.get("venue"), 160) or "Local PDF corpus"
            year = meta.get("year") or doc.year or 2026
            papers.append(
                {
                    "id": int(doc.id),
                    "call": _call_no(int(doc.id)),
                    "doi": _clean_for_frontend(doc.doi) or "-",
                    "title": title,
                    "authors": authors,
                    "affiliations": [],
                    "venue": venue,
                    "year": int(year),
                    "oa": True,
                    "has_data": False,
                    "axis": axis,
                    "method": "backend-ingest",
                    "tier_mix": tier_mix.get(int(doc.id), {}),
                    "cites": claim_counts.get(int(doc.id), 0),
                    "downloads": 0,
                    "readers": 0,
                    "keywords": _as_list(meta.get("keywords")),
                    "abstract": _clean_for_frontend(abstract, 1400)
                    or "Parsed local PDF record.",
                    "pdf_available": bool(doc.file_path),
                    "pdf_url": f"/api/document/{int(doc.id)}/pdf" if doc.file_path else None,
                    "refs": [],
                    "body": body,
                }
            )

        claims = []
        for hit in hits:
            evidence = []
            for ev in hit.evidence:
                evidence.append(
                    {
                        "document_id": int(ev.document_id),
                        "title": _clean_for_frontend(ev.title, 180),
                        "year": int(ev.year or 2026),
                        "section_path": _clean_for_frontend(ev.section_path, 160),
                        "tier": ev.tier,
                        "weight": round(float(ev.weight or 0.0), 3),
                        "source_span": _clean_for_frontend(ev.source_span, 260),
                    }
                )
            statement = _clean_for_frontend(hit.statement, 320)
            axis = _best_axis(" ".join([statement, hit.subject or "", hit.outcome or ""]))
            claims.append(
                {
                    "claim_id": f"C{int(hit.claim_id):04d}",
                    "statement": statement,
                    "subject": _clean_for_frontend(hit.subject, 120) or "subject",
                    "outcome": _clean_for_frontend(hit.outcome, 120) or "outcome",
                    "direction": _direction_label(hit.direction),
                    "axis": axis,
                    "aggregate_tier": hit.aggregate_tier,
                    "conflicted": bool(hit.conflicted),
                    "config_version": hit.config_version,
                    "evidence": evidence,
                }
            )

        counts = {
            "documents": len(docs),
            "chunks": int(session.scalar(select(func.count()).select_from(Chunk)) or 0),
            "extractions": 0,
            "claims": int(session.scalar(select(func.count()).select_from(Claim)) or 0),
            "evidence_links": len(evidence_rows),
        }
        from litkb.models.tables import Extraction

        counts["extractions"] = int(
            session.scalar(select(func.count()).select_from(Extraction)) or 0
        )
        return papers, claims, counts


def _write_frontend_snapshot(papers: list[dict[str, Any]], claims: list[dict[str, Any]]) -> None:
    data_dir = ROOT / "web" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "papers.js").write_text(
        "window.PAPERS = "
        + json.dumps(papers, ensure_ascii=False, indent=2)
        + ";\n",
        encoding="utf-8",
    )
    (data_dir / "claims.js").write_text(
        "window.CLAIMS = "
        + json.dumps(claims, ensure_ascii=False, indent=2)
        + ";\n",
        encoding="utf-8",
    )


def _write_report(results: list[dict[str, Any]], counts: dict[str, int]) -> None:
    lines = [
        "Backend ingest batch report",
        f"generated_at={datetime.now(UTC).isoformat()}",
        f"source_dir={RELEVANT_DIR}",
        f"documents={counts['documents']}",
        f"chunks={counts['chunks']}",
        f"extractions={counts['extractions']}",
        f"claims={counts['claims']}",
        f"evidence_links={counts['evidence_links']}",
        "",
        "Per-document technical results:",
    ]
    for row in results:
        lines.append(
            " - #{idx:02d} doc={doc_id} status={status} doc_status={doc_status} "
            "chunks={n_chunks} claims={claims_count} error={error}".format(
                **row
            )
        )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import server

    domain = _load_env_value("LITKB_DOMAIN", "domains/example")
    pdfs = sorted(RELEVANT_DIR.glob("*.pdf"))
    if len(pdfs) != 15:
        print(f"Expected 15 PDFs, found {len(pdfs)}", file=sys.stderr)
        return 2

    if UPLOAD_ROOT.exists():
        shutil.rmtree(UPLOAD_ROOT)
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for idx, pdf in enumerate(pdfs, start=1):
        print(f"[{idx:02d}/15] {pdf.name}", flush=True)
        row = await _run_one(server, pdf, idx, domain)
        results.append(row)
        if row.get("status") == "error":
            print(f"  ERROR: {row.get('error')}", flush=True)
        else:
            print(
                f"  doc={row.get('doc_id')} chunks={row.get('n_chunks')} "
                f"claims={row.get('claims_count')}",
                flush=True,
            )

    meta_by_doc = {
        int(row["doc_id"]): (row.get("result") or {})
        for row in results
        if row.get("doc_id")
    }
    papers, claims, counts = _rows_from_db(meta_by_doc)
    _write_frontend_snapshot(papers, claims)
    _write_report(results, counts)
    print(f"snapshot papers={len(papers)} claims={len(claims)}")
    print(f"report={REPORT_PATH}")
    return 0 if all(r.get("status") != "error" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
