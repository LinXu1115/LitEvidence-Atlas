"""Adapter for the external 853 staged literature workflow.

The 853 project writes a run folder with staged JSON/JSONL artifacts.  This
module runs those stages, then maps the final review export into the existing
litkb Supabase/Postgres schema so the ingest page can reuse its review flow.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable


StageCallback = Callable[[str, str, str], None]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class V853Result:
    doc_id: int
    run_dir: Path
    export_path: Path
    summary: dict[str, Any]


def default_853_root(project_root: Path | None = None) -> Path:
    root = project_root or PROJECT_ROOT
    configured = _env_value("LITKB_853_ROOT")
    if configured:
        return _resolve_project_path(configured)
    return (root.parent / "853-main").resolve()


def run_853_ingest(
    *,
    pdf_path: Path,
    task_id: str,
    project_root: Path | None = None,
    status: StageCallback | None = None,
) -> V853Result:
    """Run the 853 pipeline for one PDF and import its export into litkb."""

    root = default_853_root(project_root)
    if not root.exists():
        raise FileNotFoundError(
            f"853 workflow root not found: {root}. Set LITKB_853_ROOT to the 853-main folder."
        )

    _default_runs = (Path.home() / ".litkb" / "853-runs").as_posix()
    run_base = _resolve_project_path(_env_value("LITKB_853_RUNS_DIR", _default_runs))
    paper_id = _paper_id(task_id)
    run_dir = run_base / paper_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    input_dir = run_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    # Copy the PDF under a short, fixed name ("source<ext>") instead of its
    # original long title. Windows caps full paths at 260 chars (MAX_PATH); a
    # long paper title in the filename, on top of the nested run-folder path,
    # overflows that limit and raises "[WinError 3] 系统找不到指定的路径" right
    # here on the copy -- before run_mineru.py ever starts. The original
    # filename/title is still preserved for the library because
    # import_853_export() below is called with the original pdf_path.
    input_pdf = input_dir / f"source{pdf_path.suffix or '.pdf'}"
    shutil.copy2(pdf_path, input_pdf)

    def emit(stage: str, state: str, detail: str) -> None:
        if status:
            status(stage, state, detail)

    env = _subprocess_env()
    mock = _env_value("LITKB_853_MOCK", "0") == "1"
    if mock:
        raise RuntimeError(
            "LITKB_853_MOCK=1 is no longer supported for ingest. "
            "The 853 workflow now requires real MinerU/API parsing plus LLM extraction, "
            "relation verification, draft generation, and metadata extraction."
        )

    # NOTE: we deliberately pass the short local copy created above (input_pdf),
    # not the original pdf_path. Besides dodging the Windows MAX_PATH limit, the
    # original may sit under a user-profile directory with non-ASCII characters
    # (e.g. C:\Users\陈同学\…) that can break in subprocess argument passing.

    emit("parse", "running", "853: MinerU parse")
    if mock:
        _write_mock_raw_parse(run_dir, paper_id, pdf_path)
    else:
        _run_script(root, env, "src/parsing/run_mineru.py", str(input_pdf), str(run_dir / "01_raw_parse"))
        _run_script(root, env, "src/parsing/build_raw_parse.py", str(run_dir), paper_id)
    emit("parse", "done", "853: raw parse ready")

    emit("clean", "running", "853: source blocks")
    _run_script(root, env, "src/parsing/build_source.py", str(run_dir), paper_id)
    emit("clean", "done", "853: source blocks ready")

    emit("extract", "running", "853: evidence units")
    args = ["src/evidence/extract_evidence.py", str(run_dir), paper_id]
    if mock:
        args.append("--mock")
    _run_script(root, env, *args)
    emit("extract", "done", "853: evidence extracted")

    emit("normalize", "running", "853: relations and context packs")
    rel_args = ["src/relations/build_relations.py", str(run_dir), paper_id]
    if mock:
        rel_args.append("--mock")
    _run_script(root, env, *rel_args)
    _run_script(root, env, "src/context/build_context_packs.py", str(run_dir), paper_id)
    emit("normalize", "done", "853: context packs ready")

    emit("aggregate", "running", "853: drafts, verification, export")
    draft_args = ["src/drafting/generate_drafts.py", str(run_dir), paper_id]
    if mock:
        draft_args.append("--mock")
    _run_script(root, env, *draft_args)
    _run_script(root, env, "src/verification/generate_report.py", str(run_dir), paper_id)
    _run_script(root, env, "src/export/build_export.py", str(run_dir), paper_id)
    emit("aggregate", "done", "853: export ready")

    export_path = run_dir / "09_export" / "review_export.json"
    if not export_path.exists():
        raise FileNotFoundError(f"853 export not found: {export_path}")

    emit("metadata", "running", "853: importing into litkb schema")
    summary = import_853_export(pdf_path=pdf_path, run_dir=run_dir, export_path=export_path)
    emit("metadata", "done", f"853: imported document {summary['id']}")

    return V853Result(
        doc_id=int(summary["id"]),
        run_dir=run_dir,
        export_path=export_path,
        summary=summary,
    )


def import_853_export(*, pdf_path: Path, run_dir: Path, export_path: Path) -> dict[str, Any]:
    """Map 853 artifacts into Document/Chunk/Extraction/Claim/EvidenceLink."""

    from sqlalchemy import delete, select

    from litkb.models import ensure_schema, get_engine, get_sessionmaker
    from litkb.models.tables import Chunk, Claim, Document, Entity, EvidenceLink, Extraction, PipelineRun

    export = json.loads(export_path.read_text(encoding="utf-8"))
    source_blocks = _read_jsonl(run_dir / "02_source" / "source_blocks.jsonl")
    evidence_units = _read_jsonl(run_dir / "03_evidence" / "evidence_units.jsonl")
    metadata = export.get("paper_metadata") or {}
    reviewed_entries = _reviewed_entries(export)
    derived_meta = _derive_metadata_from_source_blocks(source_blocks, pdf_path.stem)
    if derived_meta:
        merged = dict(derived_meta)
        for key, value in metadata.items():
            if value in (None, "", []):
                continue
            if key == "title" and _looks_bad_metadata_title(str(value)):
                continue
            if key == "title" and merged.get("title") and not _looks_bad_metadata_title(str(merged["title"])):
                continue
            merged[key] = value
        metadata = merged

    file_hash = _sha256(pdf_path)
    title = _best_title(metadata.get("title"), _first_title(source_blocks), pdf_path.stem)
    doi = metadata.get("doi") or None
    year = _int_or_none(metadata.get("year"))
    source = metadata.get("journal") or metadata.get("venue") or "853 workflow"
    now = datetime.now(UTC).isoformat()

    engine = get_engine()
    # 写入前先确保结构「可写入」:补齐缺表,并自愈历史 BIGINT 主键旧库
    # (否则 INSERT document 会因 id 不自增而报 NOT NULL constraint failed)。
    # 幂等且廉价;即便 web 启动钩子已建过,这里也兜底 CLI / 子进程直跑的场景。
    ensure_schema(engine)
    sf = get_sessionmaker(engine)
    with sf() as session:
        existing = session.scalar(select(Document).where(Document.file_hash == file_hash))
        if existing is not None:
            session.delete(existing)
            session.flush()

        doc = Document(
            doi=doi,
            title=title,
            year=year,
            source=source,
            file_hash=file_hash,
            file_path=str(pdf_path),
            status="graded",
            relevance_score=1.0,
            relevance_label="in_scope",
            config_version=f"853:{export.get('export_id') or export.get('paper_id') or now}",
            evidence_tier=None,
            tier_rationale="Imported from 853 workflow export.",
            tier_config_version="853",
        )
        session.add(doc)
        session.flush()

        chunk_by_block: dict[str, Chunk] = {}
        for idx, block in enumerate(source_blocks, start=1):
            text = _block_text(block)
            if not text:
                continue
            section_path = _section_path(block)
            chunk = Chunk(
                document_id=doc.id,
                section_path=section_path,
                text=text,
                token_count=max(1, len(text.split())),
                order=idx,
                embedding=None,
                embedding_model=None,
            )
            session.add(chunk)
            session.flush()
            for key in (
                block.get("block_id"),
                block.get("source_block_id"),
                block.get("paragraph_id"),
            ):
                if key:
                    chunk_by_block[str(key)] = chunk

        fallback_chunk = session.scalar(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.order)
        )
        if fallback_chunk is None:
            fallback_chunk = Chunk(
                document_id=doc.id,
                section_path="853 import",
                text=title,
                token_count=max(1, len(title.split())),
                order=1,
                embedding=None,
                embedding_model=None,
            )
            session.add(fallback_chunk)
            session.flush()

        extraction_by_evidence: dict[str, Extraction] = {}
        for unit in evidence_units:
            evidence_id = str(unit.get("evidence_id") or "")
            chunk = _chunk_for_unit(unit, chunk_by_block) or fallback_chunk
            source_span = _unit_quote(unit) or _block_text(unit) or title
            extraction = Extraction(
                chunk_id=chunk.id,
                schema_id=f"853.{unit.get('evidence_type') or 'evidence'}",
                schema_version=1,
                payload=unit,
                source_span=source_span,
                confidence=_evidence_confidence(unit),
                status="auto",
                prompt_version=1,
                model_id=_env_value("EVIDENCE_LLM_MODEL") or _env_value("LITKB_LLM_MODEL"),
                config_version="853",
            )
            session.add(extraction)
            session.flush()
            if evidence_id:
                extraction_by_evidence[evidence_id] = extraction

        claims_summary: list[dict[str, Any]] = []
        entity_cache: dict[tuple[str, str | None], Entity] = {}
        for entry in reviewed_entries:
            statements = _atomic_claims_from_entry(entry)
            if not statements:
                continue
            linked = _entry_evidence(entry)
            subject, outcome = _claim_entities(session, linked, entity_cache)
            linked_ids = _entry_evidence_ids(entry)
            if not linked_ids and linked:
                linked_ids = [str(e.get("evidence_id")) for e in linked if e.get("evidence_id")]

            for statement in statements:
                claim = Claim(
                    statement=statement,
                    subject_entity_id=subject.id if subject else None,
                    outcome_entity_id=outcome.id if outcome else None,
                    direction=_entry_direction(entry),
                    aggregate_tier=_entry_tier(entry),
                    conflicted=False,
                    config_version="853",
                )
                session.add(claim)
                session.flush()

                for evidence_id in dict.fromkeys(linked_ids):
                    extraction = extraction_by_evidence.get(str(evidence_id))
                    if extraction is None:
                        continue
                    session.add(
                        EvidenceLink(
                            claim_id=claim.id,
                            extraction_id=extraction.id,
                            document_id=doc.id,
                            tier=_entry_tier(entry),
                            weight=1.0,
                        )
                    )

                claims_summary.append(
                    {
                        "claim_id": claim.id,
                        "statement": claim.statement,
                        "direction": claim.direction,
                        "aggregate_tier": claim.aggregate_tier,
                        "conflicted": claim.conflicted,
                        "tier": claim.aggregate_tier,
                        "section_path": None,
                        "source_span": "",
                    }
                )

        session.add(
            PipelineRun(
                stage="853-import",
                finished_at=datetime.now(UTC),
                status="done",
                config_snapshot={
                    "source": "853",
                    "run_dir": str(run_dir),
                    "export_path": str(export_path),
                },
                stats={
                    "source_blocks": len(source_blocks),
                    "evidence_units": len(evidence_units),
                    "claims": len(claims_summary),
                },
            )
        )
        session.execute(delete(EvidenceLink).where(EvidenceLink.claim_id.is_(None)))
        try:
            session.commit()
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            from sqlalchemy.exc import IntegrityError

            if isinstance(exc, IntegrityError) and "document.id" in str(exc):
                raise RuntimeError(
                    "写入 document 失败:主键未自增(SQLite 旧库主键为 BIGINT)。"
                    "请运行 `litkb init` 触发自愈,或删除本地 data/litkb.db 重建。"
                ) from exc
            raise RuntimeError(f"853 导入写库失败,已回滚: {exc}") from exc
        doc_id = int(doc.id)

    abstract = metadata.get("abstract") or _first_abstract(source_blocks)
    return {
        "id": doc_id,
        "title": title,
        "doi": doi,
        "year": year,
        "status": "graded",
        "evidence_tier": None,
        "n_chunks": len([b for b in source_blocks if _block_text(b)]),
        "abstract": abstract,
        "authors": metadata.get("authors") or [],
        "venue": source,
        "keywords": metadata.get("keywords") or [],
        "pdf_available": True,
        "pdf_url": f"/api/document/{doc_id}/pdf",
        "claims": claims_summary,
        "claims_count": len(claims_summary),
        "tier_mix": {},
        "workflow": "853",
        "workflow_run_dir": str(run_dir),
        "workflow_export": str(export_path),
    }


def _derive_metadata_from_source_blocks(
    source_blocks: list[dict[str, Any]],
    fallback_title: str,
) -> dict[str, Any]:
    """Extract metadata with the configured LLM; this is required for 853 imports."""
    parts: list[str] = []
    total_chars = 0
    for block in source_blocks:
        text = _block_text(block)
        if not text:
            continue
        parts.append(text)
        total_chars += len(text)
        if total_chars >= 12000:
            break

    first_pages_text = "\n\n".join(parts).strip()
    if not first_pages_text:
        raise RuntimeError("853 metadata extraction requires source text, but source_blocks are empty.")

    try:
        from server import _extract_metadata_llm
    except Exception as exc:
        raise RuntimeError("Cannot import server._extract_metadata_llm for required metadata extraction.") from exc

    meta = _extract_metadata_llm(first_pages_text) or {}
    if not meta.get("title") or not meta.get("abstract"):
        missing = ", ".join(k for k in ("title", "abstract") if not meta.get(k))
        raise RuntimeError(f"LLM metadata extraction did not return required field(s): {missing}.")
    if not isinstance(meta.get("authors"), list):
        meta["authors"] = []
    if not isinstance(meta.get("keywords"), list):
        meta["keywords"] = []
    return meta


def _run_script(root: Path, env: dict[str, str], *args: str) -> None:
    script = root / args[0]
    if not script.exists():
        raise FileNotFoundError(f"853 script not found: {script}")
    python = _python_for_853()
    proc = subprocess.run(
        [str(python), str(script), *args[1:]],
        cwd=root,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        tail = proc.stdout[-4000:] if proc.stdout else ""
        raise RuntimeError(f"853 stage failed: {args[0]}\n{tail}")


def _python_for_853() -> Path:
    configured = _env_value("LITKB_853_PYTHON")
    if configured:
        return _resolve_project_path(configured)
    return Path(sys.executable).resolve()


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update({k: v for k, v in _dotenv_values().items() if k not in env})
    # Force UTF-8 mode in child processes (PEP 540).  On Chinese/Japanese/Korean
    # Windows the default console codepage is CP936/CP932/CP949; without this flag
    # the child's stdout is GBK-encoded while _run_script reads it as UTF-8,
    # garbling any non-ASCII path components (like a Chinese Windows username).
    env.setdefault("PYTHONUTF8", "1")
    if env.get("LITKB_LLM_API_KEY") and not env.get("OPENAI_API_KEY"):
        env["OPENAI_API_KEY"] = env["LITKB_LLM_API_KEY"]
    if env.get("LITKB_LLM_BASE_URL") and not env.get("OPENAI_BASE_URL"):
        base_url = env["LITKB_LLM_BASE_URL"].rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3].rstrip("/")
        env["OPENAI_BASE_URL"] = base_url
    if env.get("LITKB_LLM_MODEL") and not env.get("EVIDENCE_LLM_MODEL"):
        env["EVIDENCE_LLM_MODEL"] = env["LITKB_LLM_MODEL"]
    if env.get("LITKB_853_MINERU_API_KEY") and not env.get("MINERU_API_KEY"):
        env["MINERU_API_KEY"] = env["LITKB_853_MINERU_API_KEY"]
    return env


def _env_value(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name) or _dotenv_values().get(name) or default


def _dotenv_values(path: Path | None = None) -> dict[str, str]:
    env_path = path or (PROJECT_ROOT / ".env")
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def _resolve_project_path(raw: str | Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _paper_id(task_id: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in task_id)
    return f"litkb_{safe[:48]}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _block_text(block: dict[str, Any]) -> str:
    text = block.get("text") or block.get("source_text") or block.get("content") or ""
    captions = block.get("image_caption") or block.get("chart_caption") or []
    if isinstance(captions, list) and captions:
        text = (text + "\n" + " ".join(str(x) for x in captions)).strip()
    return str(text).strip()


def _section_path(block: dict[str, Any]) -> str | None:
    parts = [block.get("section_type"), block.get("section_title") or block.get("section")]
    text = " / ".join(str(p).strip() for p in parts if p)
    return text or None


def _source_trace(unit: dict[str, Any]) -> dict[str, Any]:
    """853 evidence unit 把出处放在 ``source_trace`` 子对象里;旧版本兜底用顶层字段。"""
    trace = unit.get("source_trace")
    return trace if isinstance(trace, dict) else {}


def _unit_quote(unit: dict[str, Any]) -> str:
    """逐字原文片段:853 写在 ``source_trace.quote``;旧字段做兜底。"""
    trace = _source_trace(unit)
    quote = trace.get("quote") or unit.get("source_text") or unit.get("quote") or ""
    return str(quote).strip()


def _chunk_for_unit(unit: dict[str, Any], chunk_by_block: dict[str, Any]):
    trace = _source_trace(unit)
    block_ids = trace.get("source_block_ids") or unit.get("source_block_ids") or []
    for block_id in block_ids:
        chunk = chunk_by_block.get(str(block_id))
        if chunk is not None:
            return chunk
    return None


def _first_title(source_blocks: list[dict[str, Any]]) -> str | None:
    candidates: list[str] = []
    for block in source_blocks:
        if block.get("section_type") == "title":
            text = _block_text(block)
            if text:
                candidates.append(text)
            section_title = str(block.get("section_title") or "").strip()
            if section_title:
                candidates.append(section_title)
    for candidate in candidates:
        if not _looks_bad_metadata_title(candidate):
            return re.sub(r"\s+", " ", candidate).strip()[:500]
    return None


def _best_title(*candidates: object) -> str:
    for candidate in candidates:
        text = re.sub(r"\s+", " ", str(candidate or "")).strip()
        if text and not _looks_bad_metadata_title(text):
            return text[:500]
    for candidate in candidates:
        text = re.sub(r"\s+", " ", str(candidate or "")).strip()
        if text:
            return text[:500]
    return "Untitled"


def _looks_bad_metadata_title(title: str | None) -> bool:
    t = re.sub(r"\s+", " ", str(title or "")).strip()
    if not t or len(t) < 8:
        return True
    lowered = t.lower().strip(" .:-")
    generic = {
        "article", "research", "research article", "original article", "original research",
        "review", "review article", "open access", "paper", "report", "short communication",
        "brief communication", "case report", "letter", "editorial", "commentary",
        "perspective", "correspondence", "erratum", "corrigendum", "supplement", "addendum",
        "check for updates", "abstract", "summary", "introduction", "keywords",
    }
    if lowered in generic:
        return True
    if lowered.startswith(("http://", "https://", "doi:", "received:", "accepted:", "published online:")):
        return True
    if lowered.startswith(("edited by:", "reviewed by:", "correspondence:", "specialty section:", "citation:")):
        return True
    if "@" in lowered or "\\" in t:
        return True
    if re.fullmatch(r"[\d\s._-]{8,}", t):
        return True
    if re.fullmatch(r"10\.\d{4,}/\S+", lowered):
        return True
    if any(tok in lowered for tok in ("untitled", "microsoft word", ".pdf")):
        return True
    return False


def _first_abstract(source_blocks: list[dict[str, Any]]) -> str | None:
    parts: list[str] = []
    for block in source_blocks:
        if block.get("section_type") == "abstract":
            text = _block_text(block)
            if not text or re.fullmatch(r"abstract|summary", text.strip(), re.IGNORECASE):
                continue
            parts.append(text)
    abstract = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return abstract or None


def _reviewed_entries(export: dict[str, Any]) -> list[dict[str, Any]]:
    entries = export.get("reviewed_entries") or []
    return entries if isinstance(entries, list) else []


def _entry_claim(entry: dict[str, Any]) -> str:
    return str(entry.get("final_claim") or entry.get("main_claim") or "").strip()


def _atomic_claims_from_entry(entry: dict[str, Any]) -> list[str]:
    fields = entry.get("final_fields") or entry.get("structured_fields") or {}
    candidates: list[str] = []
    if isinstance(fields, dict):
        for key in ("claim_points", "atomic_claims", "key_findings"):
            values = fields.get(key)
            if isinstance(values, list):
                candidates.extend(str(v) for v in values)
    if not candidates:
        candidates = [_entry_claim(entry)]

    points: list[str] = []
    for candidate in candidates:
        points.extend(_split_claim_point(candidate))

    seen: set[str] = set()
    out: list[str] = []
    for point in points:
        clean = _clean_claim_point(point)
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(clean)
    return out


def _split_claim_point(text: str, *, max_chars: int = 130) -> list[str]:
    text = _clean_claim_point(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    pieces = [
        p.strip()
        for p in re.split(r"(?<=[。！？.!?；;])\s+|[；;]\s*|(?:此外|其次|同时|另外|并且|而且)，?", text)
        if p.strip()
    ]
    if len(pieces) == 1:
        pieces = [p.strip() for p in re.split(r"，(?=(?:使用|通过|导致|提示|表明|包括|以及|但|而|并|可|有|在|对|from\b|using\b|by\b|with\b|whereas\b|and\b))", text) if p.strip()]
    if len(pieces) == 1:
        return [text]

    out: list[str] = []
    buf = ""
    for piece in pieces:
        piece = _clean_claim_point(piece)
        if not piece:
            continue
        if _is_claim_fragment(piece) and out:
            out[-1] = _clean_claim_point(out[-1] + piece)
            continue
        if len(piece) > max_chars * 1.35:
            nested = _split_claim_point(piece, max_chars=max_chars)
            if len(nested) == 1 and nested[0] == piece:
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(piece)
            else:
                out.extend(nested)
            continue
        if buf and len(buf) + len(piece) + 1 <= 42:
            buf = f"{buf}，{piece}"
            continue
        if buf:
            out.append(buf)
        buf = piece
    if buf:
        out.append(buf)
    return out


def _is_claim_fragment(text: str) -> bool:
    text = str(text or "").strip()
    if not text:
        return False
    return len(text) <= 3 and bool(re.fullmatch(r"[A-Za-z]{1,2}\.?", text))


def _clean_claim_point(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = re.sub(r"^[\-•*\d一二三四五六七八九十]+[.)、\s]+", "", text)
    text = text.strip(" ，,;；")
    return text


def _entry_evidence(entry: dict[str, Any]) -> list[dict[str, Any]]:
    linked = entry.get("linked_evidence") or []
    return linked if isinstance(linked, list) else []


def _entry_evidence_ids(entry: dict[str, Any]) -> list[str]:
    ids = entry.get("evidence_ids") or entry.get("evidence_links") or []
    if isinstance(ids, list):
        return [str(x) for x in ids if x]
    return []


def _entry_direction(entry: dict[str, Any]) -> str | None:
    fields = entry.get("final_fields") or entry.get("structured_fields") or {}
    direction = fields.get("effect_direction") or fields.get("direction")
    if direction:
        return str(direction)[:32]
    for ev in _entry_evidence(entry):
        mod = ev.get("modulation") or {}
        if mod.get("direction"):
            return str(mod["direction"])[:32]
    return None


def _entry_tier(entry: dict[str, Any]) -> str | None:
    fields = entry.get("final_fields") or entry.get("structured_fields") or {}
    tier = fields.get("claim_strength") or fields.get("confidence_assessment")
    return str(tier)[:64] if tier else "853"


def _claim_entities(session, linked: list[dict[str, Any]], cache: dict[tuple[str, str | None], Any]):
    names: list[tuple[str, str | None]] = []
    for ev in linked:
        for ent in ev.get("entities") or []:
            name = str(ent.get("name") or "").strip()
            if name:
                names.append((name[:500], ent.get("type")))
    entities = [_get_or_create_entity(session, cache, name, category) for name, category in names[:2]]
    return (entities[0] if entities else None, entities[1] if len(entities) > 1 else None)


def _get_or_create_entity(session, cache: dict[tuple[str, str | None], Any], name: str, category: str | None):
    from sqlalchemy import select

    from litkb.models.tables import Entity

    key = (name, category)
    if key in cache:
        return cache[key]
    entity = session.scalar(
        select(Entity).where(Entity.canonical_name == name, Entity.category == category)
    )
    if entity is None:
        entity = Entity(canonical_name=name, category=category, aliases=[], status="candidate")
        session.add(entity)
        session.flush()
    cache[key] = entity
    return entity


def _float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _evidence_confidence(unit: dict[str, Any]) -> float | None:
    """Confidence for an Extraction.

    Prefers the EvidenceNet composite score (unit['score']['composite_score']);
    falls back to a bare numeric score, then to the raw LLM extraction confidence.
    """
    score = unit.get("score")
    if isinstance(score, dict):
        cs = _float_or_none(score.get("composite_score"))
        if cs is not None:
            return cs
    elif isinstance(score, (int, float)):
        return float(score)
    meta = unit.get("extraction_meta")
    if isinstance(meta, dict):
        return _float_or_none(meta.get("confidence"))
    return None


def _int_or_none(value: Any) -> int | None:
    try:
        return None if value in (None, "") else int(value)
    except (TypeError, ValueError):
        return None


def _write_mock_raw_parse(run_dir: Path, paper_id: str, pdf_path: Path) -> None:
    out = run_dir / "01_raw_parse"
    out.mkdir(parents=True, exist_ok=True)
    parts = [
        (pdf_path.stem, "title", 1),
        ("Abstract", "text", 2),
        ("DEVELOPMENT MOCK ONLY: no PDF content was extracted.", "text", None),
        ("Results", "text", 2),
        (
            "The uploaded paper contains evidence relevant to the configured knowledge base.",
            "text",
            None,
        ),
    ]
    content = "\n\n".join(text for text, _, _ in parts)
    blocks = []
    for idx, (text, kind, level) in enumerate(parts, start=1):
        blocks.append(
            {
                "block_id": f"{paper_id}_B{idx:04d}",
                "type": kind,
                "page_idx": 0,
                "bbox": None,
                "text": text,
                "text_level": level,
                "keep": True,
            }
        )
    raw = {
        "paper_id": paper_id,
        "schema_version": "0.1.0",
        "contract_version": "2026-06-26",
        "source": "litkb mock",
        "total_blocks": len(blocks),
        "type_counts": {"text": len(blocks) - 1, "title": 1},
        "kept_blocks": len(blocks),
        "dropped_blocks": 0,
        "unknown_types": [],
        "blocks": blocks,
    }
    (out / "raw_parse.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "full.md").write_text(content, encoding="utf-8")


def _write_mock_drafts(run_dir: Path, paper_id: str) -> None:
    evidence = _read_jsonl(run_dir / "03_evidence" / "evidence_units.jsonl")
    out = run_dir / "06_draft"
    out.mkdir(parents=True, exist_ok=True)
    linked = [e.get("evidence_id") for e in evidence if e.get("evidence_id")]
    entry = {
        "entry_id": f"{paper_id}_D0001",
        "paper_id": paper_id,
        "pack_id": f"{paper_id}_P0001",
        "task_type": "summarize_theme",
        "main_claim": "DEVELOPMENT MOCK ONLY: this is not a real paper claim.",
        "structured_fields": {"claim_strength": "mock"},
        "evidence_links": linked,
        "status": "draft",
    }
    (out / "draft_entries.jsonl").write_text(
        json.dumps(entry, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
