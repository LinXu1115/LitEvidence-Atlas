"""
Review export builder (step 9 of V2 pipeline — final trusted output).

Reads draft_entries.jsonl + evidence_units.jsonl + evidence_relations.json and
(optionally) 08_review/review_state.json, and produces 09_export/review_export.json.

Two operating modes:

  * Reviewed mode (08_review/review_state.json present): honours the human
    decisions recorded by the 853 review app. Approved / rejected / pending entries
    are exported with their decision.

  * Auto-approve / headless mode (review_state.json absent, or --auto-approve):
    ALL draft entries are exported with decision="pending_review". This is the path
    taken when the 853 pipeline is driven by LibKb, whose own review.html is the real
    human review gate — so the 853-internal review step is skipped and every draft is
    handed to LibKb for grading. This mode never crashes on a missing review_state.

The export is written in BOTH the contract schema shape (reviewed_claim /
evidence_links / review.decision) AND a LibKb-bridge-compatible shape on the same
objects (main_claim, evidence_ids, linked_evidence with embedded entities +
modulation + score), so litkb.workflows.v853.import_853_export can consume it
without transformation.

Usage:
    python build_export.py <run_dir> <paper_id>                 # auto-detect mode
    python build_export.py <run_dir> <paper_id> --auto-approve  # force headless mode
"""

import json
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.contracts import stage_input_paths, stage_output_paths
from src.validation.validate_stage import validate_record, validate_forbidden


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_relations(run_dir):
    inputs = stage_input_paths("review_export", run_dir)
    path = inputs.get("evidence_relations.json")
    if not path or not os.path.exists(path):
        return []
    try:
        data = load_json(path)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def load_source_blocks(run_dir):
    path = os.path.join(run_dir, "02_source", "source_blocks.jsonl")
    if not os.path.exists(path):
        return []
    try:
        return load_jsonl(path)
    except (json.JSONDecodeError, OSError):
        return []


def _block_text(block):
    text = str(block.get("text") or block.get("source_text") or "").strip()
    captions = block.get("image_caption") or block.get("chart_caption") or []
    if isinstance(captions, list) and captions:
        text = (text + "\n" + " ".join(str(x) for x in captions)).strip()
    return text


def _paper_metadata_from_source_blocks(blocks):
    title = ""
    abstract_parts = []
    for block in blocks:
        text = _block_text(block)
        if not text:
            continue
        section_type = str(block.get("section_type") or "").lower()
        if not title and section_type == "title":
            title = text
        if section_type == "abstract" and not re.fullmatch(r"abstract|summary", text, re.I):
            abstract_parts.append(text)

    first_pages = "\n".join(_block_text(b) for b in blocks[:80] if _block_text(b))
    doi_match = re.search(r"(10\.\d{4,9}/[^\s,;]+)", first_pages)
    year_match = re.search(r"\b(20[0-3]\d)\b", first_pages[:3000])
    abstract = re.sub(r"\s+", " ", " ".join(abstract_parts)).strip()
    return {
        "title": title or None,
        "abstract": abstract or None,
        "doi": doi_match.group(1).rstrip(".,;)") if doi_match else None,
        "year": int(year_match.group(1)) if year_match else None,
    }


# ---------------------------------------------------------------------------
# Bridge-compatible evidence shaping
# ---------------------------------------------------------------------------

# Map evidence polarity -> a modulation direction the LibKb bridge understands.
_POLARITY_TO_DIRECTION = {
    "positive": "increases",
    "negative": "decreases",
    "neutral": "no_effect",
    "mixed": "unclear",
    "unclear": "unclear",
}


def _entities_for_bridge(unit):
    """raw_entities ({raw_name, entity_type, role}) -> bridge entities ({name, type})."""
    out = []
    for e in unit.get("raw_entities") or []:
        if not isinstance(e, dict):
            continue
        name = str(e.get("raw_name") or e.get("name") or "").strip()
        if not name:
            continue
        out.append({"name": name, "type": e.get("entity_type") or e.get("type")})
    return out


def _modulation_for_bridge(unit):
    """Build a {drug, target, direction} modulation hint for the bridge.

    Direction comes from structured_fields.direction when present, otherwise from
    polarity. drug/target are filled from structured_fields when available.
    """
    sf = unit.get("structured_fields") or {}
    direction = None
    if isinstance(sf, dict):
        direction = sf.get("direction") or sf.get("effect_direction") or sf.get("modulation_direction")
    if not direction:
        direction = _POLARITY_TO_DIRECTION.get(unit.get("polarity"), "unclear")
    mod = {"direction": direction}
    if isinstance(sf, dict):
        if sf.get("modulator"):
            mod["drug"] = sf["modulator"]
        if sf.get("target"):
            mod["target"] = sf["target"]
    return mod


def _composite_score(unit):
    """Return the numeric composite score for an evidence unit, if scored."""
    score = unit.get("score")
    if isinstance(score, dict):
        cs = score.get("composite_score")
        return cs if isinstance(cs, (int, float)) else None
    if isinstance(score, (int, float)):
        return score
    return None


def _linked_evidence_objs(evidence_ids, evidence_map):
    """Build the rich linked_evidence array the bridge reads (embedded entities/modulation)."""
    objs = []
    for eid in evidence_ids:
        unit = evidence_map.get(eid)
        if not unit:
            objs.append({"evidence_id": eid, "entities": [], "modulation": {}})
            continue
        obj = {
            "evidence_id": eid,
            "evidence_type": unit.get("evidence_type"),
            "claim": unit.get("claim", ""),
            "entities": _entities_for_bridge(unit),
            "modulation": _modulation_for_bridge(unit),
            "polarity": unit.get("polarity"),
        }
        cs = _composite_score(unit)
        if cs is not None:
            obj["score"] = cs
        if isinstance(unit.get("score"), dict) and unit["score"].get("grade_level"):
            obj["grade"] = unit["score"]["grade_level"]
        objs.append(obj)
    return objs


def _draft_evidence_ids(draft):
    """Extract clean evidence-id strings from a draft's evidence_links."""
    ids = []
    for link in draft.get("evidence_links") or []:
        if isinstance(link, dict) and link.get("evidence_id"):
            ids.append(str(link["evidence_id"]))
        elif isinstance(link, str):
            ids.append(link)
    return list(dict.fromkeys(ids))


# ---------------------------------------------------------------------------
# Export assembly
# ---------------------------------------------------------------------------

def build_export(run_dir, paper_id, force_auto_approve=False):
    """Build review_export.json. Never raises on a missing review_state."""
    inputs = stage_input_paths("review_export", run_dir)
    drafts = load_jsonl(inputs["draft_entries.jsonl"])
    evidence = load_jsonl(inputs["evidence_units.jsonl"])
    relations = load_relations(run_dir)
    source_blocks = load_source_blocks(run_dir)

    evidence_map = {e["evidence_id"]: e for e in evidence}
    draft_map = {d["entry_id"]: d for d in drafts}

    # Decide mode.
    review_state_path = inputs.get("review_state.json")
    has_review_state = bool(review_state_path) and os.path.exists(review_state_path)
    auto_approve = force_auto_approve or not has_review_state

    review_state = {}
    if has_review_state and not force_auto_approve:
        try:
            review_state = load_json(review_state_path)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"  WARNING: could not read review_state.json ({exc}); falling back to auto-approve.")
            auto_approve = True

    reviewed = review_state.get("entries", {}) if isinstance(review_state, dict) else {}

    # Determine each draft's decision.
    decisions = {}  # entry_id -> decision
    if auto_approve:
        print("  Mode: AUTO-APPROVE (headless). All drafts exported as pending_review for LibKb to grade.")
        for d in drafts:
            decisions[d["entry_id"]] = "pending_review"
    else:
        print("  Mode: REVIEWED. Honouring 08_review/review_state.json decisions.")
        for d in drafts:
            state = reviewed.get(d["entry_id"], {})
            decision = state.get("status") or state.get("decision")
            if decision not in ("approved", "rejected", "pending_review"):
                # Unreviewed-but-present drafts are surfaced as pending_review rather
                # than silently dropped, so nothing is lost before LibKb review.
                decision = "pending_review"
            decisions[d["entry_id"]] = decision

    approved = [eid for eid, d in decisions.items() if d == "approved"]
    rejected = [eid for eid, d in decisions.items() if d == "rejected"]
    pending = [eid for eid, d in decisions.items() if d == "pending_review"]

    # Build reviewed_entries (schema shape + bridge shape on the same object).
    reviewed_entries = []
    for entry_id, decision in decisions.items():
        draft = draft_map.get(entry_id)
        if draft is None:
            continue
        evidence_ids = _draft_evidence_ids(draft)
        linked_evidence = _linked_evidence_objs(evidence_ids, evidence_map)
        claim_text = draft.get("main_claim", "")

        entry = {
            # --- contract schema fields ---
            "entry_id": entry_id,
            "paper_id": paper_id,
            "evidence_type": draft.get("evidence_type", "unknown"),
            "reviewed_claim": claim_text,
            "structured_fields": draft.get("structured_fields", {}),
            "evidence_links": draft.get("evidence_links", []),
            "experimental_model_summary": draft.get("experimental_model_summary", {}),
            "review": {"decision": decision},
            # --- LibKb-bridge-compatible fields (same object) ---
            "main_claim": claim_text,
            "evidence_ids": evidence_ids,
            "linked_evidence": linked_evidence,
        }
        if draft.get("relation_summary"):
            entry["relation_summary"] = draft["relation_summary"]
        state = reviewed.get(entry_id, {})
        if state.get("notes"):
            entry["review"]["notes"] = state["notes"]
        reviewed_entries.append(entry)

    # Build reviewed_evidence_units (full units; bridge ingests these as Extractions).
    reviewed_evidence = []
    evidence_review = review_state.get("evidence", {}) if isinstance(review_state, dict) else {}
    for unit in evidence:
        u = dict(unit)
        coverage = dict(u.get("review_coverage", {}) or {})
        if evidence_review.get(u.get("evidence_id")):
            coverage["reviewed"] = True
        coverage.setdefault("status", "unreviewed")
        u["review_coverage"] = coverage
        u.setdefault("normalization_status", "not_normalized")
        reviewed_evidence.append(u)

    audit = {
        "reviewer": review_state.get("reviewer", "auto") if isinstance(review_state, dict) else "auto",
        "reviewed_at": (review_state.get("updated_at") if isinstance(review_state, dict) else None)
                       or datetime.now().isoformat(),
        "mode": "auto_approve" if auto_approve else "reviewed",
        "entry_count": len(reviewed_entries),
        "approved_count": len(approved),
        "rejected_count": len(rejected),
        "pending_count": len(pending),
        "relation_count": len(relations),
        "evidence_coverage_summary": _build_coverage_summary(reviewed_entries, evidence),
        "notes": review_state.get("export_notes", "") if isinstance(review_state, dict) else "",
    }

    export = {
        "package_id": f"{paper_id}_export_{datetime.now().strftime('%Y%m%d')}",
        "paper_id": paper_id,
        "stage": "review_export",
        "schema_version": "0.1.0",
        "normalization_status": "not_normalized",
        "paper_metadata": _paper_metadata_from_source_blocks(source_blocks),
        "reviewed_entries": reviewed_entries,
        "reviewed_evidence_units": reviewed_evidence,
        "evidence_relations": relations,
        "review_audit": audit,
    }

    forbidden_errs = validate_forbidden(export, "review_export")
    for e in forbidden_errs:
        print(f"  FORBIDDEN: {e}")

    return export


def _build_coverage_summary(reviewed_entries, evidence):
    all_ids = set(e["evidence_id"] for e in evidence)
    linked = set()
    for entry in reviewed_entries:
        if entry.get("review", {}).get("decision") in ("approved", "pending_review"):
            for eid in entry.get("evidence_ids", []):
                linked.add(eid)
    return {
        "total_evidence_units": len(evidence),
        "evidence_in_exported_entries": len(linked),
        "coverage_pct": round(len(linked) / len(all_ids) * 100, 1) if all_ids else 0,
        "unreferenced_evidence_ids": sorted(all_ids - linked),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_export(export):
    errors = []
    errs, _ = validate_record(export, "review_export")
    errors.extend(errs)

    valid_decisions = {"approved", "rejected", "pending_review"}
    for entry in export.get("reviewed_entries", []):
        decision = entry.get("review", {}).get("decision", "")
        if decision not in valid_decisions:
            errors.append(f"Entry {entry.get('entry_id')}: invalid review decision '{decision}'")
        if not entry.get("reviewed_claim"):
            errors.append(f"Entry {entry.get('entry_id')}: empty reviewed_claim")

    for unit in export.get("reviewed_evidence_units", []):
        errs, _ = validate_record(unit, "evidence_unit")
        for e in errs:
            errors.append(f"Evidence {unit.get('evidence_id', '?')}: {e}")

    return errors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    run_dir = sys.argv[1]
    paper_id = sys.argv[2]
    force_auto = "--auto-approve" in sys.argv

    print("=== Review Export Builder ===")
    print(f"Run dir: {run_dir}")
    print(f"Paper ID: {paper_id}")

    # draft_entries + evidence_units are mandatory; review_state is optional.
    inputs = stage_input_paths("review_export", run_dir)
    for key in ("draft_entries.jsonl", "evidence_units.jsonl"):
        if not os.path.exists(inputs[key]):
            print(f"ERROR: Required input not found: {inputs[key]}")
            sys.exit(1)

    export = build_export(run_dir, paper_id, force_auto_approve=force_auto)

    audit = export["review_audit"]
    print(f"\n=== Export Summary ===")
    print(f"Entries: {audit['entry_count']} "
          f"({audit['approved_count']} approved, {audit['rejected_count']} rejected, "
          f"{audit['pending_count']} pending_review)")
    cov = audit["evidence_coverage_summary"]
    print(f"Evidence: {cov['total_evidence_units']} total, "
          f"{cov['evidence_in_exported_entries']} referenced ({cov['coverage_pct']}%)")
    print(f"Relations carried: {audit['relation_count']}")

    print(f"\n=== Validation ===")
    errors = validate_export(export)
    if errors:
        print(f"{len(errors)} validation error(s):")
        for e in errors[:10]:
            print(f"  - {e}")
    else:
        print("0 validation errors")

    out_path = stage_output_paths("review_export", run_dir)["review_export.json"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False, indent=2)

    print(f"\nOutput: {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()
