"""build_relations.py — Evidence-to-evidence relation construction (EvidenceNet Phase 4).

Input:  03_evidence/evidence_units.jsonl
Output: 04_relations/evidence_relations.json

Implements EvidenceNet's hybrid relation induction (paper section 2.5 + Prompt A3):

  1. Rule-based candidate generation (deterministic, always runs):
       - Candidate pairs are filtered by shared normalized biomedical entities and
         claim-text similarity (EvidenceNet "Evidence Filtering: shared entities,
         semantic similarity").
       - A deterministic heuristic proposes a typed relation using evidence_type,
         polarity direction, entity overlap, and section order. Polarity makes the
         SUPPORTS vs CONTRADICTS decision; mechanism->mechanism becomes CAUSAL_CHAIN;
         domain pairs (detection/biomarker/modulation) get domain relations.

  2. Required LLM verification (EvidenceNet Prompt A3):
       - Every rule-generated candidate must be verified by the configured LLM.
       - OPENAI_API_KEY is required and --mock is rejected.
       - Verified edges are marked detection_method="hybrid"/"llm_verified",
         status="verified". The stage fails if the model cannot verify a pair.

This adapts the OLD 853 rule engine (which read `entities`/`modulation`/`section_type`)
to the NEW evidence_unit schema (raw_entities / structured_fields / source_trace).

Usage:
    python src/relations/build_relations.py <run_dir> [paper_id]            # rule candidates + required LLM
"""

import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from src.core.contracts import get_dictionary, stage_input_paths, stage_output_paths
except Exception:  # pragma: no cover - contracts always present in real runs
    get_dictionary = None
    stage_input_paths = None
    stage_output_paths = None


# ---------------------------------------------------------------------------
# Tunables (overridable via env)
# ---------------------------------------------------------------------------

MIN_ENTITY_OVERLAP = float(os.environ.get("RELATION_MIN_OVERLAP", "0.10"))
MIN_TEXT_SIM = float(os.environ.get("RELATION_MIN_TEXT_SIM", "0.12"))
MAX_PER_NODE = int(os.environ.get("RELATION_MAX_PER_NODE", "10"))
API_KEY = os.environ.get("OPENAI_API_KEY", "")
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
MODEL = os.environ.get("RELATION_LLM_MODEL", os.environ.get("EVIDENCE_LLM_MODEL", "deepseek-chat"))

SECTION_ORDER = {
    "abstract": 0, "introduction": 1, "background": 1, "methods": 2, "method": 2,
    "results": 3, "result": 3, "discussion": 4, "conclusion": 5, "conclusions": 5,
    "supplementary": 6, "body": 2, "title": 0, "references": 7, "back_matter": 7,
}

_STOPWORDS = {
    "the", "a", "an", "of", "in", "and", "or", "to", "with", "by", "for", "on",
    "was", "were", "is", "are", "be", "that", "this", "at", "as", "from", "we",
    "showed", "shown", "found", "observed", "compared", "increased", "decreased",
    "after", "during", "via", "than", "between", "into", "their", "its",
}

GENERAL = {"supports", "contradicts", "extends", "refines", "replicates", "causal_chain"}
DOMAIN = {"associated_with", "detects", "modulates", "indicates", "mediates", "targets"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_units(run_dir):
    if stage_input_paths is not None:
        path = stage_input_paths("evidence_relations", run_dir)["evidence_units.jsonl"]
    else:
        path = os.path.join(run_dir, "03_evidence", "evidence_units.jsonl")
    units = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                units.append(json.loads(line))
    return units


# ---------------------------------------------------------------------------
# Feature extraction from the NEW evidence_unit schema
# ---------------------------------------------------------------------------

def entity_names(unit):
    """Normalized entity-name set: raw_entities + salient structured_fields values."""
    names = set()
    for e in unit.get("raw_entities") or []:
        if isinstance(e, dict):
            nm = str(e.get("raw_name") or "").strip().lower()
            if nm:
                names.add(nm)
    sf = unit.get("structured_fields") or {}
    if isinstance(sf, dict):
        # Common type-specific entity-bearing fields across the 7 evidence types.
        for key in ("modulator", "target", "target_process", "biomarker", "marker",
                    "pathway_name", "disease", "method_name", "analyte", "organelle",
                    "interactor_a", "interactor_b", "upstream_trigger", "downstream_effect"):
            v = sf.get(key)
            if isinstance(v, str) and v.strip() and v.strip().lower() != "mock":
                names.add(v.strip().lower())
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item.strip():
                        names.add(item.strip().lower())
    return names


def claim_tokens(unit):
    text = str(unit.get("claim") or "").lower()
    toks = re.findall(r"[a-z0-9\-]+", text)
    return {t for t in toks if len(t) > 2 and t not in _STOPWORDS}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def section_of(unit):
    st = unit.get("source_trace") or {}
    if isinstance(st, dict):
        return str(st.get("section") or "").strip().lower()
    return ""


def section_before(a, b):
    return SECTION_ORDER.get(a, 2) <= SECTION_ORDER.get(b, 2)


def _opposite_polarity(pa, pb):
    pos, neg = {"positive"}, {"negative"}
    return (pa in pos and pb in neg) or (pa in neg and pb in pos)


# ---------------------------------------------------------------------------
# Rule-based classification (EvidenceNet directed semantics + 853 domain rules)
# ---------------------------------------------------------------------------

def classify(source, target, shared, overlap, text_sim):
    """Propose a directed relation type for source -> target, or None."""
    if not shared and text_sim < MIN_TEXT_SIM:
        return None

    st, tt = source.get("evidence_type"), target.get("evidence_type")
    ps, pt = source.get("polarity"), target.get("polarity")
    sec_s, sec_t = section_of(source), section_of(target)

    # --- Domain rules (the 853 7-question relations) ---
    if st == "detection_method" and tt in (
            "intervention_effect", "measurement_panel", "mechanism_pathway",
            "disease_association"):
        return "detects"
    if st == "measurement_panel" and tt in ("disease_association", "intervention_effect"):
        return "indicates"
    if st == "mechanism_pathway" and tt == "intervention_effect":
        return "mediates"
    if st == "intervention_effect" and tt == "mechanism_pathway":
        return "modulates"
    if st == "disease_association" and tt in (
            "mechanism_pathway", "pathway_cellular_function_impact"):
        return "associated_with"

    # --- EvidenceNet general semantic rules ---
    # Same evidence type: the relation is about agreement / refinement / extension.
    if st == tt:
        if _opposite_polarity(ps, pt) and shared:
            return "contradicts"
        # Strong claim + entity agreement, same polarity => replication of a finding.
        if shared and text_sim >= 0.55 and not _opposite_polarity(ps, pt):
            return "replicates"
        # One side carries more quantitative/structured detail => refinement.
        if shared and _detail_score(target) > _detail_score(source) + 1:
            return "refines"
        # Different section, source earlier => the later record extends the earlier.
        if sec_s != sec_t and section_before(sec_s, sec_t):
            return "extends"
        return "supports"

    # Mechanistic ordering across mechanism-like types.
    mech_like = {"mechanism_pathway", "pathway_cellular_function_impact",
                 "organelle_interaction_impact"}
    if st in mech_like and tt in mech_like:
        if len(shared) >= 2:
            return "causal_chain"
        return "supports"

    # Cross-type with shared biology defaults to supportive association.
    if shared:
        return "supports"
    return None


def _detail_score(unit):
    """Heuristic 'specificity' of a unit: more stats/entities/structured fields = higher."""
    score = 0
    stats = unit.get("statistics") or {}
    if isinstance(stats, dict):
        score += sum(1 for k in ("p_value", "effect_size", "sample_size") if stats.get(k))
    score += len(unit.get("raw_entities") or [])
    sf = unit.get("structured_fields") or {}
    if isinstance(sf, dict):
        score += sum(1 for v in sf.values() if v not in (None, "", [], "mock"))
    return score


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def generate_candidates(units):
    ents = {u["evidence_id"]: entity_names(u) for u in units}
    toks = {u["evidence_id"]: claim_tokens(u) for u in units}
    cands = []
    n = len(units)
    for i in range(n):
        for j in range(i + 1, n):
            ua, ub = units[i], units[j]
            ia, ib = ua["evidence_id"], ub["evidence_id"]
            shared = ents[ia] & ents[ib]
            overlap = jaccard(ents[ia], ents[ib])
            text_sim = jaccard(toks[ia], toks[ib])
            if overlap < MIN_ENTITY_OVERLAP and text_sim < MIN_TEXT_SIM:
                continue

            rel = classify(ua, ub, shared, overlap, text_sim)
            src, tgt = ua, ub
            if rel is None:
                rel = classify(ub, ua, shared, overlap, text_sim)
                src, tgt = ub, ua
            if rel is None:
                continue

            cands.append({
                "relation_id": "",
                "paper_id": src.get("paper_id", ""),
                "source_evidence_id": src["evidence_id"],
                "target_evidence_id": tgt["evidence_id"],
                "relation_type": rel,
                "detection_method": "rule_based",
                "status": "candidate",
                "shared_entities": sorted(shared),
                "entity_overlap": round(overlap, 3),
                "similarity": round(max(overlap, text_sim), 3),
                "confidence": round(0.5 + 0.4 * max(overlap, text_sim), 3),
                "rationale": _rule_rationale(rel, shared, src, tgt),
            })
    return cands


def _rule_rationale(rel, shared, src, tgt):
    se = ", ".join(sorted(shared)[:4]) if shared else "claim-text similarity"
    return (f"Rule-based: {src.get('evidence_type')} -> {tgt.get('evidence_type')} "
            f"({rel}); shared={se}")


# ---------------------------------------------------------------------------
# Required LLM verification (EvidenceNet Prompt A3)
# ---------------------------------------------------------------------------

PROMPT_A3_SYSTEM = (
    "You are an expert in biomedical evidence synthesis and evidence-based medicine. "
    "Your task is to classify the relationship between two pieces of experimental "
    "evidence extracted from scientific papers. Output only valid JSON. No markdown "
    "and no explanation outside the JSON object."
)


def _unit_by_id(units):
    return {u["evidence_id"]: u for u in units}


def _a3_user_prompt(a, b, rule_rel):
    def fld(u, *path):
        cur = u
        for p in path:
            if isinstance(cur, dict):
                cur = cur.get(p)
            else:
                return ""
        return cur if isinstance(cur, (str, int, float)) else ""

    ents_a = ", ".join(e.get("raw_name", "") for e in (a.get("raw_entities") or []) if isinstance(e, dict))
    ents_b = ", ".join(e.get("raw_name", "") for e in (b.get("raw_entities") or []) if isinstance(e, dict))
    return f"""Classify the relationship between Evidence A and Evidence B.

Evidence A:
Claim       : {a.get('claim','')}
Type        : {a.get('evidence_type','')}
Polarity    : {a.get('polarity','')}
Study design: {a.get('study_design','')}
Key entities: {ents_a}

Evidence B:
Claim       : {b.get('claim','')}
Type        : {b.get('evidence_type','')}
Polarity    : {b.get('polarity','')}
Study design: {b.get('study_design','')}
Key entities: {ents_b}

Rule-based preliminary classification: {rule_rel}

Choose exactly one relationship:
- SUPPORTS
- CONTRADICTS
- REFINES
- EXTENDS
- REPLICATES
- CAUSAL_CHAIN
- ASSOCIATED_WITH
- DETECTS
- MODULATES
- INDICATES
- MEDIATES
- TARGETS

Respond in the following JSON format:
{{"relation_type": "<one of the listed types>", "confidence": <float 0.0-1.0>, "rationale": "<one sentence explanation>"}}"""


def _call_llm(system_prompt, user_prompt, retries=2):
    import urllib.request
    import urllib.error
    url = f"{BASE_URL}/chat/completions"
    body = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 300,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {API_KEY}")
    for attempt in range(retries):
        try:
            resp = urllib.request.urlopen(req, timeout=60)
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            if attempt < retries - 1:
                time.sleep(3)
                continue
            raise RuntimeError(f"LLM relation verification failed: {e}") from e
    raise RuntimeError("LLM relation verification failed without an exception")


def _parse_a3(text):
    if not text:
        return None
    t = text.strip()
    if t.startswith("```"):
        t = "\n".join(l for l in t.split("\n") if not l.strip().startswith("```"))
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(t[start:end + 1])
    except json.JSONDecodeError:
        return None
    rt = str(obj.get("relation_type", "")).strip().lower()
    if rt not in GENERAL and rt not in DOMAIN:
        raise ValueError(f"LLM returned unsupported relation_type: {obj.get('relation_type')!r}")
    return {
        "relation_type": rt,
        "confidence": float(obj.get("confidence", 0.7)),
        "rationale": str(obj.get("rationale", "")).strip(),
    }


def verify_with_llm(relations, units):
    """Run Prompt A3 on every candidate; LLM verification is mandatory."""
    by_id = _unit_by_id(units)
    verified = 0
    for r in relations:
        a = by_id.get(r["source_evidence_id"])
        b = by_id.get(r["target_evidence_id"])
        if not a or not b:
            raise RuntimeError(
                f"Cannot verify relation {r.get('relation_id') or '<pending>'}: "
                f"missing evidence unit {r['source_evidence_id']} or {r['target_evidence_id']}"
            )
        out = _parse_a3(_call_llm(PROMPT_A3_SYSTEM, _a3_user_prompt(a, b, r["relation_type"])))
        if out is None:
            raise RuntimeError(
                f"LLM returned empty/unparseable relation verification for "
                f"{r['source_evidence_id']} -> {r['target_evidence_id']}"
            )
        changed = out["relation_type"] != r["relation_type"]
        r["relation_type"] = out["relation_type"]
        r["detection_method"] = "hybrid" if changed else "llm_verified"
        r["status"] = "verified"
        r["confidence"] = round(out["confidence"], 3)
        if out["rationale"]:
            r["rationale"] = out["rationale"]
        verified += 1
    return verified


# ---------------------------------------------------------------------------
# Post-processing: dedup + per-node cap + id assignment
# ---------------------------------------------------------------------------

TYPE_PRIORITY = {
    "targets": 0, "mediates": 1, "modulates": 2, "detects": 3, "indicates": 4,
    "causal_chain": 5, "associated_with": 6, "contradicts": 7, "replicates": 8,
    "refines": 9, "extends": 10, "supports": 11,
}


def postprocess(cands, paper_id):
    # Dedup by (source, target, type), keep highest similarity.
    seen = {}
    for r in cands:
        key = (r["source_evidence_id"], r["target_evidence_id"], r["relation_type"])
        if key not in seen or r["similarity"] > seen[key]["similarity"]:
            seen[key] = r
    deduped = list(seen.values())

    deduped.sort(key=lambda r: (TYPE_PRIORITY.get(r["relation_type"], 99), -r["similarity"]))
    out_counts = defaultdict(int)
    capped = []
    for r in deduped:
        if out_counts[r["source_evidence_id"]] < MAX_PER_NODE:
            capped.append(r)
            out_counts[r["source_evidence_id"]] += 1

    for idx, r in enumerate(capped):
        r["relation_id"] = f"{paper_id}_R{idx + 1:04d}"
    return capped


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/relations/build_relations.py <run_dir> [paper_id]")
        sys.exit(1)

    run_dir = sys.argv[1]
    mock = "--mock" in sys.argv
    if mock:
        print("ERROR: --mock is no longer allowed for evidence relations; LLM verification is required.")
        sys.exit(1)
    if not API_KEY:
        print("ERROR: OPENAI_API_KEY is required for evidence relation LLM verification.")
        sys.exit(1)
    paper_id = None
    for arg in sys.argv[2:]:
        if not arg.startswith("--"):
            paper_id = arg
            break
    if paper_id is None:
        paper_id = Path(run_dir).resolve().name

    units = load_units(run_dir)
    print(f"=== Evidence Relations ===")
    print(f"  Evidence units: {len(units)}")
    with_ents = sum(1 for u in units if entity_names(u))
    print(f"  Units with entities: {with_ents}/{len(units)}")

    cands = generate_candidates(units)
    print(f"  Rule-based candidates: {len(cands)}")

    n = verify_with_llm(cands, units)
    print(f"  LLM-verified pairs: {n}/{len(cands)}")

    relations = postprocess(cands, paper_id)

    if stage_output_paths is not None:
        out_path = stage_output_paths("evidence_relations", run_dir)["evidence_relations.json"]
    else:
        out_path = os.path.join(run_dir, "04_relations", "evidence_relations.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(relations, f, ensure_ascii=False, indent=2)

    counts = Counter(r["relation_type"] for r in relations)
    print(f"\n  Relations: {len(relations)}")
    for rt, c in counts.most_common():
        print(f"    {rt}: {c}")
    print(f"  Output: {out_path}")


if __name__ == "__main__":
    main()
