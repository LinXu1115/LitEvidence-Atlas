"""
Intra-document aggregation + EvidenceNet composite scoring + enum normalization.

This module is the in-stage *finalizer* for the evidence_units stage. It is imported
by extract_evidence.py (and consensus_evidence.py) and runs right after raw LLM
extraction, before evidence_units.jsonl is written. It can also run standalone:

    python src/evidence/enrich_score.py <run_dir> <paper_id>     # re-finalize in place

What it does (all deterministic — no network):

1. normalize_units(): coerce every enum-valued field to an in-dictionary value.
   Out-of-dictionary tokens (the handover's "字典还不够完善" + LLM 用 mixed/both 失败模式)
   are mapped to a controlled fallback (`other` / `unknown`) and counted, instead of
   silently breaking validation. This is EvidenceNet's "normalize against vocabulary"
   step adapted to a closed enum world.

2. aggregate_units(): EvidenceNet intra-document aggregation (Prompt A2 semantics,
   done deterministically). Removes EXACT duplicate evidence (same type + same
   normalized claim + same quote), merging their provenance into merged_from, and
   fills missing fields from the duplicate. Distinct experiments are preserved.

3. score_units(): EvidenceNet composite quality score (paper eq. 5)
       S(e) = (w1*S_type + w2*S_impact + w3*S_stat + w4*S_sample)*(1-λ) + λ*C_LLM
   with the sample-size term log-normalized, then mapped to grade A-D. study_design
   and clinical_stage are inferred when the LLM did not supply them.
"""

import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.core.contracts import get_dictionary, stage_output_paths


# ---------------------------------------------------------------------------
# Scoring weights (EvidenceNet eq. 5). Sum of w1..w4 == 1.0.
# ---------------------------------------------------------------------------
W_TYPE = 0.30
W_IMPACT = 0.20
W_STAT = 0.30
W_SAMPLE = 0.20
LAMBDA = 0.30  # weight given to raw LLM confidence

# Default journal-impact proxy. The 853 pipeline is single-paper and usually has no
# per-evidence impact factor; the LibKb bridge may inject one via EVIDENCE_IMPACT_SCORE.
DEFAULT_IMPACT_SCORE = float(os.environ.get("EVIDENCE_IMPACT_SCORE", "0.5"))

STUDY_DESIGN_SCORE = {
    "meta_analysis": 1.00,
    "rct": 0.90,
    "cohort": 0.70,
    "case_control": 0.60,
    "observational": 0.50,
    "in_vivo": 0.55,
    "ex_vivo": 0.50,
    "in_vitro": 0.40,
    "computational": 0.30,
    "unknown": 0.35,
}

# Continuous-score -> grade thresholds. Tuned so grade C dominates, matching the
# EvidenceNet released distribution (C ~75%, B ~20%, A/D small).
GRADE_THRESHOLDS = [("A", 0.75), ("B", 0.60), ("C", 0.40), ("D", 0.0)]


# ---------------------------------------------------------------------------
# Enum normalization
# ---------------------------------------------------------------------------

def _dict_set(name):
    try:
        return set(get_dictionary(name))
    except KeyError:
        return set()


# Hand-built synonym maps for the values LLMs most often emit out-of-vocabulary.
_INVIVO_MAP = {
    "both": "unknown", "mixed": "unknown", "vivo": "in_vivo", "vitro": "in_vitro",
    "in vivo": "in_vivo", "in vitro": "in_vitro", "ex vivo": "ex_vivo",
    "in silico": "in_silico", "insilico": "in_silico", "n/a": "unknown", "na": "unknown",
}
_MODEL_LEVEL_MAP = {
    "patient": "clinical_patient", "patients": "clinical_patient",
    "patient_cohort": "clinical_patient", "cohort": "clinical_patient",
    "clinical": "clinical_patient", "clinical_sample": "clinical_patient",
    "subjects": "clinical_patient", "participants": "clinical_patient",
    "mouse": "animal", "mice": "animal", "rat": "animal", "rats": "animal",
    "animal_model": "animal", "in_vivo": "animal", "mouse_model": "animal",
    "xenograft": "animal", "zebrafish": "animal",
    "cell_line": "cell", "cells": "cell", "cell_lines": "cell",
    "cell_culture": "cell", "primary_cell": "cell", "primary_cells": "cell",
    "human": "human_sample", "human_tissue": "human_sample", "biopsy": "human_sample",
    "human_cells": "human_sample", "human_sample": "human_sample",
    "tissue_sample": "tissue", "organ": "tissue",
    "organoids": "organoid", "spheroid": "organoid",
    "insilico": "in_silico", "in_silico_model": "in_silico", "computational": "in_silico",
    "mixed": "unknown", "both": "unknown", "n/a": "unknown", "na": "unknown",
}
_ENTITY_TYPE_MAP = {
    "compound": "drug", "chemical": "drug", "small_molecule": "drug",
    "mrna": "gene", "rna": "gene", "transcript": "gene", "lncrna": "gene",
    "mirna": "gene", "receptor": "protein", "enzyme": "protein", "kinase": "protein",
    "transcription_factor": "protein", "lipid": "metabolite", "ion": "metabolite",
    "method": "assay_method", "assay": "assay_method", "technique": "assay_method",
    "celltype": "cell_type", "cellline": "cell_line", "organ": "tissue",
}
_POLARITY_MAP = {
    "increase": "positive", "increased": "positive", "up": "positive",
    "activation": "positive", "decrease": "negative", "decreased": "negative",
    "down": "negative", "inhibition": "negative", "none": "neutral",
    "n/a": "unclear", "na": "unclear", "unknown": "unclear", "": "neutral",
}


def _coerce(value, valid, synonyms, fallback, counter, label):
    """Coerce one scalar to an in-dictionary value, recording any change."""
    if value is None:
        return None
    raw = str(value).strip()
    low = raw.lower().replace("-", "_").replace(" ", "_")
    if raw in valid:
        return raw
    if low in valid:
        if low != raw:
            counter.append((label, raw, low))
        return low
    if low in synonyms and synonyms[low] in valid:
        counter.append((label, raw, synonyms[low]))
        return synonyms[low]
    # bare 'in vivo' style with space already covered; final fallback
    counter.append((label, raw, fallback))
    return fallback


def normalize_units(units):
    """Coerce all enum-valued fields to in-dictionary values. Returns (units, changes)."""
    valid_evidence = _dict_set("evidence_type")
    valid_entity = _dict_set("entity_type")
    valid_polarity = {"positive", "negative", "neutral", "mixed", "unclear"}
    valid_invivo = {"in_vivo", "in_vitro", "ex_vivo", "in_silico", "unknown"}
    valid_model_level = {
        "cell", "tissue", "organoid", "animal", "human_sample",
        "clinical_patient", "in_silico", "unknown",
    }
    valid_study = _dict_set("study_design")
    valid_stage = _dict_set("clinical_stage")
    changes = []

    for u in units:
        # evidence_type: if invalid, fall back to mechanism_pathway (most generic) + log
        et = u.get("evidence_type")
        if et not in valid_evidence:
            new = _coerce(et, valid_evidence, {}, "mechanism_pathway", changes, "evidence_type")
            u["evidence_type"] = new

        u["polarity"] = _coerce(
            u.get("polarity"), valid_polarity, _POLARITY_MAP, "neutral", changes, "polarity"
        ) or "neutral"

        em = u.get("experimental_model")
        if isinstance(em, dict):
            if em.get("model_level") is not None:
                em["model_level"] = _coerce(
                    em.get("model_level"), valid_model_level, _MODEL_LEVEL_MAP,
                    "unknown", changes, "model_level",
                )
            else:
                em["model_level"] = "unknown"
            if em.get("in_vivo_or_in_vitro") is not None:
                em["in_vivo_or_in_vitro"] = _coerce(
                    em.get("in_vivo_or_in_vitro"), valid_invivo, _INVIVO_MAP,
                    "unknown", changes, "in_vivo_or_in_vitro",
                )

        for ent in u.get("raw_entities", []) or []:
            if isinstance(ent, dict) and ent.get("entity_type") is not None:
                ent["entity_type"] = _coerce(
                    ent.get("entity_type"), valid_entity, _ENTITY_TYPE_MAP,
                    "other", changes, "entity_type",
                )

        # study_design / clinical_stage: only coerce if already present & invalid
        if u.get("study_design") is not None and valid_study:
            u["study_design"] = _coerce(
                u.get("study_design"), valid_study, {"randomized": "rct"},
                "unknown", changes, "study_design",
            )
        if u.get("clinical_stage") is not None and valid_stage:
            u["clinical_stage"] = _coerce(
                u.get("clinical_stage"), valid_stage,
                {"phase1": "phase_i", "phase2": "phase_ii", "phase3": "phase_iii"},
                "unknown", changes, "clinical_stage",
            )

    return units, changes


# ---------------------------------------------------------------------------
# Intra-document aggregation (EvidenceNet Prompt A2, deterministic)
# ---------------------------------------------------------------------------

def _norm_text(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _dup_key(u):
    quote = ""
    st = u.get("source_trace")
    if isinstance(st, dict):
        quote = _norm_text(st.get("quote"))
    return (u.get("evidence_type"), _norm_text(u.get("claim")), quote)


def _merge_fill(canonical, other):
    """Fill empty fields of canonical from other; combine provenance."""
    for k, v in other.items():
        cur = canonical.get(k)
        if cur in (None, "", [], {}):
            canonical[k] = v
        elif isinstance(cur, dict) and isinstance(v, dict):
            for kk, vv in v.items():
                if canonical[k].get(kk) in (None, "", [], {}):
                    canonical[k][kk] = vv
    # combine source block ids
    cst = canonical.setdefault("source_trace", {})
    ost = other.get("source_trace", {}) or {}
    if isinstance(cst, dict):
        ids = list(dict.fromkeys((cst.get("source_block_ids") or []) + (ost.get("source_block_ids") or [])))
        cst["source_block_ids"] = ids
    # track merged provenance
    meta = canonical.setdefault("extraction_meta", {})
    merged = meta.get("merged_from") or []
    if other.get("evidence_id"):
        merged.append(other["evidence_id"])
    if merged:
        meta["merged_from"] = list(dict.fromkeys(merged))


def aggregate_units(units):
    """Remove exact-duplicate evidence, merging provenance. Returns (units, n_removed)."""
    seen = {}
    out = []
    removed = 0
    for u in units:
        key = _dup_key(u)
        if key in seen:
            _merge_fill(seen[key], u)
            removed += 1
        else:
            seen[key] = u
            out.append(u)
    return out, removed


# ---------------------------------------------------------------------------
# study_design / clinical_stage inference
# ---------------------------------------------------------------------------

def infer_study_design(u):
    if u.get("study_design"):
        return u["study_design"]
    claim = _norm_text(u.get("claim"))
    if "meta-analysis" in claim or "meta analysis" in claim or "systematic review" in claim:
        return "meta_analysis"
    if "randomized" in claim or "randomised" in claim or "double-blind" in claim:
        return "rct"
    if "case-control" in claim or "case control" in claim:
        return "case_control"
    if "cohort" in claim:
        return "cohort"
    em = u.get("experimental_model", {}) or {}
    mode = em.get("in_vivo_or_in_vitro")
    level = em.get("model_level")
    if mode == "in_vitro":
        return "in_vitro"
    if mode == "in_vivo":
        return "in_vivo"
    if mode == "in_silico" or level == "in_silico":
        return "computational"
    if level in ("clinical_patient", "human_sample"):
        return "observational"
    return "unknown"


def infer_clinical_stage(u):
    if u.get("clinical_stage"):
        return u["clinical_stage"]
    claim = _norm_text(u.get("claim"))
    for kw, val in [("phase iii", "phase_iii"), ("phase 3", "phase_iii"),
                    ("phase ii", "phase_ii"), ("phase 2", "phase_ii"),
                    ("phase i", "phase_i"), ("phase 1", "phase_i")]:
        if kw in claim:
            return val
    em = u.get("experimental_model", {}) or {}
    if em.get("model_level") in ("clinical_patient", "human_sample"):
        return "clinical"
    # Clinical study designs (whether inferred or explicit) imply a clinical stage,
    # even if the model level was not captured.
    design = u.get("study_design") or infer_study_design(u)
    if design in ("rct", "cohort", "case_control", "meta_analysis"):
        return "clinical"
    if design in ("in_vitro", "in_vivo", "computational"):
        return "preclinical"
    return "preclinical"


# ---------------------------------------------------------------------------
# Composite scoring (EvidenceNet eq. 5)
# ---------------------------------------------------------------------------

_P_RE = re.compile(r"p\s*[<=≈~]?\s*([0-9]*\.?[0-9]+)\s*(e-?[0-9]+)?", re.I)


def _statistics_score(stats):
    if not isinstance(stats, dict):
        return 0.30
    pval = stats.get("p_value")
    if pval:
        m = _P_RE.search(str(pval))
        if m:
            try:
                val = float(m.group(1) + (m.group(2) or ""))
                if val < 0.001:
                    return 0.95
                if val < 0.01:
                    return 0.90
                if val < 0.05:
                    return 0.80
                return 0.55  # reported but non-significant
            except ValueError:
                return 0.70
        return 0.70  # p-value mentioned but not parseable
    if stats.get("effect_size"):
        return 0.60
    return 0.30


def _sample_size_score(stats):
    n = None
    if isinstance(stats, dict):
        n = stats.get("sample_size")
    try:
        n = int(n)
    except (TypeError, ValueError):
        return 0.20
    if n <= 0:
        return 0.20
    # log-normalized: n=1000 -> 1.0, n=10 -> ~0.33
    return max(0.20, min(1.0, math.log10(n + 1) / math.log10(1001)))


def _grade(composite):
    for g, thr in GRADE_THRESHOLDS:
        if composite >= thr:
            return g
    return "D"


def score_unit(u, impact_score=None):
    sd = infer_study_design(u)
    stage = infer_clinical_stage(u)
    u["study_design"] = sd
    u["clinical_stage"] = stage

    s_type = STUDY_DESIGN_SCORE.get(sd, 0.35)
    s_impact = DEFAULT_IMPACT_SCORE if impact_score is None else float(impact_score)
    s_stat = _statistics_score(u.get("statistics"))
    s_sample = _sample_size_score(u.get("statistics"))

    meta = u.get("extraction_meta") or {}
    c_llm = meta.get("confidence")
    try:
        c_llm = float(c_llm)
    except (TypeError, ValueError):
        c_llm = 0.7

    base = W_TYPE * s_type + W_IMPACT * s_impact + W_STAT * s_stat + W_SAMPLE * s_sample
    composite = round(base * (1 - LAMBDA) + LAMBDA * c_llm, 4)
    composite = max(0.0, min(1.0, composite))

    u["score"] = {
        "impact_score": round(s_impact, 4),
        "study_design_score": round(s_type, 4),
        "statistics_score": round(s_stat, 4),
        "sample_size_score": round(s_sample, 4),
        "llm_confidence": round(c_llm, 4),
        "composite_score": composite,
        "grade_level": _grade(composite),
    }
    return u


def score_units(units, impact_score=None):
    for u in units:
        score_unit(u, impact_score=impact_score)
    return units


# ---------------------------------------------------------------------------
# One-call finalizer used by extract_evidence / consensus_evidence
# ---------------------------------------------------------------------------

def finalize_units(units, impact_score=None, verbose=True):
    """normalize -> aggregate (dedup/enrich) -> score. Renumbers evidence_ids."""
    units, changes = normalize_units(units)
    units, removed = aggregate_units(units)
    units = score_units(units, impact_score=impact_score)

    # renumber sequentially after dedup
    for i, u in enumerate(units):
        u["evidence_id"] = f"E{i + 1:04d}"
        meta = u.setdefault("extraction_meta", {})
        meta["enriched"] = True

    if verbose:
        from collections import Counter
        grades = Counter(u.get("score", {}).get("grade_level") for u in units)
        print(f"  [finalize] normalized {len(changes)} enum value(s), "
              f"removed {removed} exact duplicate(s)")
        print(f"  [finalize] grade distribution: {dict(grades)}")
    return units, {"enum_changes": changes, "duplicates_removed": removed}


# ---------------------------------------------------------------------------
# Standalone CLI: re-finalize an existing evidence_units.jsonl in place
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        print("Usage: python src/evidence/enrich_score.py <run_dir> <paper_id>")
        sys.exit(1)
    run_dir, paper_id = sys.argv[1], sys.argv[2]
    out = stage_output_paths("evidence_units", run_dir)["evidence_units.jsonl"]
    if not os.path.exists(out):
        print(f"ERROR: {out} not found")
        sys.exit(1)
    units = []
    with open(out, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                units.append(json.loads(line))
    units, _ = finalize_units(units)
    with open(out, "w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    print(f"Re-finalized {len(units)} units -> {out}")


if __name__ == "__main__":
    main()
