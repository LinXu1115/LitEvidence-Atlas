"""批准建议后写回 Domain Pack(§6\"人批 → 版本号 +1\";§11 W24)。

把三种可落库建议写回领域包文件并递增对应 VersionedConfig 的 version:
  - threshold_adjust → scoring.yaml:改 rule_stage.pass_threshold + 追加 threshold_history
  - term_suggest     → glossary.yaml:追加 terms(跳过已存在 canonical)
  - fewshot_add      → fewshots/<schema>.json:写示例存储(few-shot 非 VersionedConfig,无版本号)

核心保持领域无关:只按**键路径**改 YAML,不认识任何领域词。写回会规整 YAML 格式(注释丢失,
git 可追溯),这是\"机器写回配置\"的固有取舍。需要 pyyaml(已是项目依赖)。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _dump(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)


def bump_threshold(
    pack_dir: str | Path, *, pass_threshold: float, history_entry: dict
) -> tuple[int, int]:
    """改 scoring.yaml 的 pass_threshold,追加 threshold_history,version +1。返回 (旧, 新)。"""
    path = Path(pack_dir) / "scoring.yaml"
    data = _load(path)
    data.setdefault("stages", {}).setdefault("rule_stage", {})["pass_threshold"] = (
        pass_threshold
    )
    cal = data.setdefault("calibration", {})
    cal.setdefault("threshold_history", []).append(history_entry)
    old = int(data.get("version", 1))
    data["version"] = old + 1
    _dump(path, data)
    return old, old + 1


def add_glossary_terms(
    pack_dir: str | Path, terms: list[dict]
) -> tuple[int, int, list[str]]:
    """向 glossary.yaml 追加术语(按 canonical 去重),version +1。返回 (旧, 新, 实际新增)。"""
    path = Path(pack_dir) / "glossary.yaml"
    data = _load(path)
    existing = {t["canonical"] for t in data.get("terms", [])}
    added = [t for t in terms if t.get("canonical") and t["canonical"] not in existing]
    data.setdefault("terms", []).extend(added)
    old = int(data.get("version", 1))
    data["version"] = old + 1
    _dump(path, data)
    return old, old + 1, [t["canonical"] for t in added]


def write_fewshots(pack_dir: str | Path, schema_id: str, examples: list[dict]) -> Path:
    """把示例写入 ``fewshots/<schema_id>.json``(目录自动创建)。返回文件路径。"""
    out_dir = Path(pack_dir) / "fewshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{schema_id}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(examples, fh, ensure_ascii=False, indent=2)
    return path


def payload_problem(kind: str, payload: dict | None) -> str | None:
    """检查 feedback_event.payload 是否符合本窗口应用器的契约;不符返回原因,符合返回 None。

    防止跨阶段/异形 payload(如缺 ``terms``)在 apply 时冒出 KeyError —— 转成可读 ValueError,
    也供 ``calibrate list`` 标注\"可应用 / 需迁移\"。仅三种可落库 kind 可应用。
    """
    p = payload or {}
    if kind == "threshold_adjust":
        if "pass_threshold" not in p:
            return "缺少 pass_threshold"
    elif kind == "term_suggest":
        if not p.get("terms"):
            return "缺少 terms(或为空)"
    elif kind == "fewshot_add":
        missing = [k for k in ("schema_id", "examples") if k not in p]
        if missing:
            return f"缺少 {'/'.join(missing)}"
    else:
        return f"kind {kind!r} 不可应用"
    return None


def apply_suggestion_to_pack(
    pack_dir: str | Path, *, kind: str, payload: dict
) -> dict:
    """按 kind 写回 Domain Pack;返回 {config_file, old_version, new_version, ...}。

    Raises:
        ValueError: 告警类(hints/drift)不可应用、kind 未知,或 payload 形状不符契约
            (缺 terms / pass_threshold / examples 等;见 payload_problem)。
    """
    problem = payload_problem(kind, payload)
    if problem is not None:
        raise ValueError(f"feedback_event(kind={kind}) 无法应用:{problem}")
    if kind == "threshold_adjust":
        old, new = bump_threshold(
            pack_dir, pass_threshold=payload["pass_threshold"],
            history_entry=payload.get("history_entry", {}),
        )
        return {"config_file": "scoring.yaml", "old_version": old, "new_version": new}
    if kind == "term_suggest":
        old, new, added = add_glossary_terms(pack_dir, payload["terms"])
        return {
            "config_file": "glossary.yaml", "old_version": old,
            "new_version": new, "added": added,
        }
    if kind == "fewshot_add":
        path = write_fewshots(pack_dir, payload["schema_id"], payload["examples"])
        return {
            "config_file": str(path.relative_to(Path(pack_dir))),
            "old_version": None, "new_version": None,
        }
    raise ValueError(f"kind {kind!r} 不可应用(仅 threshold_adjust/term_suggest/fewshot_add)")
