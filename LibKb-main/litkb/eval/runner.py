"""回归编排与报告(§6 评估闭环;§11 W25)。

`run_eval` 注入预测器、纯函数可测;`evaluate` 用真实 pack 接线真实预测器。报告按 config_version
落盘(``config_version_stamp``),`find_prior` 找最近的**异版本**报告,`compare`/`render_eval`
给出与上一版对比(防"越改越差")。渲染 GBK 安全(无 ⚠/✓ 等非 GBK 字符)。领域无关。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from litkb.eval.golden import GoldenRecord, load_golden
from litkb.eval.metrics import binary_prf, label_accuracy
from litkb.eval.predictors import relevance_predictor, tier_predictor


@dataclass(frozen=True)
class EvalReport:
    """一次回归的结果(可序列化、可跨版本对比)。"""

    config_version: str
    n_relevance: int
    relevance: dict = field(default_factory=dict)
    n_grading: int = 0
    grading: dict = field(default_factory=dict)


def run_eval(
    records: list[GoldenRecord],
    *,
    config_version: str,
    predict_relevance: Callable[[GoldenRecord], str],
    predict_tier: Callable[[GoldenRecord], str | None],
) -> EvalReport:
    """对 golden 记录跑回归(注入预测器,纯)。relevance→P/R/F1,grading→准确率+混淆。"""
    rel = [r for r in records if r.kind == "relevance"]
    grd = [r for r in records if r.kind == "grading"]
    y_true = [r.gold == "in_scope" for r in rel]
    y_pred = [predict_relevance(r) == "in_scope" for r in rel]
    pairs = [(r.gold, predict_tier(r) or "unscored") for r in grd]
    return EvalReport(
        config_version=config_version,
        n_relevance=len(rel),
        relevance=binary_prf(y_true, y_pred),
        n_grading=len(grd),
        grading=label_accuracy(pairs),
    )


def evaluate(pack, golden_path: str | Path) -> EvalReport:
    """用真实 pack 接线真实预测器并跑回归(读 golden 文件;无 DB/网络)。"""
    from litkb.config import config_version_stamp

    records = load_golden(golden_path)
    return run_eval(
        records,
        config_version=config_version_stamp(pack),
        predict_relevance=relevance_predictor(pack),
        predict_tier=tier_predictor(pack),
    )


def _sanitize(version: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", version).strip("_")


def save_report(report: EvalReport, reports_dir: str | Path) -> Path:
    """把报告写入 ``reports_dir/<版本戳>__<时间戳>.json``(含 saved_at)。返回路径。"""
    d = Path(reports_dir)
    d.mkdir(parents=True, exist_ok=True)
    saved_at = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    payload = {**asdict(report), "saved_at": saved_at}
    path = d / f"{_sanitize(report.config_version)}__{saved_at}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_reports(reports_dir: str | Path) -> list[dict]:
    """读 reports_dir 下所有 .json 报告,按 saved_at 升序。目录不存在 → []。"""
    d = Path(reports_dir)
    if not d.exists():
        return []
    out: list[dict] = []
    for fp in d.glob("*.json"):
        try:
            out.append(json.loads(fp.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    return sorted(out, key=lambda r: r.get("saved_at", ""))


def find_prior(reports_dir: str | Path, current_version: str) -> dict | None:
    """最近一份 config_version 与当前**不同**的报告(即"上一版");无则 None。"""
    prior = [r for r in load_reports(reports_dir)
             if r.get("config_version") != current_version]
    return prior[-1] if prior else None


def compare(report: EvalReport, prior: dict | None) -> dict:
    """与上一版的指标差(new - prior);prior 为 None 时返回空。"""
    if not prior:
        return {}
    deltas: dict = {"prior_version": prior.get("config_version")}
    for key in ("precision", "recall", "f1", "accuracy"):
        if key in report.relevance and key in prior.get("relevance", {}):
            deltas[f"relevance.{key}"] = round(
                report.relevance[key] - prior["relevance"][key], 4
            )
    if "accuracy" in report.grading and "accuracy" in prior.get("grading", {}):
        deltas["grading.accuracy"] = round(
            report.grading["accuracy"] - prior["grading"]["accuracy"], 4
        )
    return deltas


def _fmt_delta(v: float) -> str:
    return f"+{v}" if v >= 0 else f"{v}"


def render_eval(report: EvalReport, prior: dict | None = None) -> str:
    """渲染可读回归报告(GBK 安全)。"""
    lines = [f"回归报告 · 配置版本 {report.config_version}"]
    if report.n_relevance:
        r = report.relevance
        lines.append(
            f"  相关性({report.n_relevance} 条):P={r['precision']} R={r['recall']} "
            f"F1={r['f1']} Acc={r['accuracy']}"
        )
    else:
        lines.append("  相关性:无 golden 样本。")
    if report.n_grading:
        g = report.grading
        lines.append(f"  分级({report.n_grading} 条):准确率={g['accuracy']}")
        if g.get("confusion"):
            top = sorted(g["confusion"].items(), key=lambda kv: -kv[1])[:5]
            cells = ", ".join(f"{k}×{v}" for k, v in top)
            lines.append(f"        混淆:{cells}")
    else:
        lines.append("  分级:无 golden 样本。")
    deltas = compare(report, prior)
    if deltas:
        parts = [f"{k}={_fmt_delta(v)}" for k, v in deltas.items()
                 if k != "prior_version"]
        lines.append(f"  对比上一版 {deltas['prior_version']}:" + "; ".join(parts))
    else:
        lines.append("  (无可对比的历史版本报告)")
    return "\n".join(lines)
