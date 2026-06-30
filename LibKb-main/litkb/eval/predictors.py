"""离线预测器(§11 W25)——复用既有**纯函数**核心,保持口径与生产一致。

relevance:`pipeline.score.score_text` 规则粗筛分数 ≥ pass_threshold → in_scope;
grading:`pipeline.grade.scan_classifier_hints` 线索计数取 argmax 作为规则初判 tier
(并列时取更高/更靠前的等级;无命中 → None,记为 unscored)。领域无关:阈值/术语/线索全来自 pack。

注:这是对**规则层**的回归(生产 grading 终判走 LLM);评估规则层在配置变更后是否退化,
正是 golden 回归的价值。返回的预测器是闭包,逐条吃 GoldenRecord。
"""

from __future__ import annotations

from collections.abc import Callable

from litkb.eval.golden import GoldenRecord


def relevance_predictor(pack) -> Callable[[GoldenRecord], str]:
    """返回 ``rec -> 'in_scope'|'out_of_scope'``,复用 score_text + pack 阈值。"""
    from litkb.pipeline.score import score_text

    threshold = pack.scoring.stages.rule_stage.pass_threshold
    terms = pack.glossary.terms
    negatives = pack.glossary.negative_terms

    def predict(rec: GoldenRecord) -> str:
        result = score_text(
            title=rec.title, abstract=rec.abstract, body=rec.body,
            terms=terms, negative_terms=negatives,
        )
        return "in_scope" if result.score >= threshold else "out_of_scope"

    return predict


def tier_predictor(pack) -> Callable[[GoldenRecord], str | None]:
    """返回 ``rec -> tier_id|None``,复用 scan_classifier_hints 取 argmax。"""
    from litkb.pipeline.grade import scan_classifier_hints

    hints = pack.evidence_tiers.classifier_hints
    order = [t.id for t in pack.evidence_tiers.tiers]

    def predict(rec: GoldenRecord) -> str | None:
        text = rec.method_summary or rec.body
        counts = scan_classifier_hints(text, hints)
        if not counts:
            return None
        # 命中多者优先;并列取 order 中更靠前(更高)的等级
        return max(counts, key=lambda tid: (counts[tid], -order.index(tid)))

    return predict
