"""litkb.eval —— Golden set 回归评估工具链(W25;§6 评估闭环)。

公开接口(纯,无 DB;``litkb eval run`` 据此离线跑回归):
    load_golden / dump_golden / GoldenRecord            golden 文件读写(JSONL)
    binary_prf / label_accuracy                          指标(P/R/F1;准确率+混淆)
    relevance_predictor / tier_predictor                 复用 score_text / scan_classifier_hints
    run_eval(records, *, config_version, predict_*)      注入预测器、纯
    evaluate(pack, golden_path) -> EvalReport            真实 pack 接线后跑回归
    save_report / load_reports / find_prior / compare / render_eval
                                                          报告落盘(按 config_version)+ 跨版本对比
    EvalReport

注:从人审导出 golden 的 ``collect_golden_from_reviews`` 在 ``litkb.eval.data``(需 DB),
不在本顶层引入,保证 ``import litkb.eval`` 与 ``eval run`` 不依赖数据库连接。
"""

from litkb.eval.golden import (
    GOLDEN_KINDS,
    RELEVANCE_LABELS,
    GoldenRecord,
    dump_golden,
    load_golden,
)
from litkb.eval.metrics import binary_prf, label_accuracy
from litkb.eval.predictors import relevance_predictor, tier_predictor
from litkb.eval.runner import (
    EvalReport,
    compare,
    evaluate,
    find_prior,
    load_reports,
    render_eval,
    run_eval,
    save_report,
)

__all__ = [
    "GOLDEN_KINDS",
    "RELEVANCE_LABELS",
    "EvalReport",
    "GoldenRecord",
    "binary_prf",
    "compare",
    "dump_golden",
    "evaluate",
    "find_prior",
    "label_accuracy",
    "load_golden",
    "load_reports",
    "relevance_predictor",
    "render_eval",
    "run_eval",
    "save_report",
    "tier_predictor",
]
