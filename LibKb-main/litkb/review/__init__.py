"""litkb.review —— 统一审核队列 + 审核动作(W21);Streamlit 审核台见 app.py(W22)。

公开接口(后端,领域无关、可被 CLI 与 UI 复用):
    build_queue(session, *, target_types, confidence_threshold, include_sampled, sample_rate, limit)
        -> list[QueueItem]                 统一审核队列(派生视图、只读)
    QueueItem                              一条待审项(多态 target_type/target_id + 出处)
    record_review(session, *, target_type, target_id, verdict, ...) -> ReviewRecord
        写 review_record + 裁决性动作回写状态
    VERDICTS / RESOLVING_VERDICTS / REVIEW_TARGET_TYPES   审核动作与目标类型常量
    highlight_segments(text, span)         原文 span 高亮切片(纯函数,供 CLI/UI)
    effective_sample_rate / should_sample  确定性分层抽样(纯函数)

注:Streamlit 审核台在 ``litkb.review.app``,按需(``pip install -e ".[ui]"``)导入,
不在本包顶层引入,避免无 streamlit 环境下 import litkb.review 失败。
"""

from litkb.review.actions import record_review
from litkb.review.queue import (
    RESOLVING_VERDICTS,
    REVIEW_TARGET_TYPES,
    VERDICTS,
    QueueItem,
    build_queue,
    highlight_segments,
)
from litkb.review.sampling import effective_sample_rate, should_sample

__all__ = [
    "RESOLVING_VERDICTS",
    "REVIEW_TARGET_TYPES",
    "VERDICTS",
    "QueueItem",
    "build_queue",
    "effective_sample_rate",
    "highlight_segments",
    "record_review",
    "should_sample",
]
