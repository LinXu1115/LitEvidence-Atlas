"""Streamlit 审核台(§5 ⑩ / §11 W22)。

在 W21 后端(litkb.review)之上做一个**分 tab 队列 + 原文 span 高亮 + 结构化字段编辑 +
一处完成裁决**的网页。一条审核全程不离开页面(W22 验收)。

启动:``pip install -e ".[ui]"`` 后 ``streamlit run litkb/review/app.py``
(或 ``litkb review ui``)。本模块**不被** litkb.review 顶层导入,故无 streamlit 环境
也不影响其余功能与测试。
"""

from __future__ import annotations

import streamlit as st

from litkb.config import DomainPackError, load_domain_pack
from litkb.models import get_engine, get_sessionmaker
from litkb.review.actions import record_review
from litkb.review.queue import (
    REVIEW_TARGET_TYPES,
    VERDICTS,
    build_queue,
    highlight_segments,
)

_REASON_LABEL = {
    "conflict": "方向冲突", "borderline": "边界相关性", "candidate": "候选实体",
    "low_confidence": "低置信提取", "sampled": "抽检样本",
}


def _highlight_html(text: str | None, span: str | None) -> str:
    parts: list[str] = []
    for seg, hit in highlight_segments(text, span):
        safe = seg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        parts.append(f"<mark>{safe}</mark>" if hit else safe)
    return "".join(parts)


@st.cache_resource
def _session_factory():
    return get_sessionmaker(get_engine())


def _render_item(session, item) -> None:
    reason = _REASON_LABEL.get(item.reason, item.reason)
    st.markdown(f"**[{item.target_type}#{item.target_id}]** · {reason}")
    st.write(item.summary)
    if item.source_span:
        st.caption("原文 span(高亮):")
        st.markdown(
            f"<div style='padding:6px;border:1px solid #ddd'>"
            f"{_highlight_html(item.context_text or item.source_span, item.source_span)}"
            f"</div>",
            unsafe_allow_html=True,
        )

    edited: dict = {}
    if item.payload:
        st.caption("结构化字段(可编辑 → edit):")
        for key, val in item.payload.items():
            edited[key] = st.text_input(
                key, value="" if val is None else str(val),
                key=f"f_{item.target_type}_{item.target_id}_{key}",
            )

    reviewer = st.text_input(
        "审核者", key=f"rv_{item.target_type}_{item.target_id}", value="cli"
    )
    note = st.text_input("备注", key=f"nt_{item.target_type}_{item.target_id}")

    cols = st.columns(len(VERDICTS))
    for col, verdict in zip(cols, VERDICTS, strict=True):
        if col.button(verdict, key=f"b_{item.target_type}_{item.target_id}_{verdict}"):
            payload = edited if verdict == "edit" else None
            try:
                record_review(
                    session, target_type=item.target_type, target_id=item.target_id,
                    verdict=verdict, reviewer=reviewer or None,
                    corrected_payload=payload, note=note or None,
                )
                session.commit()
                st.success(f"已记录 {verdict}({item.target_type}#{item.target_id})")
                st.rerun()
            except Exception as exc:  # noqa: BLE001  UI 层兜底展示
                session.rollback()
                st.error(f"失败:{exc}")
    st.divider()


def main() -> None:
    st.set_page_config(page_title="litkb 审核台", layout="wide")
    st.title("litkb 审核台")

    domain = st.sidebar.text_input("领域包", value="domains/example")
    include_sampled = st.sidebar.checkbox("纳入抽检样本", value=False)
    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        st.error(f"领域包校验失败:{exc}")
        return

    threshold = pack.pipeline.extraction.confidence_threshold
    sample_rate = pack.pipeline.review_sampling.extraction

    factory = _session_factory()
    with factory() as session:
        items = build_queue(
            session, confidence_threshold=threshold,
            include_sampled=include_sampled, sample_rate=sample_rate,
        )
        by_type: dict[str, list] = {t: [] for t in REVIEW_TARGET_TYPES}
        for it in items:
            by_type.setdefault(it.target_type, []).append(it)

        st.sidebar.metric("待审合计", len(items))
        tabs = st.tabs([f"{t}（{len(by_type.get(t, []))}）" for t in REVIEW_TARGET_TYPES])
        for tab, ttype in zip(tabs, REVIEW_TARGET_TYPES, strict=True):
            with tab:
                rows = by_type.get(ttype, [])
                if not rows:
                    st.info("该类型暂无待审项。")
                for it in rows:
                    _render_item(session, it)


if __name__ == "__main__":
    main()
