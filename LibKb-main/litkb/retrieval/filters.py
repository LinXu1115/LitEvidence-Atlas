"""结构化检索过滤器(§5 ⑧ "结构化过滤器:实体 / 证据等级 / 年份区间 / relevance_label /
章节类型",W18)。

``SearchFilters`` 是一个**领域无关**的纯结构(冻结 dataclass):它只描述"按哪些
结构化维度收窄候选集",不含任何领域词汇,也不触数据库——具体的 WHERE 子句由
``litkb.retrieval.search`` 据此构造,两路召回(FTS / 向量)共用同一套过滤,确保
"过滤器逐项生效"(W18 验收)与召回路径无关。

仅依赖 stdlib,可全量离线单测(架构文档 10.2)。
"""

from __future__ import annotations

from dataclasses import dataclass, fields

#: 默认可检索的文档状态:已完成结构感知切片(W11)及其后(提取 / 分级)的文档——
#: 即拥有细粒度 chunk + embedding 的"正式检索语料"。``in_scope`` 等更早状态的
#: chunk 尚为粗粒度且无向量,默认不纳入(可经 ``statuses`` 显式放开)。
DEFAULT_SEARCHABLE_STATUSES: tuple[str, ...] = ("chunked", "extracted", "graded")


@dataclass(frozen=True)
class SearchFilters:
    """混合检索的结构化过滤条件(全部可选;``None`` 表示该维度不过滤)。

    Attributes:
        year_from: 文档年份下界(含);与 ``year_to`` 组成闭区间。
        year_to: 文档年份上界(含)。
        relevance_label: 仅检索该相关性标签的文档(如 ``in_scope``)。
        evidence_tier: 仅检索该证据等级的文档(W16 落在 document.evidence_tier,如 ``T1``)。
        section_like: 章节路径子串(对 chunk.section_path 做大小写无关包含匹配,
            如 ``Results`` / ``方法``)。
        entity_id: 仅检索"其提取经聚合进入某 claim、而该 claim 的 subject/outcome 指向
            此实体"的 chunk(经 extraction→evidence_link→claim 链;§4 证据链)。
        statuses: 覆盖默认可检索状态集;``None`` 时用 :data:`DEFAULT_SEARCHABLE_STATUSES`。
    """

    year_from: int | None = None
    year_to: int | None = None
    relevance_label: str | None = None
    evidence_tier: str | None = None
    section_like: str | None = None
    entity_id: int | None = None
    statuses: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError(
                f"year_from({self.year_from})不得大于 year_to({self.year_to})"
            )
        if self.statuses is not None and len(self.statuses) == 0:
            raise ValueError("statuses 不得为空元组(传 None 表示用默认状态集)")

    def effective_statuses(self) -> tuple[str, ...]:
        """实际生效的可检索状态集(未指定时回退默认)。"""
        return self.statuses if self.statuses is not None else DEFAULT_SEARCHABLE_STATUSES

    def is_empty(self) -> bool:
        """除"可检索状态集"外是否没有任何收窄条件(纯状态约束不算过滤)。"""
        return all(
            getattr(self, f.name) is None
            for f in fields(self)
            if f.name != "statuses"
        )

    def describe(self) -> str:
        """人类可读的过滤摘要(供 CLI 输出);无过滤时返回提示串。"""
        parts: list[str] = []
        if self.year_from is not None or self.year_to is not None:
            lo = "*" if self.year_from is None else str(self.year_from)
            hi = "*" if self.year_to is None else str(self.year_to)
            parts.append(f"year∈[{lo},{hi}]")
        if self.relevance_label:
            parts.append(f"label={self.relevance_label}")
        if self.evidence_tier:
            parts.append(f"tier={self.evidence_tier}")
        if self.section_like:
            parts.append(f"section~{self.section_like!r}")
        if self.entity_id is not None:
            parts.append(f"entity#{self.entity_id}")
        if self.statuses is not None:
            parts.append("status∈{" + ",".join(self.statuses) + "}")
        return " · ".join(parts) if parts else "(无结构化过滤)"
