"""litkb.retrieval —— 混合检索(W18)+ 声明级检索 / RAG(W19)。

公开接口:
    切片级混合检索(W18,§5 ⑧):
      search_chunks(session, *, query, embedding_client, filters, limit, ...) -> list[SearchHit]
      SearchHit          检索命中(携带出处:document_id / 标题 / section_path / 证据等级)
      SearchFilters      结构化过滤器(年份区间 / relevance_label / 证据等级 / 章节 / 实体)
      reciprocal_rank_fusion / DEFAULT_RRF_K   RRF 融合(纯函数)
      DEFAULT_SEARCHABLE_STATUSES              默认可检索的文档状态集
    声明级检索 / RAG(W19,§11):
      search_claims(session, *, query/entity_id/direction/tier/conflicted/limit) -> list[ClaimHit]
      ClaimHit / ClaimEvidence   带证据链(出处)的聚合声明
      answer_question(session, *, question, llm_client, embedding_client, ...) -> AnswerResult
      AnswerResult / NO_EVIDENCE_ANSWER   带强制引用与拒答的问答合成结果
"""

from litkb.retrieval.answer import (
    NO_EVIDENCE_ANSWER,
    AnswerResult,
    answer_question,
)
from litkb.retrieval.claims import ClaimEvidence, ClaimHit, search_claims
from litkb.retrieval.filters import DEFAULT_SEARCHABLE_STATUSES, SearchFilters
from litkb.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from litkb.retrieval.search import SearchHit, search_chunks

__all__ = [
    "DEFAULT_RRF_K",
    "DEFAULT_SEARCHABLE_STATUSES",
    "NO_EVIDENCE_ANSWER",
    "AnswerResult",
    "ClaimEvidence",
    "ClaimHit",
    "SearchFilters",
    "SearchHit",
    "answer_question",
    "reciprocal_rank_fusion",
    "search_chunks",
    "search_claims",
]
