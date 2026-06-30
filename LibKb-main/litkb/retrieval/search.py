"""混合检索 Retrieval(切片级;§5 ⑧ / §8,W18)。

把一条查询同时打到两路召回,再用 RRF 融合成单一排序:

  1. **BM25 / 全文检索(Postgres FTS)**:``to_tsvector @@ plainto_tsquery``,按
     ``ts_rank`` 排序。起步用 Postgres FTS(§8:规模大再换 tantivy/ES)。
  2. **向量召回(pgvector)**:查询经注入的 EmbeddingClient 嵌入,按余弦距离
     ``embedding <=> :q`` 排序(走 W11 建的 HNSW 余弦索引 ix_chunk_embedding_hnsw)。

两路候选用 :func:`reciprocal_rank_fusion` 合并;结构化过滤器(年份/标签/证据等级/
章节/实体)由 :class:`SearchFilters` 描述、对**两路共用**(过滤逐项生效与召回路径无关)。
每条结果携带出处(document_id / 标题 / DOI / 年份 / section_path / 证据等级),满足
W18 验收"检索结果带出处"。

分层:
    - 纯函数(RRF、过滤结构)在 fusion.py / filters.py,全量离线单测;
    - 本模块的 search_chunks() 触库,经 integration 层(真 Postgres + pgvector)验证。

领域无关(§1):FTS 文本搜索配置默认 ``simple``(不做词干/停用词——那属领域知识;
CJK 语料后续可在 domains/ 运维层换 regconfig 或接分词器)。RRF 的 k、各路候选倍数
都是检索超参,非领域词汇。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import Select, func, or_, select, text
from sqlalchemy.orm import Session

from litkb.llm import EmbeddingClient, EmbeddingRequest
from litkb.models.tables import Chunk, Claim, Document, EvidenceLink, Extraction
from litkb.retrieval.filters import SearchFilters
from litkb.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion

#: 允许的 Postgres 文本搜索配置(regconfig)。它来自代码/配置而非用户查询;
#: 仍做白名单,杜绝把它当字面量拼进 SQL 时的注入风险(用户查询始终走绑定参数)。
_ALLOWED_REGCONFIGS = frozenset(
    {"simple", "english", "german", "french", "spanish", "italian",
     "portuguese", "dutch", "russian"}
)

#: 每路召回相对最终条数的候选倍数(给 RRF 足够的融合空间),与候选上限。
_DEFAULT_CANDIDATE_MULTIPLIER = 5
_MAX_CANDIDATES = 500

#: 结果片段(snippet)截断长度。
_SNIPPET_MAX = 280


@dataclass(frozen=True)
class SearchHit:
    """一条检索命中(携带出处,§5 ⑧)。

    Attributes:
        chunk_id: 命中的 chunk 主键。
        document_id: 来源文档(出处主键)。
        score: RRF 融合分(越大越相关)。
        fts_rank: 该 chunk 在 FTS 一路中的 1 基名次;未被该路召回为 ``None``。
        vector_rank: 该 chunk 在向量一路中的 1 基名次;未被该路召回为 ``None``。
        section_path: chunk 所属章节路径(如 "3.2 Results";出处定位)。
        snippet: chunk 文本片段(截断;供结果预览)。
        title / doi / year / relevance_label / evidence_tier: 来源文档元信息(出处)。
    """

    chunk_id: int
    document_id: int
    score: float
    fts_rank: int | None
    vector_rank: int | None
    section_path: str | None
    snippet: str
    title: str | None
    doi: str | None
    year: int | None
    relevance_label: str | None
    evidence_tier: str | None


def _validate_regconfig(regconfig: str) -> str:
    if regconfig not in _ALLOWED_REGCONFIGS:
        raise ValueError(
            f"不支持的文本搜索配置 regconfig={regconfig!r};"
            f"允许:{sorted(_ALLOWED_REGCONFIGS)}"
        )
    return regconfig


def _apply_filters(stmt: Select, filters: SearchFilters) -> Select:
    """对一个 ``select(Chunk.id, ...)`` 语句叠加结构化过滤(两路召回共用)。

    始终 join document 并约束到可检索状态集;其余维度按需追加。实体过滤经
    extraction→evidence_link→claim 链(§4 证据链),用子查询表达。
    """
    stmt = stmt.join(Document, Chunk.document_id == Document.id)
    stmt = stmt.where(Document.status.in_(filters.effective_statuses()))
    if filters.year_from is not None:
        stmt = stmt.where(Document.year >= filters.year_from)
    if filters.year_to is not None:
        stmt = stmt.where(Document.year <= filters.year_to)
    if filters.relevance_label is not None:
        stmt = stmt.where(Document.relevance_label == filters.relevance_label)
    if filters.evidence_tier is not None:
        stmt = stmt.where(Document.evidence_tier == filters.evidence_tier)
    if filters.section_like is not None:
        stmt = stmt.where(Chunk.section_path.ilike(f"%{filters.section_like}%"))
    if filters.entity_id is not None:
        entity_chunks = (
            select(Extraction.chunk_id)
            .join(EvidenceLink, EvidenceLink.extraction_id == Extraction.id)
            .join(Claim, Claim.id == EvidenceLink.claim_id)
            .where(
                or_(
                    Claim.subject_entity_id == filters.entity_id,
                    Claim.outcome_entity_id == filters.entity_id,
                )
            )
        )
        stmt = stmt.where(Chunk.id.in_(entity_chunks))
    return stmt


def _fts_candidate_ids(
    session: Session,
    query: str,
    *,
    filters: SearchFilters,
    limit: int,
    regconfig: str,
) -> list[int]:
    """FTS 一路:按 ts_rank 降序返回 chunk id(已应用过滤)。"""
    regcfg = text(f"'{regconfig}'::regconfig")  # regconfig 已白名单校验
    tsv = func.to_tsvector(regcfg, Chunk.text)
    tsq = func.plainto_tsquery(regcfg, query)  # 用户查询作为绑定参数
    rank = func.ts_rank(tsv, tsq).label("rank")
    stmt = select(Chunk.id, rank).where(tsv.op("@@")(tsq))
    stmt = _apply_filters(stmt, filters).order_by(rank.desc(), Chunk.id).limit(limit)
    return [row[0] for row in session.execute(stmt).all()]


def _vector_candidate_ids(
    session: Session,
    query_vector: Sequence[float],
    *,
    filters: SearchFilters,
    limit: int,
) -> list[int]:
    """向量一路:按余弦距离升序返回 chunk id(已应用过滤;走 HNSW 索引)。"""
    distance = Chunk.embedding.cosine_distance(query_vector)
    stmt = select(Chunk.id).where(Chunk.embedding.isnot(None))
    stmt = _apply_filters(stmt, filters).order_by(distance, Chunk.id).limit(limit)
    return list(session.scalars(stmt).all())


def _snippet(body: str) -> str:
    body = " ".join((body or "").split())
    return body if len(body) <= _SNIPPET_MAX else body[: _SNIPPET_MAX - 1].rstrip() + "…"


def search_chunks(
    session: Session,
    *,
    query: str,
    embedding_client: EmbeddingClient | None = None,
    filters: SearchFilters | None = None,
    limit: int = 10,
    use_fts: bool = True,
    use_vector: bool = True,
    rrf_k: int = DEFAULT_RRF_K,
    candidate_multiplier: int = _DEFAULT_CANDIDATE_MULTIPLIER,
    regconfig: str = "simple",
) -> list[SearchHit]:
    """切片级混合检索:FTS + 向量两路召回 → RRF 融合 → 带出处的命中列表。

    Args:
        session: 数据库会话(只读;不写库)。
        query: 查询文本。空串/纯空白 → FTS 一路跳过(向量一路仍可用)。
        embedding_client: 向量一路所需的注入式 EmbeddingClient(真实或 Mock)。
            ``use_vector=True`` 时必须提供。
        filters: 结构化过滤器;``None`` 等价于空过滤(仅约束可检索状态集)。
        limit: 返回的最终命中条数。
        use_fts: 是否启用 FTS 一路。
        use_vector: 是否启用向量一路(需 embedding_client)。
        rrf_k: RRF 平滑常数(见 fusion.py)。
        candidate_multiplier: 每路召回候选数 = ``limit × 此值``(上限 _MAX_CANDIDATES)。
        regconfig: Postgres 文本搜索配置(白名单内;默认领域中立的 ``simple``)。

    Returns:
        按 RRF 分降序的 :class:`SearchHit` 列表(≤ limit);两路均无召回 → 空列表。

    Raises:
        ValueError: ``use_vector=True`` 但未提供 embedding_client;或 regconfig 非法。
    """
    if filters is None:
        filters = SearchFilters()
    if limit <= 0:
        return []
    _validate_regconfig(regconfig)

    want_fts = use_fts and bool(query and query.strip())
    want_vector = use_vector
    if want_vector and embedding_client is None:
        raise ValueError("use_vector=True 需要提供 embedding_client(或显式 use_vector=False)")

    n_candidates = min(max(limit * candidate_multiplier, limit), _MAX_CANDIDATES)

    ranked_lists: list[list[int]] = []
    fts_ids: list[int] = []
    vector_ids: list[int] = []

    if want_fts:
        fts_ids = _fts_candidate_ids(
            session, query, filters=filters, limit=n_candidates, regconfig=regconfig
        )
        if fts_ids:
            ranked_lists.append(fts_ids)

    if want_vector:
        resp = embedding_client.embed(EmbeddingRequest(texts=[query]))
        vector_ids = _vector_candidate_ids(
            session, resp.embeddings[0], filters=filters, limit=n_candidates
        )
        if vector_ids:
            ranked_lists.append(vector_ids)

    if not ranked_lists:
        return []

    fts_rank = {cid: i + 1 for i, cid in enumerate(fts_ids)}
    vector_rank = {cid: i + 1 for i, cid in enumerate(vector_ids)}

    fused = reciprocal_rank_fusion(ranked_lists, k=rrf_k)[:limit]
    top_ids = [cid for cid, _ in fused]

    rows = session.execute(
        select(Chunk, Document)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.id.in_(top_ids))
    ).all()
    by_id = {chunk.id: (chunk, doc) for chunk, doc in rows}

    hits: list[SearchHit] = []
    for cid, score in fused:
        pair = by_id.get(cid)
        if pair is None:  # 理论上不会发生(top_ids 来自本库);稳妥跳过
            continue
        chunk, doc = pair
        hits.append(
            SearchHit(
                chunk_id=chunk.id,
                document_id=doc.id,
                score=score,
                fts_rank=fts_rank.get(cid),
                vector_rank=vector_rank.get(cid),
                section_path=chunk.section_path,
                snippet=_snippet(chunk.text),
                title=doc.title,
                doi=doc.doi,
                year=doc.year,
                relevance_label=doc.relevance_label,
                evidence_tier=doc.evidence_tier,
            )
        )
    return hits
