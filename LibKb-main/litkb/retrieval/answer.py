"""声明级问答 / RAG 合成(§5 ⑧ / §11 W19:问答合成强制引用、无证据不作答)。

在 W18 切片级混合检索之上做\"带出处的合成\":

  1. 用 :func:`litkb.retrieval.search.search_chunks` 召回与问题相关的 chunk(出处齐全);
  2. **无召回 → 直接拒答**(:data:`NO_EVIDENCE_ANSWER`),不调用 LLM(\"无证据不作答\");
  3. 把候选编号成带出处的证据块,要求 LLM **只依据证据作答、逐句用 [n] 标注引用**;
  4. 解析答案中的引用编号,核对是否越界(幻觉引用),并把每个被引编号映射回其原始
     :class:`~litkb.retrieval.search.SearchHit`,使\"答案每条论断可点回原文\"(W19 验收)。

合成提示词是**领域中立的核心内置**(只含通用 RAG 指令:据证据作答、强制引用、证据
不足则明说),不含任何领域词汇——领域知识已在被注入的证据数据里,故无需也不放进
domains/。纯函数(证据编号 / 引用解析 / 越界校验 / 拒答常量)可全量离线单测;
``answer_question`` 触库 + 调 LLM,经 integration 层(Mock 注入)验证。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from litkb.llm import LLMClient, LLMRequest
from litkb.retrieval.filters import SearchFilters
from litkb.retrieval.fusion import DEFAULT_RRF_K
from litkb.retrieval.search import SearchHit, search_chunks

#: 检索无任何证据时的固定拒答(领域中立)。
NO_EVIDENCE_ANSWER = "知识库中没有检索到支撑该问题的证据,无法作答。"

#: 合成指令(领域中立;不含领域词汇)。证据块与问题在 render 时拼接其后。
_ANSWER_INSTRUCTIONS = (
    "你是一个严谨的文献问答助手。只能依据下面提供的【证据】回答问题,"
    "不得使用证据之外的知识,也不得臆测。\n"
    "要求:\n"
    "1. 每一句论断后必须用方括号标注其依据的证据编号,如 [1] 或 [1, 3];\n"
    "2. 只能引用下面列出的证据编号,不得编造编号;\n"
    "3. 若证据不足以回答,直接说明证据不足,不要强行作答。\n"
)

#: 匹配形如 [1]、[1,2]、[ 1, 3 ] 的引用标记。
_CITATION_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")


def _snippet_for_prompt(hit: SearchHit) -> str:
    bits: list[str] = [f"文档#{hit.document_id}"]
    if hit.year is not None:
        bits.append(str(hit.year))
    if hit.section_path:
        bits.append(hit.section_path)
    if hit.title:
        bits.append(hit.title)
    head = " · ".join(bits)
    return f"{head}\n   {hit.snippet}"


def build_evidence_block(hits: list[SearchHit]) -> tuple[str, dict[int, SearchHit]]:
    """把召回命中编号成带出处的证据块,返回 ``(证据文本, {编号: 命中})``。

    编号从 1 开始、与传入顺序一致(即检索相关性序),供 LLM 引用与事后回溯共用。
    """
    index: dict[int, SearchHit] = {}
    lines: list[str] = []
    for i, hit in enumerate(hits, start=1):
        index[i] = hit
        lines.append(f"[{i}] {_snippet_for_prompt(hit)}")
    return "\n\n".join(lines), index


def render_answer_prompt(question: str, evidence_block: str) -> str:
    """拼出完整合成提示词(领域中立)。"""
    return (
        f"{_ANSWER_INSTRUCTIONS}\n"
        f"【证据】\n{evidence_block}\n\n"
        f"【问题】\n{question}\n\n"
        f"【回答】\n"
    )


def parse_citations(text: str) -> list[int]:
    """解析答案中出现的引用编号(按首次出现顺序去重)。"""
    seen: list[int] = []
    for group in _CITATION_RE.findall(text):
        for token in group.split(","):
            token = token.strip()
            if not token:
                continue
            n = int(token)
            if n not in seen:
                seen.append(n)
    return seen


def invalid_citations(text: str, n_evidence: int) -> list[int]:
    """答案里引用了但**超出** 1..n_evidence 范围的编号(幻觉引用),升序去重。"""
    return sorted({n for n in parse_citations(text) if n < 1 or n > n_evidence})


@dataclass(frozen=True)
class AnswerResult:
    """一次问答合成的结果(带出处与引用核对)。

    Attributes:
        question: 原始问题。
        answer: 合成答案(拒答时为 :data:`NO_EVIDENCE_ANSWER`)。
        refused: 是否因无证据而拒答(True 时未调用 LLM)。
        n_evidence: 实际检索到并投喂的证据条数。
        cited: 答案中被有效引用的 ``(编号, SearchHit)``,即可点回原文的出处。
        invalid_citations: 答案中越界(幻觉)的引用编号。
    """

    question: str
    answer: str
    refused: bool
    n_evidence: int
    cited: tuple[tuple[int, SearchHit], ...] = field(default_factory=tuple)
    invalid_citations: tuple[int, ...] = field(default_factory=tuple)


def answer_question(
    session: Session,
    *,
    question: str,
    llm_client: LLMClient,
    embedding_client=None,
    filters: SearchFilters | None = None,
    limit: int = 8,
    use_fts: bool = True,
    use_vector: bool = True,
    rrf_k: int = DEFAULT_RRF_K,
    regconfig: str = "simple",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> AnswerResult:
    """带出处的问答合成:检索证据 → (无证据则拒答) → LLM 合成 → 引用回溯校验。

    Args:
        session: 数据库会话(只读)。
        question: 用户问题(空/纯空白 → ValueError)。
        llm_client: 合成用 LLMClient(真实或 Mock);必填。
        embedding_client: 向量召回所需(``use_vector=True`` 时必填,透传 search_chunks)。
        filters / limit / use_fts / use_vector / rrf_k / regconfig: 透传给 search_chunks
            的检索参数(limit 为投喂证据上限)。
        temperature / max_tokens: 合成 LLM 参数。

    Returns:
        :class:`AnswerResult`。检索为空 → ``refused=True`` 且不调用 LLM。

    Raises:
        ValueError: question 为空;或 ``use_vector=True`` 但缺 embedding_client
            (后者由 search_chunks 抛出)。
    """
    if not question or not question.strip():
        raise ValueError("question 不能为空")
    if llm_client is None:
        raise ValueError("answer_question 需要提供 llm_client")

    hits = search_chunks(
        session,
        query=question,
        embedding_client=embedding_client,
        filters=filters,
        limit=limit,
        use_fts=use_fts,
        use_vector=use_vector,
        rrf_k=rrf_k,
        regconfig=regconfig,
    )
    if not hits:  # 无证据不作答
        return AnswerResult(
            question=question, answer=NO_EVIDENCE_ANSWER, refused=True, n_evidence=0
        )

    block, index = build_evidence_block(hits)
    prompt = render_answer_prompt(question, block)
    resp = llm_client.complete(
        LLMRequest(
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
    )
    answer = resp.content

    cited = tuple(
        (n, index[n]) for n in parse_citations(answer) if 1 <= n <= len(hits)
    )
    invalid = tuple(invalid_citations(answer, len(hits)))
    return AnswerResult(
        question=question,
        answer=answer,
        refused=False,
        n_evidence=len(hits),
        cited=cited,
        invalid_citations=invalid,
    )
