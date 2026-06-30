"""术语挖掘(§6 B;§11 W23)。

从\"被人工改判为相关\"的文档文本里做关键词差分:统计词的文档频次(DF),剔除已在 glossary
的词与停用词,按 DF 排序取头部,作为 glossary 新词建议(含出现证据)。纯函数、仅 stdlib、
领域无关(英文词 + 中文 2+ 连续字;真实工程可换 TF-IDF/KeyBERT,接口不变)。
"""

from __future__ import annotations

import re
from collections import Counter

from litkb.feedback.types import Suggestion

#: 英文单词(含连字符)或中文 2+ 连续字;小写化在调用处完成。
_TOKEN_RE = re.compile(r"[a-z][a-z\-]{2,}|[\u4e00-\u9fff]{2,}")

#: 极少量通用停用词;领域停用词应放 domains/ 配置,核心不写死领域词。
_DEFAULT_STOPWORDS = frozenset(
    {"the", "and", "for", "with", "this", "that", "from", "are", "was",
     "were", "has", "have", "study", "studies", "paper", "based", "using"}
)


def tokenize(text: str | None) -> list[str]:
    """小写化后抽词(英文词 / 中文 2+ 字),返回出现顺序的 token 列表。"""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def mine_terms(
    positive_texts: list[str],
    existing_terms: set[str],
    *,
    stopwords: frozenset[str] = _DEFAULT_STOPWORDS,
    top_k: int = 10,
    min_df: int = 2,
    default_weight: float = 0.5,
    default_category: str = "candidate",
) -> list[Suggestion]:
    """对正例文档做 DF 差分,产出 glossary 新词建议(降序、去重、剔除已知词/停用词)。

    Args:
        positive_texts: 被改判为相关的文档文本(标题等)。
        existing_terms: 已在 glossary 的词(canonical + aliases,**调用方负责小写化**)。
        stopwords: 通用停用词。
        top_k / min_df: 取头部 top_k,且 DF 不低于 min_df。
        default_weight / default_category: 建议词的占位权重与类别(维护者批准前可改)。
    """
    known = {t.lower() for t in existing_terms} | set(stopwords)
    df: Counter[str] = Counter()
    for text in positive_texts:
        for tok in set(tokenize(text)):  # 每文档去重 → 文档频次
            if tok not in known:
                df[tok] += 1
    ranked = sorted(
        ((tok, n) for tok, n in df.items() if n >= min_df),
        key=lambda kv: (-kv[1], kv[0]),
    )[:top_k]
    out: list[Suggestion] = []
    for tok, n in ranked:
        out.append(
            Suggestion(
                kind="term_suggest",
                title=f"新增术语 “{tok}”(出现于 {n} 篇改判文档)",
                current="(不在 glossary)", proposed=tok,
                rationale=f"在 {n} 篇被改判为相关的文档中高频出现,疑为漏收的领域术语。",
                evidence={"document_frequency": n, "n_positive_docs": len(positive_texts)},
                payload={
                    "terms": [
                        {
                            "canonical": tok, "aliases": [],
                            "weight": default_weight, "category": default_category,
                        }
                    ]
                },
                appliable=True,
            )
        )
    return out
