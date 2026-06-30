"""Reciprocal Rank Fusion(RRF;§5 ⑧ / §8 "RRF 合并",W18)。

把多个**已排序**的候选列表(本窗口为 BM25/FTS 一路 + 向量一路)融合成一个排序:

    score(item) = Σ_over_lists  1 / (k + rank_in_list)

其中 ``rank_in_list`` 为 item 在该列表中的 1 基名次(最相关 = 1)。RRF 只用名次、
不依赖各路打分的量纲(FTS 的 ts_rank 与向量余弦相似度不可直接相加),因此天然
适合异构召回融合;``k`` 是平滑常数,经典默认 60(越大越弱化高位优势)。

纯函数、仅依赖 stdlib:无数据库 / 无网络,全量离线单测(架构文档 10.2)。
领域无关(§1):不含任何领域词汇,item 是不透明标识(本窗口为 chunk.id)。
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)

#: RRF 平滑常数的经典默认(Cormack et al., 2009)。
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[T]],
    *,
    k: int = DEFAULT_RRF_K,
) -> list[tuple[T, float]]:
    """融合多个已排序候选列表,返回 ``(item, score)`` 按分数降序的列表。

    Args:
        ranked_lists: 若干已排序序列;每个序列按相关性从高到低排列(下标 0 最相关)。
            空序列、空列表都安全(贡献为 0)。
        k: RRF 平滑常数(必须 > 0);越大,高位名次的相对优势越平缓。

    Returns:
        ``[(item, fused_score), ...]``,按 ``fused_score`` 降序。分数并列时按
        **首次出现次序**(扫描列表顺序 + 列表内位置)升序,保证确定可复现。

    取舍:
        - 同一列表内若某 item 重复出现,只计其**首次**(最高)名次,避免单路自我加权;
        - 跨列表出现则各路名次贡献求和(融合的意义所在)。
    """
    if k <= 0:
        raise ValueError(f"RRF k 必须为正整数,实际为 {k}")

    scores: dict[T, float] = {}
    first_seen: dict[T, int] = {}
    order = 0

    for ranked in ranked_lists:
        seen_in_list: set[T] = set()
        for position, item in enumerate(ranked):
            if item in seen_in_list:
                continue  # 同列表内重复只计首次名次
            seen_in_list.add(item)
            rank = position + 1  # 1 基名次
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1

    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))
