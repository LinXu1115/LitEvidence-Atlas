"""审核抽样调度(§5 ⑩ / §11 W21:抽样调度)。

对\"自动通过\"项按 ``review_sampling`` 比率做**确定性分层抽检**:同一项每次运行得到相同的
抽中/不抽决定(便于断点续跑与复现);按置信度分桶,低置信桶抽检率更高(§5 ⑩\"低置信度多抽\")。
纯函数、仅 stdlib,全量离线可测;领域无关(只用置信度与比率,无领域词汇)。
"""

from __future__ import annotations

import hashlib

#: 置信度分桶阈值与相对 base_rate 的抽检率系数(低置信多抽、高置信少抽)。
_LOW_CONF = 0.5
_HIGH_CONF = 0.8
_LOW_FACTOR = 2.0
_MID_FACTOR = 1.0
_HIGH_FACTOR = 0.5


def effective_sample_rate(confidence: float | None, base_rate: float) -> float:
    """按置信度分桶缩放 ``base_rate``,夹在 [0, 1]。``confidence`` 为 None 视为低置信(多抽)。

    边界开关:``base_rate <= 0`` → 0(关闭抽检);``base_rate >= 1`` → 1(**全量抽检**,
    不再按分层系数缩减——100% 抽检率被分层降到 50% 反直觉,故直接全抽)。
    """
    if base_rate <= 0:
        return 0.0
    if base_rate >= 1.0:
        return 1.0
    if confidence is None or confidence < _LOW_CONF:
        factor = _LOW_FACTOR
    elif confidence < _HIGH_CONF:
        factor = _MID_FACTOR
    else:
        factor = _HIGH_FACTOR
    return max(0.0, min(1.0, base_rate * factor))


def _unit_hash(key: str) -> float:
    """把任意 key 稳定映射到 [0, 1)(确定性、跨进程一致)。"""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0x1_0000_0000  # 取高 32 位 → [0, 1)


def should_sample(key: str, rate: float) -> bool:
    """确定性抽样:``rate>=1`` 必中,``rate<=0`` 必不中,否则按 ``key`` 的稳定哈希判定。"""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    return _unit_hash(key) < rate
