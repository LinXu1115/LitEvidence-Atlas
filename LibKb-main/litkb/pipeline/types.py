"""流水线各阶段统一返回类型(§9:run(...) -> RunStats)。

设计取舍:
- dataclass 而非 Pydantic——RunStats 是内部聚合结果,不跨进程校验输入;
- counts 用普通 dict,键由各阶段自定义(collect: imported/skipped_hash/…),
  RunStats 本身保持阶段无关;
- as_dict() 产出可直接写入 pipeline_run.stats(JSONB)的纯 JSON 结构。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RunStats:
    """一次阶段运行的统计快照。

    Attributes:
        stage: 阶段名(与 pipeline_run.stage 一致,如 "collect")。
        counts: 各类计数,键由阶段自定义。
        errors: 人类可读的错误/警告清单(单文件失败不阻塞整批,Tip 9)。
        run_id: 对应 pipeline_run.id(编排函数写库后回填;纯函数路径为 None)。
    """

    stage: str
    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    run_id: int | None = None

    def bump(self, key: str, n: int = 1) -> None:
        """计数 +n(键不存在时从 0 起)。"""
        self.counts[key] = self.counts.get(key, 0) + n

    def as_dict(self) -> dict:
        """可序列化为 JSONB 的纯结构(写入 pipeline_run.stats)。"""
        return {"stage": self.stage, "counts": dict(self.counts), "errors": list(self.errors)}

    def human_readable(self) -> str:
        """CLI 摘要行,如 ``imported +7 · skipped_hash +2``。"""
        if not self.counts:
            return "(无变更)"
        return " · ".join(f"{k} +{v}" for k, v in sorted(self.counts.items()))
