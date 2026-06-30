"""Golden set 文件格式与读写(§6 评估闭环;§11 W25)。

Golden set 是人工精标的回归基准,**文件化**存放于 ``tests/golden/``(§9 目录;数据模型无
golden 列,故不改表)。每条记录是一行 JSON(JSONL):relevance 类带文本 + 金标 in_scope/
out_of_scope;grading 类带方法摘要 + 金标 tier id。纯函数(json + pathlib),领域无关。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

GOLDEN_KINDS = ("relevance", "grading")
RELEVANCE_LABELS = ("in_scope", "out_of_scope")


@dataclass(frozen=True)
class GoldenRecord:
    """一条 golden 样本。

    relevance:用 title/abstract/body 喂规则评分,金标 gold ∈ in_scope/out_of_scope。
    grading:用 method_summary(空则退回 body)扫 classifier_hints,金标 gold = tier id。
    """

    id: str
    kind: str
    gold: str
    title: str = ""
    abstract: str = ""
    body: str = ""
    method_summary: str = ""


def load_golden(path: str | Path) -> list[GoldenRecord]:
    """读取 JSONL golden 文件;跳过空行,校验 kind/gold。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 某行 JSON 非法、kind 不在 GOLDEN_KINDS、或缺 gold。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"golden 文件不存在:{p}")
    records: list[GoldenRecord] = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {lineno} 行不是合法 JSON:{exc}") from exc
        kind = obj.get("kind")
        if kind not in GOLDEN_KINDS:
            raise ValueError(f"第 {lineno} 行 kind={kind!r} 非法(应 ∈ {GOLDEN_KINDS})")
        if not obj.get("gold"):
            raise ValueError(f"第 {lineno} 行缺 gold 金标")
        records.append(
            GoldenRecord(
                id=str(obj.get("id", lineno)), kind=kind, gold=obj["gold"],
                title=obj.get("title", ""), abstract=obj.get("abstract", ""),
                body=obj.get("body", ""), method_summary=obj.get("method_summary", ""),
            )
        )
    return records


def dump_golden(records: list[GoldenRecord], path: str | Path) -> Path:
    """把 golden 记录写成 JSONL(留出集导出用)。返回路径。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return p
