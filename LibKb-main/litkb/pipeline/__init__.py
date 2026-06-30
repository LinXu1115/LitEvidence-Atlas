"""litkb.pipeline —— collect/parse/clean/score/chunk/extract/normalize/grade 各阶段。

W5 起填充实现:collect(Collector,三级去重)。
W6:parse(ParserBackend + PyMuPDFBackend)。
统一返回类型 RunStats(§9)。
"""

from litkb.pipeline.types import RunStats

__all__ = ["RunStats"]
