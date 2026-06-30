"""Domain Pack 校验错误类型。

设计目标(架构文档 W2 验收点):故意写坏配置能得到**指明文件/字段的人话错误**。
因此错误不逐个抛出,而是全部收集为 :class:`ConfigIssue` 后用
:class:`DomainPackError` 一次性聚合抛出——用户一次修完所有问题,不挤牙膏。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConfigIssue:
    """单条配置问题,定位到文件与字段。

    Attributes:
        file:    相对包根的文件路径,如 ``"glossary.yaml"``、``"schemas/claim.schema.json"``。
        locator: 文件内的字段路径,如 ``"terms[2].weight"``;文件级问题(缺失/语法错)用 ``"<文件>"``。
        message: 人话描述:期望什么、实际是什么、怎么修。
    """

    file: str
    locator: str
    message: str

    def __str__(self) -> str:  # noqa: D105
        return f"{self.file} :: {self.locator} :: {self.message}"


class DomainPackError(Exception):
    """Domain Pack 加载失败,携带全部问题清单。"""

    def __init__(self, pack_root: str, issues: list[ConfigIssue]):
        self.pack_root = pack_root
        self.issues = issues
        lines = "\n".join(f"  - {i}" for i in issues)
        super().__init__(
            f"领域包 {pack_root!r} 校验失败,共 {len(issues)} 个问题:\n{lines}"
        )
