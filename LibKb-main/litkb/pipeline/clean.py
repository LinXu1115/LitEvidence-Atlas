"""文本清洗 Cleaner(§5 ③,W8)。

职责:消费 ``status='parsed'`` 的文档 → 对其 chunk 文本做规则清洗 →
回写清洗后文本 → 语言检测 → 状态流转 ``parsed → cleaned`` / ``lang_mismatch``。

规则集(§5 ③):
    - 断字修复:``exam-\\nple`` → ``example``(仅小写跨行连字,避免误并 well-known)
    - 页眉/页脚剥离:跨块重复行检测(数字归一后比对,catch "Smith et al. 12")
    - 页码剥离:纯页码行(``12`` / ``Page 12`` / ``- 12 -`` / ``12 / 30``)
    - 参考文献区剥离:从 References/Bibliography/参考文献 标题起截断
    - 连续空白归一:多空格/多空行收敛
    - 语言检测:detect → 不在领域 ``language`` 列表 → 标记 ``lang_mismatch``

分层(§5 ③"清洗是纯函数"):
    - 纯函数层(dehyphenate / normalize_whitespace / find_repeated_lines /
      strip_* / clean_document):仅依赖 re + 可选 langdetect,无数据库/网络,全量离线单测
    - clean_run():编排写库 + 状态流转 + pipeline_run 快照(Tip 9:单文件失败不阻塞)

领域无关(§1):目标语言不在核心硬编码;``clean_document`` 收 ``target_languages``
参数,由 ``clean_run`` 从 ``pack.meta.language`` 注入。
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.models.tables import Chunk, Document, PipelineRun
from litkb.pipeline.types import RunStats

# 跨块重复行判定:某归一行出现的块数下限(取绝对值与比例的较小要求)
DEFAULT_REPEAT_MIN_BLOCKS = 3
DEFAULT_REPEAT_MIN_RATIO = 0.5

# 断字修复:行尾小写字母 + 连字符 + 换行(允许周围空白)+ 行首小写字母 → 直接拼接
_DEHYPHEN_RE = re.compile(r"(?<=[a-z])-[ \t]*\n[ \t]*(?=[a-z])")

# 纯页码行:可选 "Page/p." 前缀 + 数字,或 "- 12 -"、"12 / 30"、罗马数字页码
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:page|p\.?|第)?\s*\d{1,4}\s*(?:页|/\s*\d{1,4}|[-–—])?\s*$",
    re.IGNORECASE,
)
_ROMAN_PAGE_RE = re.compile(r"^\s*[ivxlcdm]{1,6}\s*$", re.IGNORECASE)

# 参考文献区标题行(领域无关的通用写法;可选前导编号)
_REF_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s+|[IVX]+\.?\s+)?"
    r"(references|bibliography|works\s+cited|literature\s+cited|参考文献|引用文献|文献)\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 清洗日志 / 结果(纯数据)
# ---------------------------------------------------------------------------


@dataclass
class CleanLog:
    """一次文档清洗的动作计数(写入 pipeline_run.stats / 供回归对比)。"""

    dehyphenations: int = 0
    repeated_lines_removed: int = 0
    page_numbers_removed: int = 0
    references_stripped: bool = False
    blocks_in: int = 0
    blocks_out: int = 0
    detected_language: str | None = None
    language_ok: bool = True

    def as_dict(self) -> dict:
        return {
            "dehyphenations": self.dehyphenations,
            "repeated_lines_removed": self.repeated_lines_removed,
            "page_numbers_removed": self.page_numbers_removed,
            "references_stripped": self.references_stripped,
            "blocks_in": self.blocks_in,
            "blocks_out": self.blocks_out,
            "detected_language": self.detected_language,
            "language_ok": self.language_ok,
        }


@dataclass
class CleanResult:
    """清洗产出:逐块清洗文本(与输入块一一对应,被整块剔除者为 None)+ 日志。"""

    blocks: list[str | None]
    log: CleanLog = field(default_factory=CleanLog)

    @property
    def full_text(self) -> str:
        return "\n".join(b for b in self.blocks if b)


# ---------------------------------------------------------------------------
# 纯函数:逐项清洗规则
# ---------------------------------------------------------------------------


def dehyphenate(text: str) -> tuple[str, int]:
    """断字修复:把跨行折断的小写单词拼回(``exam-\\nple`` → ``example``)。

    仅处理"小写-换行-小写",避免误并 ``well-known`` 这类合法连字复合词
    (其换行另一侧常为大写或本就不折断)。返回 ``(文本, 修复次数)``。
    """
    count = len(_DEHYPHEN_RE.findall(text))
    return _DEHYPHEN_RE.sub("", text), count


def _norm_line(line: str) -> str:
    """归一一行用于重复检测:去首尾空白 + 空白收敛 + 数字→``#``(吸收变动的页码)。"""
    s = re.sub(r"\s+", " ", line).strip()
    return re.sub(r"\d+", "#", s)


def find_repeated_lines(
    blocks: Sequence[str],
    *,
    min_blocks: int = DEFAULT_REPEAT_MIN_BLOCKS,
    min_ratio: float = DEFAULT_REPEAT_MIN_RATIO,
) -> set[str]:
    """找出跨块反复出现的归一行(运行页眉/页脚)。

    一行(归一后)出现的**块数**达到 ``min(min_blocks, ceil(min_ratio×总块数))``
    即判为页眉/页脚候选。短文档(块数 < min_blocks)用比例判据兜底。
    返回归一行集合(供 :func:`strip_repeated_lines` 比对)。
    """
    n = len(blocks)
    if n < 2:
        return set()
    threshold = min(min_blocks, max(2, round(min_ratio * n)))
    # 每个归一行在多少个不同块里出现过
    block_presence: Counter[str] = Counter()
    for block in blocks:
        seen_here = {
            _norm_line(ln) for ln in block.splitlines() if _norm_line(ln)
        }
        for norm in seen_here:
            block_presence[norm] += 1
    return {norm for norm, c in block_presence.items() if c >= threshold}


def strip_repeated_lines(text: str, repeated_norms: set[str]) -> tuple[str, int]:
    """删除归一形式命中 ``repeated_norms`` 的行(运行页眉/页脚)。"""
    if not repeated_norms:
        return text, 0
    kept: list[str] = []
    removed = 0
    for line in text.splitlines():
        if _norm_line(line) in repeated_norms and _norm_line(line):
            removed += 1
            continue
        kept.append(line)
    return "\n".join(kept), removed


def strip_page_numbers(text: str) -> tuple[str, int]:
    """删除"纯页码"行(``12`` / ``Page 12`` / ``- 12 -`` / ``12 / 30`` / 罗马数字)。"""
    kept: list[str] = []
    removed = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and (_PAGE_NUM_RE.match(stripped) or _ROMAN_PAGE_RE.match(stripped)):
            removed += 1
            continue
        kept.append(line)
    return "\n".join(kept), removed


def is_reference_heading(line: str) -> bool:
    """该行是否为参考文献区标题(References/Bibliography/参考文献/…)。"""
    return bool(_REF_HEADING_RE.match(line.strip()))


def strip_references_in_block(text: str) -> tuple[str, bool]:
    """若块内出现参考文献标题行,从该行起截断(返回标题前文本, True)。"""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if is_reference_heading(line):
            return "\n".join(lines[:i]).strip(), True
    return text, False


def normalize_whitespace(text: str) -> str:
    """连续空白归一:行内多空白→单空格、去行尾空白、3+ 空行→1 空行、去首尾。"""
    # 行内空白(不含换行)收敛为单空格 + 去行尾空白
    lines = [re.sub(r"[^\S\n]+", " ", ln).strip() for ln in text.splitlines()]
    text = "\n".join(lines)
    # 多空行收敛为单空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_language(text: str) -> str | None:
    """检测文本主要语言(langdetect);文本过短/无法判定 → ``None``。

    懒加载 langdetect 并固定随机种子以保证可复现(langdetect 默认非确定性)。
    """
    sample = text.strip()
    if len(sample) < 20:
        return None
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        return detect(sample)
    except Exception:  # noqa: BLE001 —— langdetect 对极短/纯符号文本会抛异常
        return None


def language_ok(detected: str | None, target_languages: Sequence[str]) -> bool:
    """检测语言是否落在领域接受的语言列表内(按 ``-`` 前主码比对,zh-cn↔zh)。"""
    if detected is None:
        return True  # 无法判定不算 mismatch,交由后续阶段/人审
    primary = detected.split("-", 1)[0].lower()
    targets = {t.split("-", 1)[0].lower() for t in target_languages}
    return primary in targets


# ---------------------------------------------------------------------------
# 纯函数:文档级编排(无数据库)
# ---------------------------------------------------------------------------


def clean_document(
    blocks: Sequence[str],
    *,
    target_languages: Sequence[str],
    repeat_min_blocks: int = DEFAULT_REPEAT_MIN_BLOCKS,
) -> CleanResult:
    """对一篇文档的有序文本块做全套清洗(纯函数)。

    顺序:断字修复 → 跨块重复行检测+剥离 → 页码剥离 → 参考文献区剥离
    → 空白归一 → 语言检测。参考文献标题所在块截断、其后块整体剔除
    (置为 ``None``,与输入块保持位置对应,便于编排层删除对应 chunk)。
    """
    log = CleanLog(blocks_in=len(blocks))

    # 1) 断字修复(逐块)
    dehyphed: list[str] = []
    for b in blocks:
        fixed, c = dehyphenate(b)
        log.dehyphenations += c
        dehyphed.append(fixed)

    # 2) 跨块重复行(页眉/页脚)
    repeated = find_repeated_lines(dehyphed, min_blocks=repeat_min_blocks)

    out: list[str | None] = []
    ref_started = False
    for b in dehyphed:
        if ref_started:
            out.append(None)  # 参考文献区之后的块整体剔除
            continue
        # 3) 页眉/页脚
        b, r = strip_repeated_lines(b, repeated)
        log.repeated_lines_removed += r
        # 4) 页码
        b, p = strip_page_numbers(b)
        log.page_numbers_removed += p
        # 5) 参考文献区
        b, ref_here = strip_references_in_block(b)
        if ref_here:
            log.references_stripped = True
            ref_started = True
        # 6) 空白归一
        b = normalize_whitespace(b)
        out.append(b if b else None)

    log.blocks_out = sum(1 for b in out if b)

    # 7) 语言检测(在清洗后的全文上)
    full = "\n".join(b for b in out if b)
    log.detected_language = detect_language(full)
    log.language_ok = language_ok(log.detected_language, target_languages)

    return CleanResult(blocks=out, log=log)


# ---------------------------------------------------------------------------
# 编排层(写库)
# ---------------------------------------------------------------------------


def clean_run(
    session: Session,
    *,
    pack: DomainPack,
    doc_ids: Sequence[int] | None = None,
    include_low_quality: bool = False,
) -> RunStats:
    """清洗一批 ``parsed`` 文档:逐文档清洗 chunk 文本 → 回写 → 状态流转。

    Args:
        session: 数据库会话(调用方负责 commit/rollback)。
        pack: 领域包;提供 config_version 戳与 ``meta.language``(目标语言)。
        doc_ids: 指定文档 ID 子集;为 ``None`` 时消费全部待清洗文档。
        include_low_quality: 默认 False —— 只消费 ``status='parsed'``,
            ``parse_low_quality`` 保持扣留(§12 tip①:低质量解析不自动下游)。
            置 True 时**额外**消费 ``parse_low_quality``;通常与 ``doc_ids`` 配合,
            由操作者人工检查后显式放行特定文档(把扣留态从"死胡同"变为"可恢复")。

    Returns:
        RunStats 计数:cleaned / lang_mismatch / skipped;
        以及 chunks_cleaned / chunks_removed / dehyphenations / 页眉脚/页码剥离汇总。
    """
    stats = RunStats(stage="clean")
    stamp = config_version_stamp(pack)
    target_languages = list(pack.meta.language)
    run = PipelineRun(
        stage="clean",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "target_languages": target_languages,
            "include_low_quality": include_low_quality,
        },
    )
    session.add(run)

    consume = ["parsed", "parse_low_quality"] if include_low_quality else ["parsed"]
    query = select(Document).where(Document.status.in_(consume))
    if doc_ids is not None:
        query = query.where(Document.id.in_(doc_ids))
    query = query.order_by(Document.id)
    docs = session.scalars(query).all()

    for doc in docs:
        chunks = session.scalars(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.order)
        ).all()
        if not chunks:
            # 无 chunk(如纯低质量被标记后仍走到这里):跳过,记录
            stats.bump("skipped")
            stats.errors.append(f"doc #{doc.id}: no chunks to clean")
            continue

        result = clean_document(
            [c.text for c in chunks], target_languages=target_languages
        )

        # 回写:逐块对应 chunk;清洗后为空(含参考文献区/页码块)→ 删除该 chunk
        for chunk, cleaned in zip(chunks, result.blocks, strict=True):
            if cleaned is None:
                session.delete(chunk)
                stats.bump("chunks_removed")
            else:
                chunk.text = cleaned
                chunk.token_count = len(cleaned.split())
                stats.bump("chunks_cleaned")

        # 状态流转:语言不符 → lang_mismatch(进人审/排除);否则 cleaned
        if not result.log.language_ok:
            doc.status = "lang_mismatch"
            stats.bump("lang_mismatch")
            stats.errors.append(
                f"doc #{doc.id}: detected language "
                f"{result.log.detected_language!r} not in {target_languages}"
            )
        else:
            doc.status = "cleaned"
            stats.bump("cleaned")

        # 汇总清洗动作计数
        stats.bump("dehyphenations", result.log.dehyphenations)
        stats.bump("repeated_lines_removed", result.log.repeated_lines_removed)
        stats.bump("page_numbers_removed", result.log.page_numbers_removed)
        if result.log.references_stripped:
            stats.bump("references_stripped")

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
