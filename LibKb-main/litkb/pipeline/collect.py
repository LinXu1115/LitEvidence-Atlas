"""文献收集 Collector(§5 ①,W5)。

职责:扫描目录中的 PDF → 提取最小元数据(不调 LLM,纯 I/O)→ 三级去重 →
写 document 表(状态 ``collected``)→ 原始文件按 file_hash 寻址落盘(D14)。

三级去重(§5 ① 原文):
    1. file_hash 完全相同 → 跳过;
    2. DOI 相同 → 合并元数据(只回填既有行的空字段,不建新行,不覆盖已有值);
    3. 归一化标题相似度 > threshold(默认 0.95)→ 入库但标记
       ``status='dup_suspect'`` + ``dup_of_id`` 指向匹配文档(D13),进人审。

分层:decide() 是纯函数(决策与 I/O 解耦,离线测试直接打决策矩阵);
collect_run() 编排 I/O + 写库 + pipeline_run 快照(Tip 9:单文件失败不阻塞整批)。
"""

from __future__ import annotations

import hashlib
import re
import shutil
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import fitz  # pymupdf
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.models.tables import Document, PipelineRun
from litkb.pipeline.types import RunStats

# DOI 正则(Crossref 推荐式;扫描 PDF 前 2 页文本)
_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", re.IGNORECASE)
# DOI 末尾常见标点噪音(句号/逗号/右括号等,来自正文断句)
_DOI_TRAILING = ".,;)]}>\"'"

DEFAULT_TITLE_THRESHOLD = 0.95


# ---------------------------------------------------------------------------
# 纯函数层
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """流式 SHA-256(分块读,1 GB PDF 也不爆内存)。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_title(title: str) -> str:
    """标题归一化:NFKC → 去音调 → 小写 → 去标点 → 压缩空白。

    第 3 级模糊匹配的输入;归一化后完全相同的标题相似度即 1.0。
    """
    s = unicodedata.normalize("NFKC", title)
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def title_similarity(a: str, b: str) -> float:
    """两个 *已归一化* 标题的相似度,0–1。

    取 Indel ratio 与 Jaro-Winkler 的较大值(W5.1):
    纯 Indel ratio 对"仅差一个词尾"的标题(单复数等,§11 W5 验收场景)
    会落在阈值之下(如 Therapy/Therapies ≈ 0.949 < 0.95);
    Jaro-Winkler 对共同前缀加权,能稳定捕获词尾变体,
    而完全不相关标题仍远低于阈值(实测 ≈ 0.60)。
    """
    if not a or not b:
        return 0.0
    return max(fuzz.ratio(a, b) / 100.0, JaroWinkler.normalized_similarity(a, b))


@dataclass(frozen=True)
class PdfMeta:
    """从单个 PDF 提取的最小元数据(W5 不调 LLM/GROBID,只取现成信息)。"""

    path: Path
    file_hash: str
    title: str | None = None
    doi: str | None = None
    year: int | None = None


def _clean_doi(raw: str) -> str:
    return raw.rstrip(_DOI_TRAILING).lower()


def extract_pdf_metadata(path: Path, *, file_hash: str | None = None) -> PdfMeta:
    """打开 PDF,取元数据标题/年份 + 正则扫前 2 页找 DOI。

    标题来源优先级:PDF metadata 的 title 字段;为空则留 None
    (真正的标题抽取属 W6 Parser 职责,W5 不越界)。
    """
    fh = file_hash or file_sha256(path)
    title: str | None = None
    doi: str | None = None
    year: int | None = None
    with fitz.open(path) as pdf:
        meta = pdf.metadata or {}
        raw_title = (meta.get("title") or "").strip()
        if raw_title:
            title = raw_title
        # 年份:creationDate 形如 "D:20240115..."
        created = meta.get("creationDate") or ""
        m = re.search(r"D:(\d{4})", created)
        if m:
            year = int(m.group(1))
        for page_no in range(min(2, pdf.page_count)):
            m = _DOI_RE.search(pdf[page_no].get_text())
            if m:
                doi = _clean_doi(m.group(0))
                break
    return PdfMeta(path=path, file_hash=fh, title=title, doi=doi, year=year)


@dataclass
class ExistingIndex:
    """库内既有文档的去重索引(一次性加载,避免逐文件查库)。

    新导入的文件在同一批次内也会增量登记进来——
    同批两份相同文件同样要被第 1/2/3 级拦截。
    """

    hashes: set[str] = field(default_factory=set)
    doi_to_id: dict[str, int] = field(default_factory=dict)
    # 归一化标题 → document.id(空标题不登记)
    title_to_id: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_session(cls, session: Session) -> ExistingIndex:
        index = cls()
        rows = session.execute(
            select(Document.id, Document.file_hash, Document.doi, Document.title)
        )
        for doc_id, file_hash, doi, title in rows:
            index.register(doc_id, file_hash, doi, title)
        return index

    def register(
        self, doc_id: int, file_hash: str, doi: str | None, title: str | None
    ) -> None:
        self.hashes.add(file_hash)
        if doi:
            self.doi_to_id.setdefault(doi.lower(), doc_id)
        if title:
            norm = normalize_title(title)
            if norm:
                self.title_to_id.setdefault(norm, doc_id)

    def best_title_match(self, norm_title: str) -> tuple[int, float] | None:
        """与库内归一化标题的最佳匹配 (document_id, 相似度);库空或无标题返回 None。"""
        if not norm_title or not self.title_to_id:
            return None
        best_id, best_score = -1, 0.0
        for known, doc_id in self.title_to_id.items():
            score = title_similarity(norm_title, known)
            if score > best_score:
                best_id, best_score = doc_id, score
        return (best_id, best_score) if best_id != -1 else None


@dataclass(frozen=True)
class Decision:
    """三级去重决策结果(纯数据,不含任何 I/O)。

    action:
        new          → 建新行,status='collected'
        skip_hash    → 第 1 级:hash 已存在,完全跳过
        merge_doi    → 第 2 级:DOI 已存在,回填既有行空字段(target_id)
        dup_suspect  → 第 3 级:标题相似度 > 阈值,建新行但标记疑似(target_id + score)
    """

    action: Literal["new", "skip_hash", "merge_doi", "dup_suspect"]
    target_id: int | None = None
    score: float | None = None


def decide(
    meta: PdfMeta, index: ExistingIndex, *, threshold: float = DEFAULT_TITLE_THRESHOLD
) -> Decision:
    """三级去重决策(纯函数;级别有先后,命中即返回)。"""
    if meta.file_hash in index.hashes:  # 第 1 级
        return Decision("skip_hash")
    if meta.doi and meta.doi.lower() in index.doi_to_id:  # 第 2 级
        return Decision("merge_doi", target_id=index.doi_to_id[meta.doi.lower()])
    if meta.title:  # 第 3 级
        match = index.best_title_match(normalize_title(meta.title))
        if match is not None and match[1] > threshold:
            return Decision("dup_suspect", target_id=match[0], score=match[1])
    return Decision("new")


# ---------------------------------------------------------------------------
# I/O 层
# ---------------------------------------------------------------------------


def iter_pdfs(directory: Path, *, recursive: bool = True) -> list[Path]:
    """目录中的 PDF 清单(排序保证决策可复现:同批文件先到先入)。"""
    pattern = "**/*.pdf" if recursive else "*.pdf"
    return sorted(p for p in directory.glob(pattern) if p.is_file())


def store_file(path: Path, file_hash: str, data_dir: Path, *, copy: bool = True) -> Path:
    """原始文件内容寻址落盘(D14):<data_dir>/store/<hash[:2]>/<hash>.pdf。

    幂等:目标已存在则不重复拷贝。copy=False 时只返回源文件绝对路径
    (--no-copy:data/raw/ 本身即稳定库的场景)。
    """
    if not copy:
        return path.resolve()
    dest = data_dir / "store" / file_hash[:2] / f"{file_hash}.pdf"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    return dest


def _merge_metadata(existing: Document, meta: PdfMeta) -> list[str]:
    """第 2 级合并:仅回填既有行的空字段,不覆盖已有值;返回回填的字段名。"""
    filled: list[str] = []
    if existing.title is None and meta.title:
        existing.title = meta.title
        filled.append("title")
    if existing.year is None and meta.year is not None:
        existing.year = meta.year
        filled.append("year")
    return filled


def collect_run(
    session: Session,
    directory: Path,
    *,
    pack: DomainPack,
    data_dir: Path,
    copy: bool = True,
    recursive: bool = True,
    threshold: float = DEFAULT_TITLE_THRESHOLD,
) -> RunStats:
    """收集一个目录:扫描 → 去重 → 入库 → 落盘 → 写 pipeline_run 快照。

    调用方负责 commit/rollback(与 seed_demo 同约定);本函数只 add + flush。
    单文件失败计入 errors,不阻塞整批(Tip 9)。
    """
    stats = RunStats(stage="collect")
    stamp = config_version_stamp(pack)
    run = PipelineRun(
        stage="collect",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "directory": str(directory),
            "copy": copy,
            "recursive": recursive,
            "title_threshold": threshold,
        },
    )
    session.add(run)

    index = ExistingIndex.from_session(session)
    for pdf_path in iter_pdfs(directory, recursive=recursive):
        try:
            file_hash = file_sha256(pdf_path)
            decision = decide(
                PdfMeta(path=pdf_path, file_hash=file_hash), index, threshold=threshold
            )
            if decision.action == "skip_hash":  # 第 1 级:免开 PDF,hash 即可裁决
                stats.bump("skipped_hash")
                continue

            meta = extract_pdf_metadata(pdf_path, file_hash=file_hash)
            decision = decide(meta, index, threshold=threshold)

            if decision.action == "merge_doi":
                existing = session.get(Document, decision.target_id)
                filled = _merge_metadata(existing, meta)
                stats.bump("merged_doi")
                if filled:
                    stats.bump("merged_fields", len(filled))
                # 新文件不入 store:库里那行已指向先到的文件
                continue

            stored = store_file(pdf_path, file_hash, data_dir, copy=copy)
            doc = Document(
                doi=meta.doi,
                title=meta.title,
                year=meta.year,
                source=str(pdf_path),
                file_hash=file_hash,
                file_path=str(stored),
                status="dup_suspect" if decision.action == "dup_suspect" else "collected",
                dup_of_id=decision.target_id,
                config_version=stamp,
            )
            session.add(doc)
            session.flush()  # 取 id,登记进同批索引
            index.register(doc.id, file_hash, meta.doi, meta.title)
            stats.bump("dup_suspect" if decision.action == "dup_suspect" else "imported")
        except Exception as exc:  # noqa: BLE001 — 单文件失败不阻塞整批(Tip 9)
            stats.bump("failed")
            stats.errors.append(f"{pdf_path}: {exc}")

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
