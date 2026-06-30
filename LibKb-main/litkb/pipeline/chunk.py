"""内容切片 Chunker + 向量化(§5 ④',W11)。

职责:消费 ``status='in_scope'`` 文档 → 把已清洗的章节文本做结构感知切片
(章节边界优先,过长章节按段落 + 滑窗 target/overlap)→ 批量计算 embedding →
写入 chunk 表(替换 W6/W7 的粗粒度章节 chunk)→ 状态流转 ``in_scope → chunked``。

结构感知(§5 ④'):
    - 章节 token 数 ≤ target → 整段成一片(保留原文,利于出处展示)
    - 过长章节 → 按段落贪心打包到 ≤ target;单段超长再按词滑窗(overlap 重叠)
    - 每片携带 section_path / order 元数据(检索召回后展示出处)

向量化(§5 ④' / §8):切片后统一批量 embedding 入库,记录 embedding_model
(换模型时可识别需重算的范围);向量维度由 EMBEDDING_DIM 落定,HNSW 索引见迁移 0003。

分层:
    - 纯函数 chunk_section_text / chunk_document:仅依赖 re,无数据库/网络,全量离线单测
    - chunk_run():编排切片 + 注入式 EmbeddingClient 批量嵌入 + 写库 + 状态流转

领域无关(§1):切片参数取自 ``pack.pipeline.chunking``;embedding client 由调用方注入
(CLI 用 OpenAICompatProvider;离线/集成用 MockEmbeddingProvider)。token 计数用空白分词
估算(与既有一致;精确 tokenizer 可后续替换)。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.llm import EmbeddingClient, EmbeddingRequest
from litkb.models.tables import Chunk, Document, PipelineRun
from litkb.pipeline.types import RunStats

# 段落分隔:清洗后(W8)段落以空行分隔
_PARA_SPLIT_RE = re.compile(r"\n\s*\n")
_WHITESPACE_KEEP = set("\t\n\r\x0c")


def _sanitize_db_text(text: str | None) -> str | None:
    """Remove PDF control bytes that PostgreSQL TEXT cannot store."""
    if text is None:
        return None
    clean: list[str] = []
    for ch in text:
        if ch == "\x00":
            continue
        if unicodedata.category(ch).startswith("C") and ch not in _WHITESPACE_KEEP:
            continue
        clean.append(ch)
    return "".join(clean)


@dataclass
class ChunkPiece:
    """一个切片(纯数据;order 为文档内全局序号)。"""

    section_path: str | None
    text: str
    token_count: int
    order: int


def count_tokens(text: str) -> int:
    """token 数估算:空白分词(与既有 token_count 一致;可后续换精确 tokenizer)。"""
    return len(text.split())


def _split_long_paragraph(tokens: list[str], target: int, overlap: int) -> list[list[str]]:
    """单个超长段落按词滑窗切分(窗口 target,步长 target−overlap)。"""
    step = max(1, target - overlap)
    windows: list[list[str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        windows.append(tokens[i : i + target])
        if i + target >= n:
            break
        i += step
    return windows


def chunk_section_text(text: str, *, target: int, overlap: int) -> list[str]:
    """把一个章节的文本切成 ≤target token 的片段(结构感知)。

    章节整体 ≤ target → 原样返回单片(保真);否则按段落贪心打包,跨片携带 overlap
    重叠;单段超长则词滑窗硬切。返回片段文本列表。
    """
    text = text.strip()
    if not text:
        return []
    if count_tokens(text) <= target:
        return [text]

    paragraphs = [p.strip() for p in _PARA_SPLIT_RE.split(text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    windows: list[list[str]] = []
    current: list[str] = []
    for para in paragraphs:
        ptoks = para.split()
        if len(ptoks) > target:
            if current:
                windows.append(current)
                current = []
            windows.extend(_split_long_paragraph(ptoks, target, overlap))
            continue
        if len(current) + len(ptoks) <= target:
            current.extend(ptoks)
        else:
            windows.append(current)
            seed = current[-overlap:] if overlap > 0 else []
            current = seed + ptoks
    if current:
        windows.append(current)

    return [" ".join(w) for w in windows if w]


def chunk_document(
    sections: Sequence[tuple[str | None, str]],
    *,
    target: int,
    overlap: int,
) -> list[ChunkPiece]:
    """把一篇文档的有序 (section_path, text) 切成带全局 order 的 ChunkPiece 列表。"""
    pieces: list[ChunkPiece] = []
    for section_path, text in sections:
        for piece_text in chunk_section_text(text, target=target, overlap=overlap):
            pieces.append(
                ChunkPiece(
                    section_path=section_path,
                    text=piece_text,
                    token_count=count_tokens(piece_text),
                    order=len(pieces),
                )
            )
    return pieces


def chunk_run(
    session: Session,
    *,
    pack: DomainPack,
    embedding_client: EmbeddingClient,
    doc_ids: Sequence[int] | None = None,
) -> RunStats:
    """切片 + 向量化一批 ``in_scope`` 文档:重切 → 批量嵌入 → 写库 → 状态流转。

    Args:
        session: 数据库会话(调用方负责 commit/rollback)。
        pack: 领域包;提供 pipeline.chunking(target/overlap)与 config_version。
        embedding_client: 注入的 EmbeddingClient(真实或 MockEmbeddingProvider)。
        doc_ids: 指定文档 ID 子集;为 ``None`` 时消费全部 ``status='in_scope'``。

    Returns:
        RunStats 计数:chunked(文档)/ chunks_written / chunks_removed /
        failed(嵌入失败的文档,保持 in_scope 可重跑,不阻塞整批,Tip 9)。
    """
    stats = RunStats(stage="chunk")
    stamp = config_version_stamp(pack)
    chunking = pack.pipeline.chunking
    target = chunking.target_tokens
    overlap = chunking.overlap_tokens

    run = PipelineRun(
        stage="chunk",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "strategy": chunking.strategy,
            "target_tokens": target,
            "overlap_tokens": overlap,
        },
    )
    session.add(run)

    query = select(Document).where(Document.status == "in_scope")
    if doc_ids is not None:
        query = query.where(Document.id.in_(doc_ids))
    query = query.order_by(Document.id)
    docs = session.scalars(query).all()

    for doc in docs:
        existing = session.scalars(
            select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.order)
        ).all()
        sections = [
            (_sanitize_db_text(c.section_path), _sanitize_db_text(c.text) or "")
            for c in existing
        ]
        pieces = chunk_document(sections, target=target, overlap=overlap)

        if not pieces:
            stats.bump("skipped")
            stats.errors.append(f"doc #{doc.id}: no text to chunk")
            continue

        # 批量嵌入(单文档失败隔离:保持 in_scope 可重跑,不阻塞整批)
        try:
            resp = embedding_client.embed(
                EmbeddingRequest(texts=[p.text for p in pieces])
            )
        except Exception as exc:  # noqa: BLE001
            stats.bump("failed")
            stats.errors.append(f"doc #{doc.id}: embedding failed: {exc}")
            continue

        # 替换粗粒度 chunk:先删旧(flush 让 UNIQUE(document_id, order) 腾位)再写新
        for chunk in existing:
            session.delete(chunk)
            stats.bump("chunks_removed")
        session.flush()

        for piece, vector in zip(pieces, resp.embeddings, strict=True):
            session.add(
                Chunk(
                    document_id=doc.id,
                    section_path=piece.section_path,
                    text=piece.text,
                    token_count=piece.token_count,
                    order=piece.order,
                    embedding=vector,
                    embedding_model=resp.model,
                )
            )
            stats.bump("chunks_written")

        doc.status = "chunked"
        doc.config_version = stamp
        stats.bump("chunked")

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
