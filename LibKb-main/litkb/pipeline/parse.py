"""PDF 解析框架 + PyMuPDF / GROBID 后端(§5 ②,W6+W7)。

职责:消费 ``status='collected'`` 的文档 → PDF 全文提取 → 页码映射 →
章节检测 → 解析质量打分 → chunk 表写入 → 状态流转
``collected → parsed`` / ``parse_low_quality`` / ``parse_failed``。

可插拔后端(§5 ② 设计):
    ``ParserBackend`` 抽象接口。``PyMuPDFBackend``(W6,快但无结构);
    ``GROBIDBackend``(W7,TEI 章节树 + 页码映射 + 参考文献)。``parse_run``
    默认按降级链 ``[GROBIDBackend(), PyMuPDFBackend()]`` 尝试:GROBID 失败或
    低质量 → PyMuPDF 兜底(``_select_parse_result`` 取质量最高者)。

分层:
    - ParseResult / Section / PageSpan / parse_quality_score / parse_tei 纯数据 + 纯函数
    - ParserBackend.parse() 含文件 I/O 或 HTTP,但不碰数据库
    - _select_parse_result() 纯降级选择(可离线测试)
    - parse_run() 编排写库 + 标题回填 + pipeline_run 快照(Tip 9:单文件失败不阻塞整批)
"""

from __future__ import annotations

import abc
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import fitz  # pymupdf
from sqlalchemy import select
from sqlalchemy.orm import Session

from litkb.config import DomainPack, config_version_stamp
from litkb.models.tables import Chunk, Document, PipelineRun
from litkb.pipeline.types import RunStats

# 默认质量阈值:低于此值标记 parse_low_quality
DEFAULT_QUALITY_THRESHOLD = 0.35

# 控制字符(C0/C1)中保留的空白
_WHITESPACE_KEEP = set("\t\n\r\x0c")

# 常见章节标题模式(§5 ②:结构感知;PyMuPDF 只做启发式检测,GROBID 更准)
_HEADING_RE = re.compile(
    r"^(\d+(?:\.\d+)*)\s+(.+)",  # "1.2 Results" / "3 Discussion"
    re.MULTILINE,
)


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


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageSpan:
    """一段文本在 PDF 中的起止页(0-indexed)。"""

    start: int
    end: int  # inclusive


@dataclass(frozen=True)
class Section:
    """一个章节(或伪章节——整页/全文块)。

    Attributes:
        heading: 章节标题,如 ``"3.2 Results"``。无标题时为 ``None``。
        text: 正文(已含标题行;清洗留给 W8)。
        page_span: 该章节覆盖的页码范围。
        order: 在文档内的序号(0-based)。
    """

    heading: str | None
    text: str
    page_span: PageSpan
    order: int


@dataclass(frozen=True)
class ParseResult:
    """一次解析的完整产出(与后端无关的统一格式)。

    Attributes:
        sections: 章节列表(有序)。
        full_text: 全文拼接(各页间以换行分隔)。
        page_texts: 按页号(0-indexed)的原始文本列表(供页码映射)。
        page_count: PDF 总页数。
        quality: 解析质量分(0–1)。
        backend: 产出该结果的后端名,如 ``"pymupdf"``、``"grobid"``。
        warnings: 解析过程中的非致命警告。
        title: 后端解析出的文献标题(GROBID 从 TEI header 提取);无则 ``None``。
            ``parse_run`` 用它回填 ``document.title``(仅当原值为空,HANDOFF W6 TODO)。
        references: 参考文献条目的可读字符串列表(GROBID 从 ``listBibl`` 提取)。
            W7 仅在解析产出中携带,**不落库**(引文网络持久化留待后续窗口;
            §5 ② "参考文献列表……可选")。PyMuPDF 后端无此能力,留空。
    """

    sections: list[Section]
    full_text: str
    page_texts: list[str]
    page_count: int
    quality: float
    backend: str
    warnings: list[str] = field(default_factory=list)
    title: str | None = None
    references: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 质量评分(纯函数)
# ---------------------------------------------------------------------------


def _garbled_ratio(text: str) -> float:
    """估算乱码率:Unicode 控制字符(保留空白除外)+ 替换符 占比。

    乱码率高 → 扫描版 PDF / 加密 PDF / 损坏文件。
    """
    if not text:
        return 0.0
    bad = 0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("C") and ch not in _WHITESPACE_KEEP:
            bad += 1
        elif ch == "\ufffd":  # Unicode replacement character
            bad += 1
    return bad / len(text)


def _printable_density(text: str) -> float:
    """可打印字符(字母/数字/标点)密度;极低说明几乎没提取到文字。"""
    if not text:
        return 0.0
    printable = sum(1 for ch in text if unicodedata.category(ch)[0] in "LNPS")
    return printable / len(text)


def parse_quality_score(page_texts: list[str], page_count: int) -> float:
    """综合解析质量分(0–1);§5 ② "解析质量打分(文本提取率、乱码率)"。

    成分:
        - 有文本的页比例(extraction_ratio)
        - 全文可打印字符密度(printable_density)
        - 1 − 乱码率(garble_penalty)
    三者加权平均,权重可调;当前简单等权。
    """
    if page_count == 0:
        return 0.0
    non_empty = sum(1 for t in page_texts if t.strip())
    extraction_ratio = non_empty / page_count
    full = "\n".join(page_texts)
    density = _printable_density(full)
    garble = 1.0 - _garbled_ratio(full)
    return round((extraction_ratio + density + garble) / 3.0, 4)


# ---------------------------------------------------------------------------
# ParserBackend 接口(§5 ②:可插拔后端)
# ---------------------------------------------------------------------------


class ParserBackend(abc.ABC):
    """解析后端的统一接口。

    每个后端实现 ``parse(path)`` → ``ParseResult``。
    ``parse_run`` 编排函数会按降级链依次尝试(W7:GROBID → PyMuPDF)。
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """后端标识符(写入 ParseResult.backend)。"""

    @abc.abstractmethod
    def parse(self, path: Path) -> ParseResult:
        """解析一个 PDF 文件;失败抛异常。"""


# ---------------------------------------------------------------------------
# PyMuPDF 后端(W6)
# ---------------------------------------------------------------------------


def _detect_sections(page_texts: list[str]) -> list[Section]:
    """启发式章节检测:按数字编号标题行分割。

    这只是 PyMuPDF 后端的简易实现(§5 ②:"快但无结构");
    GROBID 后端(W7)使用 TEI XML 的真正章节树。

    如果全文找不到任何编号标题,则将每页作为一个伪章节返回。
    """
    # 先收集全部 (page_idx, heading_text, char_offset_in_page)
    headings: list[tuple[int, str, int]] = []
    for page_idx, page_text in enumerate(page_texts):
        for m in _HEADING_RE.finditer(page_text):
            # 启发式:标题行长度合理(≤120 字符),不是段落内的编号引用
            line_start = page_text.rfind("\n", 0, m.start()) + 1
            line_end = page_text.find("\n", m.end())
            if line_end == -1:
                line_end = len(page_text)
            line = page_text[line_start:line_end].strip()
            if len(line) <= 120:
                headings.append((page_idx, line, m.start()))

    if not headings:
        # 无结构:每页一个伪章节
        sections = []
        for i, txt in enumerate(page_texts):
            if txt.strip():
                sections.append(Section(
                    heading=None, text=txt, page_span=PageSpan(i, i), order=len(sections),
                ))
        return sections

    # 按 (page_idx, offset) 排序
    headings.sort(key=lambda h: (h[0], h[2]))

    sections: list[Section] = []
    # 标题之前的前言
    first_page, _, first_offset = headings[0]
    preamble_pages = page_texts[:first_page]
    if first_offset > 0:
        preamble_pages.append(page_texts[first_page][:first_offset])
    preamble = "\n".join(preamble_pages).strip()
    if preamble:
        sections.append(Section(
            heading=None, text=preamble,
            page_span=PageSpan(0, max(0, first_page - 1) if first_offset == 0 else first_page),
            order=0,
        ))

    # 逐对标题之间的文本
    for idx, (page_idx, heading, _char_off) in enumerate(headings):
        if idx + 1 < len(headings):
            next_page, _, next_off = headings[idx + 1]
            # 收集从当前标题行到下一标题行之前的全部文本
            parts = []
            for p in range(page_idx, next_page + 1):
                txt = page_texts[p]
                if p == page_idx:
                    # 从标题行开始
                    start = txt.find(heading)
                    if start >= 0:
                        txt = txt[start:]
                if p == next_page and p != page_idx:
                    # 截止到下一标题行
                    end = txt.find(headings[idx + 1][1])
                    if end >= 0:
                        txt = txt[:end]
                elif p == next_page and p == page_idx:
                    end = txt.find(headings[idx + 1][1], len(heading))
                    if end >= 0:
                        txt = txt[:end]
                parts.append(txt)
            body = "\n".join(parts).strip()
            end_page = next_page if next_off > 0 else max(page_idx, next_page - 1)
        else:
            # 最后一个标题到文档末尾
            parts = []
            for p in range(page_idx, len(page_texts)):
                txt = page_texts[p]
                if p == page_idx:
                    start = txt.find(heading)
                    if start >= 0:
                        txt = txt[start:]
                parts.append(txt)
            body = "\n".join(parts).strip()
            end_page = len(page_texts) - 1

        if body:
            sections.append(Section(
                heading=heading, text=body,
                page_span=PageSpan(page_idx, end_page),
                order=len(sections),
            ))

    return sections


class PyMuPDFBackend(ParserBackend):
    """PyMuPDF(fitz) 后端:快速全文提取 + 启发式章节检测。

    §5 ② 定位:"快但无结构" —— 不依赖 GROBID 即可产出全文文本与基础切片;
    章节检测只做启发式(编号标题),不保证准确;W7 GROBID 后端提供真正的章节树。
    """

    @property
    def name(self) -> str:
        return "pymupdf"

    def parse(self, path: Path) -> ParseResult:
        warnings: list[str] = []
        with fitz.open(path) as pdf:
            page_count = pdf.page_count
            page_texts: list[str] = []
            for page_no in range(page_count):
                page = pdf[page_no]
                text = page.get_text("text")
                page_texts.append(text)

        if page_count == 0:
            return ParseResult(
                sections=[], full_text="", page_texts=[], page_count=0,
                quality=0.0, backend=self.name, warnings=["PDF has 0 pages"],
            )

        full_text = "\n".join(page_texts)

        if not full_text.strip():
            warnings.append("PDF produced no extractable text (likely scanned/image-only)")

        quality = parse_quality_score(page_texts, page_count)
        sections = _detect_sections(page_texts)

        return ParseResult(
            sections=sections,
            full_text=full_text,
            page_texts=page_texts,
            page_count=page_count,
            quality=quality,
            backend=self.name,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# GROBID 后端(W7):TEI XML 解析(章节树 / 页码映射 / 参考文献)
# ---------------------------------------------------------------------------

# TEI 命名空间(GROBID 输出固定使用)
_TEI_NS = "http://www.tei-c.org/ns/1.0"
_TEI = f"{{{_TEI_NS}}}"

# GROBID full-text 端点(§5 ②:首选 GROBID)
_GROBID_FULLTEXT_PATH = "/api/processFulltextDocument"


def _tei_text(el) -> str:
    """收集一个 TEI 元素下的全部文本(itertext),归一连续空白。"""
    return re.sub(r"[ \t]+", " ", " ".join(el.itertext())).strip()


def _coords_pages(el) -> list[int]:
    """从元素自身及后代的 ``coords`` 属性收集出现过的页号(0-indexed)。

    GROBID ``coords`` 形如 ``"page,x,y,w,h"``,多框以 ``;`` 分隔,page 为 1-indexed。
    解析失败的片段静默跳过(coords 是可选增强,不应让整体解析崩溃)。
    """
    pages: list[int] = []
    targets = [el, *el.iter()]
    seen = set()
    for node in targets:
        if id(node) in seen:
            continue
        seen.add(id(node))
        coords = node.get("coords")
        if not coords:
            continue
        for box in coords.split(";"):
            head = box.split(",", 1)[0].strip()
            if head.isdigit():
                pages.append(int(head) - 1)  # → 0-indexed,与 PyMuPDF 一致
    return pages


def _format_biblstruct(bibl) -> str:
    """把一个 ``biblStruct`` 压成可读单行引文:``Surname (Year). Title``。

    只取最稳的字段(姓、年份、标题),缺失的部分跳过;目的是给人审/引文网络
    一个可辨识的字符串,而非严格的 BibTeX(BibTeX 导出留待 W20)。
    """
    surnames = [
        _tei_text(s) for s in bibl.iter(f"{_TEI}surname") if _tei_text(s)
    ]
    titles = [
        _tei_text(t)
        for t in bibl.iter(f"{_TEI}title")
        if _tei_text(t)
    ]
    year = ""
    for date in bibl.iter(f"{_TEI}date"):
        year = date.get("when", "") or _tei_text(date)
        if year:
            break
    author = surnames[0] if surnames else ""
    if author and len(surnames) > 1:
        author += " et al."
    title = titles[0] if titles else ""
    parts = []
    if author:
        parts.append(author)
    if year:
        parts.append(f"({year})")
    head = " ".join(parts)
    if title:
        return f"{head}. {title}".strip(". ").strip() if head else title
    return head


def _div_heading(div) -> str | None:
    """从 ``div`` 的直接 ``head`` 子元素组装标题(含编号 ``@n``)。"""
    head = div.find(f"{_TEI}head")
    if head is None:
        return None
    label = _tei_text(head)
    if not label:
        return None
    n = (head.get("n") or "").strip()
    if n:
        return f"{n} {label}"
    return label


def _iter_body_divs(body):
    """深度优先遍历 body 下的 ``div``,产出 ``(div, parent_path)``。

    GROBID 既可能输出扁平 div,也可能嵌套(如 ``2`` Methods 下挂 ``2.1``)。
    递归保证子章节也被收录,parent_path 用于拼接 section_path 形成层级。
    """
    def walk(parent, parent_path: str | None):
        for div in parent.findall(f"{_TEI}div"):
            heading = _div_heading(div)
            if heading and parent_path:
                path = f"{parent_path} > {heading}"
            else:
                path = heading or parent_path
            yield div, heading, path
            yield from walk(div, path)

    yield from walk(body, None)


def parse_tei(tei: bytes | str, *, backend: str = "grobid") -> ParseResult:
    """把 GROBID TEI XML 解析为与后端无关的 ``ParseResult``(纯函数)。

    抽取:header 标题、body 章节树(含编号与嵌套)、``coords`` 页码映射、
    ``listBibl`` 参考文献;质量分复用 :func:`parse_quality_score`。

    设计为纯函数(仅依赖 lxml):无网络 / 无数据库,故可在会话内离线测试,
    与 ``GROBIDBackend`` 的 HTTP 传输层解耦。

    Args:
        tei: GROBID 返回的 TEI XML(bytes 或 str)。
        backend: 写入 ``ParseResult.backend`` 的标识(默认 ``"grobid"``)。

    Raises:
        lxml.etree.XMLSyntaxError: TEI 非法 XML(由调用方决定是否降级)。
    """
    from lxml import etree

    warnings: list[str] = []
    data = tei.encode("utf-8") if isinstance(tei, str) else tei
    root = etree.fromstring(data)

    # --- 标题(header)---
    title: str | None = None
    title_el = root.find(
        f"{_TEI}teiHeader/{_TEI}fileDesc/{_TEI}titleStmt/{_TEI}title"
    )
    if title_el is not None:
        title = _tei_text(title_el) or None

    # --- 章节树(body)---
    body = root.find(f"{_TEI}text/{_TEI}body")
    sections: list[Section] = []
    max_page = -1
    # 页号 → 该页累积文本(用于质量打分的逐页提取率)
    page_buckets: dict[int, list[str]] = {}

    if body is not None:
        for div, _heading, section_path in _iter_body_divs(body):
            # 章节正文 = 该 div 自身文本,但不含子 div(子 div 单独成节)
            parts: list[str] = []
            for child in div:
                if child.tag == f"{_TEI}div":
                    continue
                txt = _tei_text(child)
                if txt:
                    parts.append(txt)
            text = "\n".join(parts).strip()
            if not text:
                continue

            pages = _coords_pages(div)
            if pages:
                start, end = min(pages), max(pages)
                max_page = max(max_page, end)
                for p in pages:
                    page_buckets.setdefault(p, []).append(text)
            else:
                start = end = 0
                page_buckets.setdefault(0, []).append(text)

            sections.append(
                Section(
                    heading=section_path,
                    text=text,
                    page_span=PageSpan(start, end),
                    order=len(sections),
                )
            )

    if not sections:
        warnings.append("GROBID TEI produced no body sections")

    # --- 页码映射 / 页数 ---
    if max_page >= 0:
        page_count = max_page + 1
        page_texts = ["\n".join(page_buckets.get(p, [])) for p in range(page_count)]
    else:
        # 无 coords:退化为单页,质量打分仍可在全文上工作
        full = "\n".join(s.text for s in sections)
        page_texts = [full] if full else []
        page_count = 1 if full else 0
        if sections:
            warnings.append("GROBID TEI lacked coords; page mapping degraded to single page")

    full_text = "\n".join(s.text for s in sections)

    # --- 参考文献(只取 listBibl 内的 biblStruct,排除 header 的 sourceDesc)---
    references: list[str] = []
    for list_bibl in root.iter(f"{_TEI}listBibl"):
        for bibl in list_bibl.iter(f"{_TEI}biblStruct"):
            formatted = _format_biblstruct(bibl)
            if formatted:
                references.append(formatted)

    quality = parse_quality_score(page_texts, page_count)

    return ParseResult(
        sections=sections,
        full_text=full_text,
        page_texts=page_texts,
        page_count=page_count,
        quality=quality,
        backend=backend,
        warnings=warnings,
        title=title,
        references=references,
    )


class GROBIDBackend(ParserBackend):
    """GROBID 后端:PDF → TEI XML → 结构化解析(§5 ②"首选 GROBID")。

    传输层用已声明依赖 ``httpx``(W4 已引入,无新增依赖);TEI 解析委托给纯函数
    :func:`parse_tei`。任何 HTTP / 状态码 / 空响应错误都抛异常,交由 ``parse_run``
    的降级链兜底到 PyMuPDF(§5 ②"GROBID 失败 → PyMuPDF 兜底")。
    """

    def __init__(self, base_url: str | None = None, *, timeout: float = 60.0) -> None:
        # base_url 缺省时延迟到首次 parse 再读 settings(避免导入期触发配置加载)
        self._base_url = base_url
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "grobid"

    def _resolve_base_url(self) -> str:
        if self._base_url is not None:
            return self._base_url
        from litkb.settings import get_settings

        return get_settings().grobid_url

    def parse(self, path: Path) -> ParseResult:
        import httpx  # 延迟导入:parse_tei 离线测试无需 httpx

        url = self._resolve_base_url().rstrip("/") + _GROBID_FULLTEXT_PATH
        with open(path, "rb") as fh:
            files = {"input": (path.name, fh, "application/pdf")}
            data = {
                "teiCoordinates": "true",      # 启用 coords → 页码映射
                "segmentSentences": "true",    # 句级 <s>,coords 更细
                "consolidateHeader": "0",      # 不外呼 consolidation 服务
            }
            try:
                resp = httpx.post(url, files=files, data=data, timeout=self._timeout)
            except httpx.HTTPError as exc:
                raise RuntimeError(f"GROBID request failed: {exc}") from exc

        if resp.status_code != 200:
            raise RuntimeError(
                f"GROBID returned HTTP {resp.status_code} for {path.name}"
            )
        if not resp.content or not resp.content.strip():
            raise RuntimeError(f"GROBID returned empty body for {path.name}")

        try:
            return parse_tei(resp.content, backend=self.name)
        except Exception as exc:  # XMLSyntaxError 等 → 视为后端失败,触发降级
            raise RuntimeError(f"GROBID TEI parse failed for {path.name}: {exc}") from exc


# ---------------------------------------------------------------------------
# 降级链选择(纯函数:可离线测试,不碰数据库)
# ---------------------------------------------------------------------------


def _select_parse_result(
    path: Path,
    backends: Sequence[ParserBackend],
    quality_threshold: float,
) -> tuple[ParseResult | None, list[str]]:
    """按顺序尝试各后端,返回 ``(最佳结果, 错误列表)``。

    降级语义(§5 ②"GROBID 失败 → PyMuPDF 兜底"的具体化):
      - 后端抛异常 → 记录错误,尝试下一个;
      - 后端成功 → 与当前最佳按 quality 取高者;
      - 一旦某结果 quality ≥ 阈值即"足够好",提前停止(不浪费后续后端调用);
      - 全部失败 → 返回 ``(None, errors)``,调用方据此标记 ``parse_failed``。

    纯函数:不写库、不持有 session,故可在会话内用假后端离线验证降级行为。
    """
    best: ParseResult | None = None
    errors: list[str] = []
    for backend in backends:
        try:
            result = backend.parse(path)
        except Exception as exc:  # noqa: BLE001 —— 单后端失败不应中断降级链
            errors.append(f"backend {backend.name} failed: {exc}")
            continue
        if best is None or result.quality > best.quality:
            best = result
        if result.quality >= quality_threshold:
            break
    return best, errors


# ---------------------------------------------------------------------------
# 编排层(写库)
# ---------------------------------------------------------------------------


def _sections_to_chunks(
    doc: Document,
    sections: Sequence[Section],
) -> list[Chunk]:
    """将解析出的章节转换为 Chunk ORM 实例(不 flush;调用方处理)。

    §5 ④':chunk 携带 section_path / page_range 等元数据。
    W6 不做 embedding(W11 落定维度后);token_count 用简易空白分词估算。
    """
    chunks: list[Chunk] = []
    for section in sections:
        text = (_sanitize_db_text(section.text) or "").strip()
        if not text:
            continue
        section_path = _sanitize_db_text(section.heading)
        if section_path is not None:
            section_path = section_path.strip() or None
        # 简易 token 估算(英文空白分词;中文按字符;粗略即可,W11 会用 tokenizer)
        token_est = len(text.split())
        chunk = Chunk(
            document=doc,
            section_path=section_path,
            text=text,
            token_count=token_est,
            order=section.order,
            # embedding / embedding_model = None (W11)
        )
        chunks.append(chunk)
    return chunks


def parse_run(
    session: Session,
    *,
    pack: DomainPack,
    backends: Sequence[ParserBackend] | None = None,
    quality_threshold: float = DEFAULT_QUALITY_THRESHOLD,
    doc_ids: Sequence[int] | None = None,
) -> RunStats:
    """解析一批文档:PDF → 全文 → 切片入 chunk 表 → 状态流转。

    Args:
        session: 数据库会话(调用方负责 commit/rollback)。
        pack: 领域包(提供 config_version 戳)。
        backends: 降级链;默认 ``[GROBIDBackend(), PyMuPDFBackend()]``
            (§5 ②:GROBID 失败/低质量 → PyMuPDF 兜底)。
        quality_threshold: 低于此值标记 ``parse_low_quality``。
        doc_ids: 指定文档 ID 子集;为 ``None`` 时消费全部 ``status='collected'``。

    Returns:
        RunStats 含计数:parsed / parse_low_quality / parse_failed / skipped。
    """
    if backends is None:
        backends = [GROBIDBackend(), PyMuPDFBackend()]

    stats = RunStats(stage="parse")
    stamp = config_version_stamp(pack)
    run = PipelineRun(
        stage="parse",
        status="running",
        config_snapshot={
            "config_version": stamp,
            "backends": [b.name for b in backends],
            "quality_threshold": quality_threshold,
        },
    )
    session.add(run)

    # 查询待解析文档
    query = select(Document).where(Document.status == "collected")
    if doc_ids is not None:
        query = query.where(Document.id.in_(doc_ids))
    query = query.order_by(Document.id)
    docs = session.scalars(query).all()

    for doc in docs:
        if not doc.file_path:
            stats.bump("skipped")
            stats.errors.append(f"doc #{doc.id}: file_path is NULL, cannot parse")
            continue

        pdf_path = Path(doc.file_path)
        if not pdf_path.exists():
            stats.bump("skipped")
            stats.errors.append(f"doc #{doc.id}: file not found: {doc.file_path}")
            continue

        # 降级链(§5 ②:GROBID → PyMuPDF),取质量最高的结果
        result, errors = _select_parse_result(pdf_path, backends, quality_threshold)
        for err in errors:
            stats.errors.append(f"doc #{doc.id}: {err}")

        if result is None:
            doc.status = "parse_failed"
            stats.bump("parse_failed")
            continue

        # 标题回填:仅当库内标题为空且后端解析出标题(HANDOFF W6 TODO)
        if not doc.title and result.title:
            doc.title = result.title

        # 质量判定
        if result.quality < quality_threshold:
            doc.status = "parse_low_quality"
            stats.bump("parse_low_quality")
        else:
            doc.status = "parsed"
            stats.bump("parsed")

        # 写 chunk 表
        chunks = _sections_to_chunks(doc, result.sections)
        session.add_all(chunks)

    run.status = "succeeded" if not stats.errors else "succeeded_with_errors"
    run.finished_at = datetime.now(UTC)
    run.stats = stats.as_dict()
    session.flush()
    stats.run_id = run.id
    return stats
