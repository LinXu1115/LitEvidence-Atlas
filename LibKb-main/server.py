"""litkb API server — FastAPI 包装 CLI pipeline,为前端 ingest / 审核页面提供:

1. POST /api/upload        — 接收 PDF + 上传模式(deterministic / uncertain),运行 pipeline
2. GET  /api/process/{id}  — SSE 流,逐阶段推送 pipeline 进度
3. POST /api/confirm/{id}  — (兼容保留)确认入库;新流程改在审核页入库
4. GET  /api/status/{id}   — 轮询查看处理状态
5. GET  /api/documents     — 已入库文档列表
6. POST /api/ratings       — 接收评分
7. POST /api/disputes      — 接收驳斥
8. GET  /api/repair/status — 维修队列状态
9. POST /api/repair/run    — 执行维修

审核闸口(本次新增,ingest 处理完不直接入库,改在审核页人审):
10. GET  /api/review/stats               — 审核页计数
11. GET  /api/review/queue               — 文档审核队列
12. POST /api/review/document/{item_id}  — 文档裁决(approve 入库 / reject 驳回)
13. GET  /api/glossary/candidates        — 词典候选区
14. POST /api/glossary/candidates/{id}   — 术语候选裁决(approve 写回 glossary / reject)

启动: uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import traceback
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


def _load_dotenv(path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs for modules that read os.environ directly.

    默认读取 server.py 同级目录下的 .env，避免从 853-main 等其它工作目录
    启动时误读/漏读配置。
    """
    path = path or (Path(__file__).resolve().parent / ".env")
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

# ---------------------------------------------------------------------------
# 路径根目录
# ---------------------------------------------------------------------------
# 统一以 server.py 所在目录作为 LibKb-main 根目录。这样即使 853 workflow 的
# 子进程切换到 sibling 目录 853-main，上传 PDF / 运行目录也不会被解释到
# 853-main/data/... 下面。
APP_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("LITKB_DATA_ROOT", str(APP_ROOT / "data"))).resolve()

_DEFAULT_853_ROOT = (APP_ROOT.parent / "853-main").resolve()
if _DEFAULT_853_ROOT.exists():
    os.environ.setdefault("LITKB_853_ROOT", str(_DEFAULT_853_ROOT))
os.environ.setdefault("LITKB_853_RUNS_DIR", str((DATA_ROOT / "853-runs").resolve()))

from auth_backend import get_current_user
from litkb import ingest_review as ir

CurrentUser = Annotated[dict[str, Any], Depends(get_current_user)]

logger = logging.getLogger("litkb.server")
UPLOAD_PDF_FILE = File(...)

# ---------------------------------------------------------------------------
# 运行配置(可经环境变量覆盖,无需改代码)
# ---------------------------------------------------------------------------
# 在线 ingest 默认领域包。生产研究库应把 LITKB_DOMAIN 指向真实运行词典包
# (含完整 glossary 种子词 / ASCII prompt),而非演示用的 domains/example,
# 否则规则粗筛会把真实论文判为 out_of_scope、抽取用的也是演示 prompt。
DEFAULT_DOMAIN = os.environ.get("LITKB_DOMAIN", "domains/example")

# 在线 ingest 单篇上传场景:新抽取的主体/指标若全部进人审,聚合阶段不会生成
# 任何 claim(前端 Record 永远 0)。这里默认 auto_create,让单篇上传也能直接
# 产出可浏览的 claim;严格人审的研究库可设 LITKB_NEW_ENTITY_POLICY=human_confirm。
NEW_ENTITY_POLICY = os.environ.get("LITKB_NEW_ENTITY_POLICY", "auto_create")

# score-llm 不可用(无 key / JSON 失败)时,是否把仅过规则粗筛的文档放行到
# in_scope,保证后续 chunk/extract/aggregate 链路能跑完。默认放行。
# 注意:本兜底**只对"确定性上传"生效**。"不确定性上传"要让相关性闸门照常工作,
# 故对其不放行(否则模式失去意义);需要老式"一律放行"行为请改用确定性模式。
SCORE_FALLBACK_PASS = os.environ.get("LITKB_SCORE_FALLBACK_PASS", "1") != "0"

# ---------------------------------------------------------------------------
# 两种上传模式 + 审核闸口(本次新增)
# ---------------------------------------------------------------------------
# 在线 ingest 现在区分两种上传模式:
#   - deterministic(确定性):人工确认这是目标领域文献 → 绕过相关性闸门(out_of_scope
#     阻断),直接 in_scope,跑完整抽取链路;
#   - uncertain(不确定性):系统判断 → score-rule + score-llm 照常生效;若 out_of_scope
#     则不进抽取,但仍做关键词候选挖掘。
# 两种模式处理完都**不在 ingest 中直接入库**,而是进"文档审核队列",在审核页人审入库。
# 抽取出的候选词也只进"候选区",人审批准后才写回正式 glossary(domains/<pack>)。

# 审阅提示词里用到的人类可读领域名;留空则从领域包 domain.yaml 读(领域无关)。
DOMAIN_LABEL = os.environ.get("LITKB_DOMAIN_LABEL", "")

# 是否在 ingest 时挖掘关键词候选(送 LLM 审阅 → 候选区)。默认开启。
KEYWORD_MINING = os.environ.get("LITKB_KEYWORD_MINING", "1") != "0"

# 候选池上限(控制 LLM 审阅成本)。
KEYWORD_MAX_TERMS = int(os.environ.get("LITKB_KEYWORD_MAX_TERMS", "20"))
LIBRARY_ORIGINALS_DIR = DATA_ROOT / "library" / "originals"

# 不确定性文档被判 out_of_scope 时,审阅通过的候选词数 ≥ 此值 → 提示"建议以确定性模式重跑"。
KEYWORD_RERUN_MIN = int(os.environ.get("LITKB_KEYWORD_RERUN_MIN", "3"))
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
SUPABASE_PDF_BUCKET = os.environ.get("SUPABASE_PDF_BUCKET", "pdf-originals")
SUPABASE_PARSED_BUCKET = os.environ.get("SUPABASE_PARSED_BUCKET", "parsed-markdown")
SUPABASE_EXPORTS_BUCKET = os.environ.get("SUPABASE_EXPORTS_BUCKET", "exports")


def _load_pack(domain: str):
    """加载领域包并按运行策略覆盖 new_entity_policy(在线 ingest 适配)。"""
    from litkb.config import load_domain_pack

    pack = load_domain_pack(domain)
    try:
        matching = pack.normalization.matching
        if matching.new_entity_policy != NEW_ENTITY_POLICY:
            matching.new_entity_policy = NEW_ENTITY_POLICY  # type: ignore[assignment]
            logger.info("new_entity_policy overridden to %s for ingest", NEW_ENTITY_POLICY)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not override new_entity_policy: %s", exc)

    # 领域包里 extraction.model 可能写的是另一家供应商的模型名(如演示包的
    # claude-sonnet-4-6)。实际调用走 settings.llm_model 指向的 OpenAI 兼容
    # provider(DeepSeek/Qwen 等),传未知模型名会被拒。这里把抽取模型名对齐
    # 到当前 provider 实际服务的模型。可设 LITKB_KEEP_PACK_MODEL=1 关闭。
    if os.environ.get("LITKB_KEEP_PACK_MODEL", "0") == "0":
        try:
            from litkb.settings import get_settings

            llm_model = get_settings().llm_model
            if llm_model and pack.pipeline.extraction.model != llm_model:
                logger.info(
                    "extraction.model aligned: %s -> %s",
                    pack.pipeline.extraction.model, llm_model,
                )
                pack.pipeline.extraction.model = llm_model  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001
            logger.warning("could not align extraction.model: %s", exc)
    return pack


def _build_llm_client():
    """构造真实 LLMClient(OpenAI 兼容);无 key 时返回 None。"""
    from litkb.llm import LLMClient, OpenAICompatProvider, ResponseCache
    from litkb.settings import get_settings

    settings = get_settings()
    if not settings.llm_api_key:
        return None, None
    provider = OpenAICompatProvider(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        default_llm_model=settings.llm_model,
        default_embedding_model=settings.embedding_model,
        default_embedding_dimensions=settings.embedding_dimensions,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    client = LLMClient(
        provider, cache=cache,
        max_retries=settings.llm_max_retries,
        json_max_retries=settings.llm_json_max_retries,
    )
    return client, provider


def _build_embedding_client():
    """构造真实 EmbeddingClient(自带 max_inputs 分批);无 key 时返回 None。"""
    from litkb.llm import EmbeddingClient, OpenAICompatProvider, ResponseCache
    from litkb.settings import get_settings

    settings = get_settings()
    emb_key = settings.embedding_api_key or settings.llm_api_key
    if not emb_key:
        return None, None
    provider = OpenAICompatProvider(
        api_key=emb_key,
        base_url=settings.embedding_base_url or settings.llm_base_url,
        default_embedding_model=settings.embedding_model,
        default_embedding_dimensions=settings.embedding_dimensions,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    client = EmbeddingClient(
        provider, cache=cache,
        max_retries=settings.llm_max_retries,
        max_inputs=settings.embedding_max_inputs,
    )
    return client, provider

# ---------------------------------------------------------------------------
# 全局处理状态跟踪
# ---------------------------------------------------------------------------

# 处理阶段定义(按 pipeline 顺序)
STAGES = [
    {"id": "upload",    "label": "文件上传",       "label_en": "Upload"},
    {"id": "collect",   "label": "导入与去重",     "label_en": "Collect & Dedup"},
    {"id": "parse",     "label": "PDF 解析",       "label_en": "PDF Parse"},
    {"id": "clean",     "label": "文本清洗",       "label_en": "Text Clean"},
    {"id": "score",     "label": "领域相关性评分",  "label_en": "Relevance Score"},
    {"id": "chunk",     "label": "结构切片 + 嵌入", "label_en": "Chunk & Embed"},
    {"id": "metadata",  "label": "元数据抽取",     "label_en": "Metadata Extract"},
    {"id": "extract",   "label": "知识抽取",       "label_en": "Extraction"},
    {"id": "grade",     "label": "证据分级",       "label_en": "Evidence Grade"},
    {"id": "normalize", "label": "归一化",         "label_en": "Normalize"},
    {"id": "aggregate", "label": "声明聚合",       "label_en": "Aggregate"},
    {"id": "keywords",  "label": "关键词候选挖掘",  "label_en": "Keyword Mining"},
]

# 内存中的任务状态(生产环境可换 Redis)
_tasks: dict[str, dict[str, Any]] = {}


def _new_task(
    task_id: str,
    filename: str,
    mode: str = "uncertain",
    workflow: str = "litkb",
) -> dict[str, Any]:
    task = {
        "task_id": task_id,
        "filename": filename,
        "mode": mode,               # deterministic | uncertain
        "workflow": workflow,        # litkb | 853
        "status": "pending",        # pending | processing | done | error | confirmed
        "current_stage": None,
        "stages": {s["id"]: "pending" for s in STAGES},
        "doc_id": None,
        "doc_status": None,         # 评分后的相关性状态(in_scope / out_of_scope ...)
        "out_of_scope": False,      # 不确定性文档被闸门判为领域外
        "result": None,
        "error": None,
        "created_at": datetime.now(UTC).isoformat(),
        # 存放 metadata 阶段抽取到的、Document 表里没有的字段
        "_extra_meta": {},
        # 关键词候选挖掘摘要(pool/accepted/added/suggest_rerun)
        "keyword_summary": None,
        # 入审核队列后的项 id
        "review_item_id": None,
    }
    _tasks[task_id] = task
    return task


def _update_stage(task_id: str, stage_id: str, status: str, detail: str | None = None):
    """更新阶段状态: pending → running → done / error"""
    task = _tasks.get(task_id)
    if not task:
        return
    task["stages"][stage_id] = status
    task["current_stage"] = stage_id
    if detail:
        task["stage_detail"] = detail
    if status == "error":
        task["status"] = "error"


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("litkb API server starting")
    # 启动即幂等建表:SQLite 本地零依赖场景下，若用户未先跑 `litkb init`，
    # 直接起服务会让 SQLite 生成一个 0 张表的空库，随后任何查询都报
    # no such table: document。这里在启动钩子里 create_all（已存在的表不会重建），
    # 确保「打开服务即可用」，与命令运行目录无关。
    try:
        from litkb.models import ensure_schema, get_engine
        import litkb.models.tables  # noqa: F401  确保所有表注册进 metadata

        engine = get_engine()  # get_engine 内部已兜底创建 SQLite 父目录
        report = ensure_schema(engine)
        if report.healed:
            logger.warning(
                "litkb schema self-healed BIGINT primary keys on SQLite: %s",
                ", ".join(report.healed_tables),
            )
        logger.info("litkb schema ensured (create_all + sqlite self-heal)")
    except Exception:  # noqa: BLE001
        logger.exception("litkb schema auto-init failed")
    yield
    logger.info("litkb API server shutting down")


app = FastAPI(
    title="litkb API",
    description="文献知识库 pipeline API — PDF 上传、处理进度、确认入库",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_store_static_files(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path.lower()
    if (
        path.endswith((".html", ".js", ".css"))
        or path.startswith("/data/")
        or path.startswith("/assets/")
    ):
        response.headers["Cache-Control"] = "no-store, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def _safe_pdf_filename(doc_id: int, title: str | None, fallback_path: str | None = None) -> str:
    stem = (title or "").strip()
    if not stem and fallback_path:
        stem = Path(fallback_path).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or f"document_{doc_id}"
    return f"PDF_{doc_id:03d}__{stem}.pdf"


def _resolve_doc_pdf_path(
    file_path: str | None,
    doc_id: int | None = None,
    title: str | None = None,
) -> Path | None:
    if file_path:
        path = Path(file_path)
        if not path.is_absolute():
            path = (APP_ROOT / path).resolve()
        if path.exists():
            return path
    if doc_id is None:
        return None
    preferred = LIBRARY_ORIGINALS_DIR / _safe_pdf_filename(doc_id, title, file_path)
    if preferred.exists():
        return preferred.resolve()
    matches = sorted(LIBRARY_ORIGINALS_DIR.glob(f"PDF_{doc_id:03d}__*.pdf"))
    if matches:
        return matches[0].resolve()
    return None


def _pdf_url_for_doc(doc_id: int) -> str:
    return f"/api/document/{doc_id}/pdf"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    task_id: str
    filename: str
    message: str


class TaskStatus(BaseModel):
    task_id: str
    filename: str
    status: str
    current_stage: str | None
    stages: dict[str, str]
    doc_id: int | None
    result: dict | None
    error: str | None


class ConfirmResponse(BaseModel):
    task_id: str
    doc_id: int | None
    status: str
    message: str
    result: dict | None = None


class DocumentInfo(BaseModel):
    id: int
    title: str | None
    doi: str | None
    year: int | None
    status: str | None
    evidence_tier: str | None
    created_at: str | None


class LLMCompleteRequest(BaseModel):
    messages: list[dict[str, str]]
    json_mode: bool = Field(False, alias="json")
    temperature: float = 0.2
    max_tokens: int = 2048
    model: str | None = None


# ---------------------------------------------------------------------------
# LLM 元数据抽取(新增)
# ---------------------------------------------------------------------------

_METADATA_PROMPT = """You are a metadata extraction assistant. Given the first pages of a
scientific paper, extract the following fields. Return ONLY a JSON object with these keys:

- "title": the paper's full title (string). IMPORTANT: The title is the actual research title describing the study's subject, NOT a document type label like "Article", "Research Article", "Original Paper", "Letter", etc. Those labels are genre markers, not titles. The real title is usually the longest prominent heading on the first page.
- "authors": list of author names (array of strings)
- "abstract": the paper's abstract text (string, keep it complete)
- "doi": DOI identifier if found (string or null)
- "year": publication year (integer or null)
- "venue": journal or conference name (string or null)
- "keywords": list of keywords if present (array of strings)

Rules:
- Extract EXACTLY what's in the text, don't invent.
- If a field is not found, use null (for strings/integers) or [] (for arrays).
- For authors, extract individual names, not affiliations.
- For abstract, include the full abstract text.
- For title, NEVER return generic labels like "Article", "Research Article", "Original Article", "Review", "Letter", "Paper", "Report". Find the actual descriptive research title.
- Return ONLY the JSON object, no markdown, no explanation.

Paper text (first pages):
---
{text}
---"""


def _looks_bad_metadata_title(title: str | None) -> bool:
    """Return True for PDF metadata titles that are not useful record titles."""
    if not title:
        return True
    t = re.sub(r"\s+", " ", str(title)).strip()
    if len(t) < 8:
        return True
    if "\\" in t:
        return True
    if re.fullmatch(r"[\d\s._-]{8,}", t):
        return True
    if re.fullmatch(r"[A-Za-z]{2,}\d+\s+\d+(?:\.\.|-)\d+", t):
        return True
    if re.fullmatch(r"\d{8,}.*\d+\.{2}\d+", t):
        return True
    lowered = t.lower()
    bad_tokens = ("untitled", "microsoft word", "main", "proof", ".pdf")
    # Reject generic document-type labels that are not real titles
    genre_labels = (
        "article", "research", "research article", "original article", "original research",
        "review article", "review", "letter", "paper", "report", "brief communication",
        "short communication", "case report", "editorial", "commentary", "perspective",
        "correspondence", "erratum", "corrigendum", "supplement", "addendum",
        "open access", "check for updates",
    )
    if lowered in genre_labels:
        return True
    if re.fullmatch(r"pdf record \d+", lowered):
        return True
    return any(tok in lowered for tok in bad_tokens)


def _metadata_value(value: object) -> object | None:
    """Normalize empty metadata values to None."""
    if isinstance(value, str):
        value = re.sub(r"\s+", " ", value).strip()
        return value or None
    if isinstance(value, list):
        return value
    return value


def _extract_metadata_llm(first_pages_text: str) -> dict:
    """Use the configured LLM to extract document metadata from first pages."""
    from litkb.llm import LLMClient, LLMRequest, OpenAICompatProvider
    from litkb.settings import get_settings

    settings = get_settings()
    if not settings.llm_api_key:
        raise RuntimeError("LITKB_LLM_API_KEY is required for metadata extraction")

    try:
        provider = OpenAICompatProvider(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            default_llm_model=settings.llm_model,
            default_embedding_model=settings.embedding_model,
            default_embedding_dimensions=settings.embedding_dimensions,
            timeout=settings.llm_timeout,
        )
        client = LLMClient(provider, max_retries=1, json_max_retries=1)

        # Keep enough of the first pages to include long abstracts and arXiv headers.
        text = first_pages_text[:12000]
        prompt = _METADATA_PROMPT.format(text=text)

        request = LLMRequest(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=3072,
            json_mode=True,
        )
        resp, parsed = client.complete_json(request)
        logger.info("LLM metadata extraction succeeded: title=%s", parsed.get("title", "")[:60])
        return parsed

    except Exception as exc:
        logger.warning("LLM metadata extraction failed: %s", exc)
        raise RuntimeError(f"LLM metadata extraction failed: {exc}") from exc


def _extract_metadata_heuristic(first_pages_text: str) -> dict:
    """Fallback heuristic extraction when LLM is unavailable."""
    result: dict[str, Any] = {
        "title": None, "authors": [], "abstract": None,
        "doi": None, "year": None, "venue": None, "keywords": [],
    }

    lines = first_pages_text.split("\n")
    non_empty = [
        line.strip()
        for line in lines
        if line.strip() and len(line.strip()) > 3
    ]

    # Title: first substantial line (>10 chars, not all-caps header like journal name)
    _genre_labels = {
        "article", "research article", "original article", "original research",
        "review article", "review", "letter", "paper", "report",
        "brief communication", "short communication", "case report",
        "editorial", "commentary", "perspective", "correspondence",
    }
    for line in non_empty[:15]:
        # Skip short lines, page numbers, journal headers
        if len(line) < 12:
            continue
        if line.startswith("http") or line.startswith("doi:"):
            continue
        # Skip lines that look like author affiliations (contain @, numbers at start)
        if "@" in line or re.match(r"^\d+\s", line):
            continue
        # Skip genre labels
        if line.strip().lower() in _genre_labels:
            continue
        result["title"] = line
        break

    # DOI
    doi_match = re.search(r"(10\.\d{4,}/\S+)", first_pages_text)
    if doi_match:
        result["doi"] = doi_match.group(1).rstrip(".,;)")

    # Year
    year_match = re.search(r"\b(20[12]\d)\b", first_pages_text[:2000])
    if year_match:
        result["year"] = int(year_match.group(1))

    # Abstract
    abstract_match = re.search(
        r"(?:^|\n)\s*(?:Abstract|ABSTRACT|Summary|SUMMARY)[:\s]*\n?(.*?)"
        r"(?:\n\s*(?:Keywords|KEYWORDS|Introduction|INTRODUCTION|1[\s.])|$)",
        first_pages_text, re.DOTALL | re.IGNORECASE,
    )
    if abstract_match:
        abstract = abstract_match.group(1).strip()
        # Clean up line breaks within abstract
        abstract = re.sub(r"\s+", " ", abstract)
        if len(abstract) > 30:
            result["abstract"] = abstract

    return result


async def _stage_metadata(task_id: str, doc_id: int, domain: str) -> dict:
    """LLM-powered metadata extraction from parsed text. Updates Document record.
    
    Returns extracted metadata dict (abstract, authors, venue, keywords not in Document table).
    """
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Chunk, Document

        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                doc = session.get(Document, doc_id)
                if not doc:
                    return {}

                # Read first chunks to get paper text
                chunks = (
                    session.query(Chunk)
                    .filter(Chunk.document_id == doc_id)
                    .order_by(Chunk.order)
                    .limit(8)
                    .all()
                )
                if not chunks:
                    return {}

                first_text = "\n\n".join(c.text for c in chunks)

                # Metadata extraction is required to use the configured LLM.
                meta = _extract_metadata_llm(first_text)

                # If LLM returned a bad title (genre label like "Article"), clear it
                if meta.get("title") and _looks_bad_metadata_title(meta["title"]):
                    raise RuntimeError(
                        f"LLM metadata extraction returned an invalid title for doc {doc_id}: "
                        f"{meta['title']!r}"
                    )

                if not meta or not meta.get("title") or not meta.get("abstract"):
                    missing = ", ".join(
                        key for key in ("title", "abstract") if not (meta or {}).get(key)
                    )
                    raise RuntimeError(
                        f"LLM metadata extraction did not return required field(s) for doc {doc_id}: {missing}"
                    )

                for key in ("title", "abstract", "doi", "venue"):
                    if key in meta:
                        meta[key] = _metadata_value(meta.get(key))

                # Update Document record with fields it can hold. PDF metadata titles
                # are often file labels/page counters, so a credible extracted title may
                # replace a bad existing one.
                changed = False
                if meta.get("title") and (
                    not doc.title or _looks_bad_metadata_title(doc.title)
                ):
                    doc.title = meta["title"]
                    changed = True
                if meta.get("doi") and not doc.doi:
                    doc.doi = meta["doi"]
                    changed = True
                if meta.get("year") and not doc.year:
                    doc.year = meta["year"]
                    changed = True

                if changed:
                    session.commit()
                    logger.info("Updated doc %d metadata: title=%s, doi=%s, year=%s",
                                doc_id, doc.title and doc.title[:50], doc.doi, doc.year)

                # 把抽取到的 abstract 持久化成一个 "Abstract" chunk(若库里尚无)。
                # 浏览页 / record 页走 _get_document_summary(extra_meta={}) 查库,
                # 命中 section_path ILIKE '%abstract%' 即返回真摘要——和 seed 文章一致,
                # 不再回退到第一个正文块(引言/标题+作者)。解析器若已标注 Abstract 章节,
                # 则跳过,避免重复。
                abstract_val = _metadata_value(meta.get("abstract"))
                if abstract_val and len(str(abstract_val).strip()) > 30:
                    has_abstract_chunk = (
                        session.query(Chunk)
                        .filter(Chunk.document_id == doc_id)
                        .filter(Chunk.section_path.ilike("%abstract%"))
                        .first()
                    )
                    if not has_abstract_chunk:
                        abstract_text = re.sub(r"\s+", " ", str(abstract_val)).strip()
                        session.add(Chunk(
                            document_id=doc_id,
                            section_path="Abstract",
                            text=abstract_text,
                            token_count=max(1, len(abstract_text.split())),
                            order=-1,  # 置于所有正文块(order>=0)之前,阅读室里排在最上
                            embedding=None,
                            embedding_model=None,
                        ))
                        session.commit()
                        logger.info(
                            "Persisted abstract chunk for doc %d (%d chars)",
                            doc_id, len(abstract_text),
                        )

                return meta
        finally:
            pass

    return await asyncio.to_thread(_run)


# ---------------------------------------------------------------------------
# Pipeline runner (后台任务)
# ---------------------------------------------------------------------------

async def _run_853_pipeline(task_id: str, pdf_path: Path, mode: str = "deterministic"):
    """Run the 853 staged workflow, import its export, then enqueue for review."""
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found before 853 workflow: {pdf_path}")

    task = _tasks[task_id]
    task["status"] = "processing"
    task["mode"] = mode
    task["workflow"] = "853"

    def mark(stage: str, state: str, detail: str):
        _update_stage(task_id, stage, state, detail)

    try:
        for sid in ("score", "chunk", "keywords"):
            _update_stage(task_id, sid, "skipped", "handled by 853 workflow")

        from litkb.workflows.v853 import run_853_ingest

        result = await asyncio.to_thread(
            run_853_ingest,
            pdf_path=pdf_path,
            task_id=task_id,
            project_root=APP_ROOT,
            status=mark,
        )

        summary = dict(result.summary)
        summary["mode"] = mode
        summary["doc_status"] = "in_scope"
        summary["out_of_scope"] = False
        summary["submitted_to_review"] = False
        summary["workflow"] = "853"
        summary["keywords_mined"] = {
            "pool": [],
            "accepted": [],
            "n_accepted": 0,
            "n_added": 0,
            "suggest_rerun": False,
        }

        review_item = await _enqueue_for_review(task_id, summary)
        task["doc_id"] = result.doc_id
        task["doc_status"] = "in_scope"
        task["review_item_id"] = review_item.get("id")
        summary["submitted_to_review"] = True
        summary["review_item_id"] = review_item.get("id")
        task["status"] = "done"
        task["result"] = summary
    except Exception as exc:  # noqa: BLE001
        logger.error("853 pipeline failed for task %s: %s", task_id, exc)
        logger.error(traceback.format_exc())
        task["status"] = "error"
        task["error"] = str(exc)
        _update_stage(task_id, task.get("current_stage") or "metadata", "error", str(exc))


async def _run_pipeline(
    task_id: str,
    pdf_path: Path,
    domain: str = DEFAULT_DOMAIN,
    mode: str = "uncertain",
    workflow: str = "853",
):
    """在后台执行 ingest 流水线,更新 _tasks 状态。

    **本分发只保留 853 工作流**——litkb classic 在线 ingest 路径已移除。

    两种上传模式仍然有效:
      - ``deterministic``:人工确认相关 → 直接走完整 853 抽取链路;
      - ``uncertain``:同样走 853 链路(853 自身不做 litkb 相关性闸门)。

    无论哪种模式,处理完都不直接入库,而是把文档加入"审核队列"等待人审(见审核页)。
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found before pipeline: {pdf_path}")

    task = _tasks[task_id]
    task["status"] = "processing"
    task["mode"] = mode
    task["workflow"] = "853"

    # Stage: upload (already done)
    _update_stage(task_id, "upload", "done", "PDF 已接收")
    await asyncio.sleep(0.3)

    # 只跑 853:解析(MinerU API)→ 证据 → 关系/上下文 → 草稿/校验/导出 → 导入 litkb schema
    # → 送审核队列。所有异常在 _run_853_pipeline 内捕获并标记任务为 error。
    await _run_853_pipeline(task_id, pdf_path, mode=mode)


# ---------------------------------------------------------------------------
# 各阶段实现(封装 litkb 内部模块)
# ---------------------------------------------------------------------------

async def _count_chunks(doc_id: int) -> int:
    """统计某文档已写入的 chunk 数(用于 chunk 阶段后的健全性检查)。"""
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Chunk

        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                return session.query(Chunk).filter(Chunk.document_id == doc_id).count()
        finally:
            pass

    return await asyncio.to_thread(_run)


async def _stage_collect(task_id: str, pdf_path: Path, domain: str) -> int:
    """导入 PDF 到数据库,返回 document ID。"""
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Document
        from litkb.pipeline.collect import collect_run, extract_pdf_metadata, file_sha256
        from litkb.settings import get_settings

        logger.info("[collect %s] loading pack/settings/engine", task_id)
        pack = _load_pack(domain)
        settings = get_settings()
        engine = get_engine()
        sf = get_sessionmaker(engine)
        logger.info(
            "[collect %s] engine url=%s",
            task_id,
            engine.url.render_as_string(hide_password=True),
        )
        try:
            with sf() as session:
                logger.info("[collect %s] hashing file %s", task_id, pdf_path)
                file_hash = file_sha256(pdf_path)
                logger.info("[collect %s] extracting PDF metadata", task_id)
                meta = extract_pdf_metadata(pdf_path, file_hash=file_hash)
                logger.info("[collect %s] running collect_run", task_id)
                stats = collect_run(
                    session,
                    pdf_path.parent,
                    pack=pack,
                    data_dir=settings.data_dir,
                    copy=True,
                    recursive=False,
                    threshold=0.95,
                )
                logger.info("[collect %s] committing (stats=%s)", task_id, stats)
                session.commit()
                logger.info("[collect %s] resolving document id", task_id)
                doc = (
                    session.query(Document)
                    .filter(Document.file_hash == file_hash)
                    .one_or_none()
                )
                if doc is not None:
                    logger.info("[collect %s] resolved doc_id=%s", task_id, doc.id)
                    return int(doc.id)
                if meta.doi:
                    doc = (
                        session.query(Document)
                        .filter(Document.doi == meta.doi)
                        .one_or_none()
                    )
                    if doc is not None:
                        logger.info("[collect %s] resolved doc_id=%s by doi", task_id, doc.id)
                        return int(doc.id)
                raise RuntimeError(
                    f"collect did not produce or resolve a document id: {stats}"
                )
        finally:
            pass

    return await asyncio.to_thread(_run)


async def _stage_parse(task_id: str, doc_id: int, domain: str):
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.pipeline.parse import PyMuPDFBackend, parse_run

        pack = _load_pack(domain)
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                parse_run(
                    session, pack=pack,
                    backends=[PyMuPDFBackend()],
                    quality_threshold=0.35,
                    doc_ids=[doc_id],
                )
                session.commit()
        finally:
            pass

    await asyncio.to_thread(_run)


async def _stage_clean(task_id: str, doc_id: int, domain: str):
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.pipeline.clean import clean_run

        pack = _load_pack(domain)
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                clean_run(session, pack=pack, doc_ids=[doc_id])
                session.commit()
        finally:
            pass

    await asyncio.to_thread(_run)


async def _stage_score(task_id: str, doc_id: int, domain: str, mode: str = "uncertain") -> str:
    """评分阶段,按上传模式分流;返回评分后文档的最终相关性状态字符串。

    - ``deterministic``(确定性):人工已确认相关 → 跑规则粗筛只为留下 relevance_score 记录,
      然后**强制 in_scope**(覆盖 out_of_scope 阻断),并跳过 LLM 精筛(省成本——人工即闸门)。
    - ``uncertain``(不确定性):规则粗筛 + LLM 精筛**照常生效**;不做"放行兜底"
      (除非显式开启 SCORE_FALLBACK_PASS),让相关性闸门真正起作用。out_of_scope 即返回
      out_of_scope,由上层决定不进抽取链路。
    """
    def _run() -> str:
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Document
        from litkb.pipeline.score import score_rule_run
        from litkb.pipeline.score_llm import score_llm_run

        pack = _load_pack(domain)
        llm_client, provider = _build_llm_client()
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                # 1) 规则粗筛:cleaned → rule_passed / out_of_scope(留下 relevance_score)
                score_rule_run(session, pack=pack, doc_ids=[doc_id])
                session.commit()

                if mode == "deterministic":
                    # 人工确认相关 → 覆盖一切,直接 in_scope(跳过 LLM 精筛)
                    doc = session.get(Document, doc_id)
                    if doc is not None:
                        if doc.status != "in_scope":
                            logger.info(
                                "deterministic upload: forcing doc %d (%s) -> in_scope",
                                doc_id, doc.status,
                            )
                        doc.status = "in_scope"
                        doc.relevance_label = "in_scope"
                        session.commit()
                        return doc.status
                    return "in_scope"

                # uncertain:LLM 精筛照常
                if llm_client is not None:
                    try:
                        score_llm_run(session, pack=pack, client=llm_client, doc_ids=[doc_id])
                        session.commit()
                    except Exception as exc:  # noqa: BLE001
                        session.rollback()
                        logger.warning("score-llm failed (non-fatal): %s", exc)

                # 放行兜底:**仅在显式开启时**对 uncertain 生效(默认不放行,让闸门起作用)
                if SCORE_FALLBACK_PASS:
                    doc = session.get(Document, doc_id)
                    if doc is not None and doc.status in ("rule_passed", "borderline"):
                        logger.info(
                            "score fallback: promoting doc %d (%s) -> in_scope",
                            doc_id, doc.status,
                        )
                        doc.status = "in_scope"
                        doc.relevance_label = "in_scope"
                        session.commit()

                doc = session.get(Document, doc_id)
                return doc.status if doc is not None else "out_of_scope"
        finally:
            if provider is not None:
                provider.close()
            pass

    return await asyncio.to_thread(_run)


async def _stage_chunk(task_id: str, doc_id: int, domain: str):
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.pipeline.chunk import chunk_run

        pack = _load_pack(domain)
        emb_client, provider = _build_embedding_client()
        if emb_client is None:
            raise RuntimeError(
                "未配置嵌入密钥(LITKB_EMBEDDING_API_KEY 或 LITKB_LLM_API_KEY),"
                "无法向量化切片。"
            )
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                stats = chunk_run(
                    session, pack=pack, embedding_client=emb_client, doc_ids=[doc_id]
                )
                session.commit()
                # chunk_run 对单文档 embedding 失败做隔离(不抛异常),这里显式检查
                if stats.errors:
                    logger.warning("chunk stage errors: %s", stats.errors)
        finally:
            if provider is not None:
                provider.close()
            pass

    await asyncio.to_thread(_run)


async def _stage_extract(task_id: str, doc_id: int, domain: str):
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.pipeline.extract import extract_run

        pack = _load_pack(domain)
        llm_client, provider = _build_llm_client()
        if llm_client is None:
            raise RuntimeError("未配置 LITKB_LLM_API_KEY,无法抽取知识。")
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                extract_run(
                    session, pack=pack, client=llm_client,
                    schema_ids=["claim.v1"],
                    doc_ids=[doc_id],
                    batch_size=pack.pipeline.extraction.batch_size,
                )
                session.commit()
        finally:
            if provider is not None:
                provider.close()
            pass

    await asyncio.to_thread(_run)


async def _stage_grade(task_id: str, doc_id: int, domain: str):
    """证据分级。LLM 分级失败(JSON schema 等)时,用最保守的 tier 兜底,
    保证文档进入 graded,聚合链路不被卡住。"""
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Document
        from litkb.pipeline.grade import grade_run

        pack = _load_pack(domain)
        llm_client, provider = _build_llm_client()
        engine = get_engine()
        sf = get_sessionmaker(engine)
        # 取最弱 tier 作为兜底(tiers 通常按强→弱排列)
        tier_ids = [t.id for t in pack.evidence_tiers.tiers]
        fallback_tier = tier_ids[-1] if tier_ids else None
        try:
            with sf() as session:
                if llm_client is not None:
                    try:
                        grade_run(session, pack=pack, client=llm_client, doc_ids=[doc_id])
                        session.commit()
                    except Exception as exc:  # noqa: BLE001
                        session.rollback()
                        logger.warning("grade-llm failed (non-fatal): %s", exc)

                # 兜底:仍停在 extracted 的,写保守 tier 推进到 graded
                doc = session.get(Document, doc_id)
                if doc is not None and doc.status == "extracted" and fallback_tier:
                    logger.info(
                        "grade fallback: doc %d -> tier=%s (conservative)",
                        doc_id, fallback_tier,
                    )
                    doc.evidence_tier = fallback_tier
                    doc.tier_rationale = "conservative fallback (LLM grading unavailable/failed)"
                    doc.status = "graded"
                    session.commit()
        finally:
            if provider is not None:
                provider.close()
            pass

    await asyncio.to_thread(_run)


async def _stage_normalize(task_id: str, doc_id: int, domain: str):
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.pipeline.normalize import normalize_run

        pack = _load_pack(domain)
        emb_client, provider = _build_embedding_client()
        if emb_client is None:
            raise RuntimeError("未配置嵌入密钥,无法做实体归一。")
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                normalize_run(
                    session, pack=pack, embedding_client=emb_client, doc_ids=[doc_id]
                )
                session.commit()
        finally:
            if provider is not None:
                provider.close()
            pass

    await asyncio.to_thread(_run)


async def _stage_aggregate(task_id: str, doc_id: int, domain: str):
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.pipeline.aggregate import aggregate_run

        pack = _load_pack(domain)
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                aggregate_run(session, pack=pack, doc_ids=[doc_id])
                session.commit()
        finally:
            pass

    await asyncio.to_thread(_run)


# ---------------------------------------------------------------------------
# 关键词候选挖掘(§6 B 术语挖掘的 ingest 版)+ 审核队列入队
# ---------------------------------------------------------------------------

def _resolve_domain_label(domain: str) -> str:
    """审阅提示词用的领域名:优先环境变量,否则从领域包 domain.yaml 读。"""
    if DOMAIN_LABEL:
        return DOMAIN_LABEL
    try:
        return ir.domain_label(domain, fallback="this research domain")
    except Exception:  # noqa: BLE001
        return "this research domain"


async def _collect_keyword_text(doc_id: int) -> tuple[str | None, list[str]]:
    """读文档标题 + 切片正文文本(用于关键词挖掘)。

    parse 阶段已为任意文档写入章节级切片(无 embedding 亦可),故 out_of_scope 文档
    也能取到正文文本——这正是"领域外仍可挖候选词"所需。
    """
    def _run() -> tuple[str | None, list[str]]:
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Chunk, Document

        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                doc = session.get(Document, doc_id)
                title = doc.title if doc else None
                texts = [
                    c.text
                    for c in (
                        session.query(Chunk)
                        .filter(Chunk.document_id == doc_id)
                        .order_by(Chunk.order)
                        .limit(12)
                        .all()
                    )
                ]
                return title, texts
        finally:
            pass

    return await asyncio.to_thread(_run)


def _judge_terms_llm(candidates: list[str], domain_label: str) -> list[dict]:
    """调 LLM 审阅候选词是否为"稳定术语";失败/无 key 时返回空(诚实降级)。

    一次调用判定整批候选(降低成本)。返回解析后的判定列表(见 ir.parse_term_judgments)。
    """
    if not candidates:
        return []
    from litkb.llm import LLMRequest

    llm_client, provider = _build_llm_client()
    if llm_client is None:
        logger.info("no LLM key — skip keyword judging (candidates kept as none)")
        return []
    try:
        prompt = ir.build_judge_prompt(candidates, domain_label=domain_label)
        request = LLMRequest(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=2048,
            json_mode=True,
        )
        resp = llm_client.complete(request)
        return ir.parse_term_judgments(resp.content)
    except Exception as exc:  # noqa: BLE001
        logger.warning("keyword judging failed (non-fatal): %s", exc)
        return []
    finally:
        if provider is not None:
            provider.close()


async def _stage_keywords(
    task_id: str, doc_id: int, domain: str, *, mode: str,
    llm_keywords: list[str] | None = None, abstract: str | None = None,
) -> dict:
    """关键词候选挖掘:合成候选池 → LLM 审阅"稳定术语?"→ 通过的写入**候选区**(非正式词典)。

    返回摘要 ``{pool, n_pool, accepted, n_accepted, added, n_added, suggest_rerun}``。
    候选不自动进 glossary;需在审核页人审批准后才写回 domains/<pack>/glossary.yaml。
    """
    if not KEYWORD_MINING:
        return {"pool": [], "n_pool": 0, "accepted": [], "n_accepted": 0,
                "added": [], "n_added": 0, "suggest_rerun": False, "disabled": True}

    title, chunk_texts = await _collect_keyword_text(doc_id)

    def _build():
        pack_dir = domain
        existing = ir.glossary_terms_lower(pack_dir)
        pool = ir.build_candidate_pool(
            title=title,
            abstract=abstract,
            chunk_texts=chunk_texts,
            llm_keywords=llm_keywords or [],
            existing_terms_lower=existing,
            max_terms=KEYWORD_MAX_TERMS,
            min_df=1,
        )
        return existing, pool

    existing, pool = await asyncio.to_thread(_build)
    pool_terms = [c["term"] for c in pool]
    df_by_term = {c["term"]: c.get("df", 0) for c in pool}

    domain_label = _resolve_domain_label(domain)
    judgments = await asyncio.to_thread(_judge_terms_llm, pool_terms, domain_label)
    accepted = ir.accepted_candidates(judgments, df_by_term=df_by_term)

    def _persist():
        cands_path = _term_candidates_path()
        added = ir.add_term_candidates(
            cands_path, accepted,
            source={"doc_id": doc_id, "title": title},
            existing_glossary_lower=existing,
            mode=mode,
        )
        # 最佳努力:同步写一条 feedback_event(kind=term_suggest, applied=False),
        # 让 CLI 校准/审计链路与 Web 候选区保持一致(无 DB 时静默跳过)。
        if added:
            _mirror_term_feedback_event(added)
        return added

    added = await asyncio.to_thread(_persist)

    suggest_rerun = bool(mode != "deterministic" and len(accepted) >= KEYWORD_RERUN_MIN)
    return {
        "pool": pool_terms,
        "n_pool": len(pool_terms),
        "accepted": [a["canonical"] for a in accepted],
        "n_accepted": len(accepted),
        "added": [a["canonical"] for a in added],
        "n_added": len(added),
        "suggest_rerun": suggest_rerun,
    }


def _mirror_term_feedback_event(added: list[dict]) -> None:
    """把候选词镜像为 feedback_event(kind=term_suggest, applied=False);无 DB 时静默跳过。"""
    try:
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import FeedbackEvent

        terms = [
            {
                "canonical": a["canonical"],
                "aliases": a.get("aliases", []),
                "weight": a.get("weight", ir.DEFAULT_TERM_WEIGHT),
                "category": a.get("category", ir.DEFAULT_TERM_CATEGORY),
            }
            for a in added
        ]
        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                session.add(
                    FeedbackEvent(
                        kind="term_suggest",
                        payload={"terms": terms},
                        applied=False,
                    )
                )
                session.commit()
        finally:
            pass
    except Exception as exc:  # noqa: BLE001
        logger.debug("mirror term feedback_event skipped: %s", exc)


async def _enqueue_for_review(task_id: str, summary: dict) -> dict:
    """把处理完的文档加入"文档审核队列"(替代 ingest 中直接确认入库)。

    把审核入库所需的展示字段随队列项一并存下,审核页据此渲染、批准时据此追写 papers.js。
    """
    task = _tasks.get(task_id, {})
    item = {
        "task_id": task_id,
        "doc_id": summary.get("id"),
        "title": summary.get("title"),
        "doi": summary.get("doi"),
        "year": summary.get("year"),
        "authors": summary.get("authors") or [],
        "venue": summary.get("venue"),
        "evidence_tier": summary.get("evidence_tier"),
        "n_chunks": summary.get("n_chunks"),
        "claims_count": summary.get("claims_count"),
        "tier_mix": summary.get("tier_mix"),
        "abstract": summary.get("abstract"),
        "keywords": summary.get("keywords") or [],
        "claims": (summary.get("claims") or [])[:40],
        "mode": task.get("mode", summary.get("mode")),
        "doc_status": summary.get("doc_status"),
        "keywords_mined": summary.get("keywords_mined"),
        "filename": task.get("filename"),
    }
    return await asyncio.to_thread(lambda: ir.add_review_item(_review_queue_path(), item))

async def _get_document_summary(doc_id: int, *, extra_meta: dict | None = None) -> dict:
    """从数据库读 document 全量摘要信息,合并 LLM 抽取的额外元数据。"""
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import (
            Chunk,
            Claim,
            Document,
            EvidenceLink,
            Extraction,
        )

        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                doc = session.get(Document, doc_id)
                if not doc:
                    return {"id": doc_id, "error": "Document not found"}

                # Chunk count
                n_chunks = session.query(Chunk).filter(Chunk.document_id == doc_id).count()

                # Abstract fallback: read from first chunk with "abstract" in section_path
                abstract_text = None
                abstract_chunk = (
                    session.query(Chunk)
                    .filter(Chunk.document_id == doc_id)
                    .filter(Chunk.section_path.ilike("%abstract%"))
                    .first()
                )
                if abstract_chunk:
                    abstract_text = abstract_chunk.text
                elif not (extra_meta or {}).get("abstract"):
                    # Fallback: first chunk text (truncated)
                    first_chunk = (
                        session.query(Chunk)
                        .filter(Chunk.document_id == doc_id)
                        .order_by(Chunk.order)
                        .first()
                    )
                    if first_chunk and len(first_chunk.text) > 50:
                        abstract_text = first_chunk.text[:500]

                # Claims associated with this document via EvidenceLink
                claim_rows = (
                    session.query(
                        Claim.id, Claim.statement, Claim.direction,
                        Claim.aggregate_tier, Claim.conflicted,
                        EvidenceLink.tier, EvidenceLink.weight,
                        Extraction.source_span, Chunk.section_path,
                    )
                    .join(EvidenceLink, EvidenceLink.claim_id == Claim.id)
                    .join(Extraction, Extraction.id == EvidenceLink.extraction_id)
                    .join(Chunk, Chunk.id == Extraction.chunk_id)
                    .filter(EvidenceLink.document_id == doc_id)
                    .all()
                )

                claims_list = []
                tier_mix: dict[str, int] = {}
                seen_claims = set()
                for row in claim_rows:
                    cid, stmt, direction, agg_tier, conflicted, tier, weight, span, sec = row
                    # Count tiers
                    t_key = (tier or "").lower()
                    if t_key:
                        tier_mix[t_key] = tier_mix.get(t_key, 0) + 1
                    # Deduplicate claims
                    if cid not in seen_claims:
                        seen_claims.add(cid)
                        claims_list.append({
                            "claim_id": cid,
                            "statement": stmt,
                            "direction": direction,
                            "aggregate_tier": agg_tier,
                            "conflicted": conflicted,
                            "tier": tier,
                            "section_path": sec,
                            "source_span": (span or "")[:200],
                        })

                em = extra_meta or {}
                pdf_path = _resolve_doc_pdf_path(doc.file_path, int(doc.id), doc.title)

                return {
                    "id": doc.id,
                    "title": doc.title or em.get("title"),
                    "doi": doc.doi or em.get("doi"),
                    "year": doc.year or em.get("year"),
                    "status": doc.status,
                    "evidence_tier": doc.evidence_tier,
                    "n_chunks": n_chunks,
                    # New fields from LLM metadata extraction
                    "abstract": em.get("abstract") or abstract_text,
                    "authors": em.get("authors") or [],
                    "venue": em.get("venue") or doc.source,
                    "keywords": em.get("keywords") or [],
                    "pdf_available": bool(pdf_path),
                    "pdf_url": _pdf_url_for_doc(int(doc.id)) if pdf_path else None,
                    # Claims from DB
                    "claims": claims_list,
                    "claims_count": len(claims_list),
                    "tier_mix": tier_mix,
                }
        finally:
            pass

    return await asyncio.to_thread(_run)


# ---------------------------------------------------------------------------
# papers.js 追写(confirm 后写入前端数据文件)
# ---------------------------------------------------------------------------

def _paper_payload(summary: dict) -> dict:
    doc_id = int(summary.get("id") or 0)
    title = summary.get("title") or "Untitled"
    claims_count = int(summary.get("claims_count") or 0)
    return {
        "id": doc_id,
        "call": f"PDF {doc_id:03d}" if doc_id else "PDF",
        "doi": summary.get("doi") or "",
        "title": title,
        "authors": summary.get("authors") or [],
        "affiliations": summary.get("affiliations") or [],
        "venue": summary.get("venue") or "",
        "year": summary.get("year"),
        "oa": bool(summary.get("oa", True)),
        "has_data": bool(summary.get("has_data", False)),
        "axis": summary.get("axis") or _axis_from_text(
            " ".join([
                str(title),
                str(summary.get("abstract") or ""),
                " ".join(map(str, summary.get("keywords") or [])),
            ])
        ),
        "method": summary.get("method") or "backend-api",
        "tier_mix": summary.get("tier_mix") or {},
        "cites": claims_count,
        "downloads": 0,
        "readers": 0,
        "keywords": summary.get("keywords") or [],
        "abstract": summary.get("abstract") or "",
        "pdf_available": bool(summary.get("pdf_available")),
        "pdf_url": summary.get("pdf_url") or (_pdf_url_for_doc(doc_id) if doc_id else None),
        "refs": summary.get("refs") or [],
        "body": summary.get("body") or [],
        "status": summary.get("status"),
        "evidence_tier": summary.get("evidence_tier"),
    }


def append_to_papers_js(record: dict, papers_js_path: str = "web/data/papers.js"):
    """Append a PAPERS record to the static papers.js file."""
    path = Path(papers_js_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("window.PAPERS = [];\n", encoding="utf-8")

    # Build the JS record string. NOTE: paper.html 渲染依赖 affiliations(署名行/元信息行
    # 都会读 p.affiliations),缺失会导致整个 record 模板抛错、记录页空白——故必须给默认值。
    _axis = (record.get("axis") or "mechanical")
    if _axis not in ("mechanical", "outcome", "coupled"):
        _axis = "mechanical"
    rec = {
        "id": record.get("id"),
        "call": record.get("call") or f"UP {record.get('id', '?')}",
        "doi": record.get("doi") or "—",
        "title": record.get("title") or "Untitled",
        "authors": record.get("authors") or ["(uploaded)"],
        "affiliations": record.get("affiliations") or [],
        "venue": record.get("venue") or "",
        "year": record.get("year"),
        "oa": bool(record.get("oa", False)),
        "has_data": bool(record.get("has_data", False)),
        "axis": _axis,
        "method": record.get("method") or "uploaded",
        "tier_mix": record.get("tier_mix") or {},
        "cites": record.get("cites") or 0,
        "downloads": 0,
        "readers": 0,
        "keywords": record.get("keywords") or [],
        "abstract": record.get("abstract") or "Record ingested via the upload pipeline.",
        "pdf_available": bool(record.get("pdf_available", True)),
        "pdf_url": record.get("pdf_url") or _pdf_url_for_doc(int(record.get("id") or 0)),
        "refs": record.get("refs") or [],
        "body": record.get("body") or [],
    }
    rec_json = json.dumps(rec, ensure_ascii=False, indent=2)

    content = path.read_text(encoding="utf-8")

    # 防重:若 papers.js 已存在同 id 记录(种子数据 `id: 1,` 或既往追加 `"id": 1,`),
    # 跳过追加,避免 record 页因重复 id 命中旧记录而显示陈旧内容。
    rid = rec.get("id")
    if rid is not None and re.search(rf'(?<![A-Za-z_])"?id"?\s*:\s*{rid}\b', content):
        logger.info("papers.js already has record id=%s — skip duplicate append", rid)
        return

    # Find the last "];" and insert before it
    insert_pos = content.rfind("];")
    if insert_pos == -1:
        logger.warning("Cannot find ]; in papers.js, skipping append")
        return

    # Check if array is empty or has existing entries.
    # 规范化:若 before 以逗号结尾(末元素本就带尾逗号),先去掉它,避免插入后变成
    # `},,` 双逗号——那会在 JS 数组里制造一个 undefined 空洞,导致 record 页渲染崩溃。
    before = content[:insert_pos].rstrip()
    if before.endswith(","):
        before = before[:-1].rstrip()
    if before.endswith("["):
        # Empty array
        new_content = before + "\n  " + rec_json + "\n];" + content[insert_pos + 2:]
    else:
        # Has entries — add exactly one separating comma
        new_content = before + ",\n  " + rec_json + "\n];" + content[insert_pos + 2:]

    path.write_text(new_content, encoding="utf-8")
    logger.info("Appended record id=%s to %s", record.get("id"), papers_js_path)


def _front_text(value: object, limit: int | None = None) -> str:
    text = "" if value is None else str(value)
    text = "".join(
        ch for ch in text if ch != "\x00" and (ord(ch) >= 32 or ch in "\n\t\r")
    )
    text = re.sub(r"\s+", " ", text).strip()
    if limit is not None and len(text) > limit:
        return text[: limit - 1].rstrip() + "..."
    return text


def _direction_label(direction: str | None) -> str:
    mapping = {
        "increase": "increases",
        "decrease": "decreases",
        "no_effect": "has no clear effect on",
        "mixed": "has mixed evidence for",
    }
    return mapping.get(str(direction or "").lower(), direction or "relates to")


def _axis_from_text(text: str) -> str:
    low = text.lower()
    if "outcome" in low or "heat" in low or "temperature" in low:
        return "coupled"
    return "mechanical"


# ---------------------------------------------------------------------------
# EvidenceNet 证据类型 → 是否「机制性」。
# 机制性证据(有方向/因果/通路/细胞器互作语义)才适合作为「潜在作用机制」推断的输入;
# detection_method(如「TMRM 是测膜电位的荧光法」)与 measurement_panel 属描述/方法陈述,
# 不表达机制,默认不参与关系页的潜在机制推断(见 relations.html 的过滤逻辑)。
# ---------------------------------------------------------------------------
_MECHANISTIC_EVIDENCE_TYPES: frozenset[str] = frozenset({
    "mechanism_pathway",
    "intervention_effect",
    "pathway_cellular_function_impact",
    "organelle_interaction_impact",
    "disease_association",
})
_DESCRIPTIVE_EVIDENCE_TYPES: frozenset[str] = frozenset({
    "detection_method",
    "measurement_panel",
})


def _claim_mechanistic(evidence_kinds: list[str]) -> bool | None:
    """据证据类型集合判定该 claim 是否机制性。

    返回 True / False;若没有任何可用的 evidence_type(旧库或未分级),返回 None
    交由前端用文本启发式兜底(避免把无类型信息的 claim 误杀)。
    """
    kinds = {k for k in evidence_kinds if k}
    if not kinds:
        return None
    if kinds & _MECHANISTIC_EVIDENCE_TYPES:
        return True
    if kinds <= _DESCRIPTIVE_EVIDENCE_TYPES:
        return False
    return None


def _claim_hit_payload(hit: object) -> dict[str, object]:
    statement = _front_text(getattr(hit, "statement", ""), 320)
    evidence = [
        {
            "document_id": int(ev.document_id),
            "title": _front_text(ev.title, 180),
            "year": int(ev.year or 2026),
            "doi": ev.doi,
            "section_path": _front_text(ev.section_path, 160),
            "tier": ev.tier,
            "weight": round(float(ev.weight or 0.0), 3),
            "source_span": _front_text(ev.source_span, 260),
            "evidence_type": getattr(ev, "evidence_type", None),
        }
        for ev in getattr(hit, "evidence", ())
    ]
    evidence_kinds = sorted({
        e["evidence_type"] for e in evidence if e.get("evidence_type")
    })
    return {
        "claim_id": f"C{int(hit.claim_id):04d}",
        "statement": statement,
        "subject": _front_text(getattr(hit, "subject", None), 120) or "subject",
        "outcome": _front_text(getattr(hit, "outcome", None), 120) or "outcome",
        "direction": _direction_label(getattr(hit, "direction", None)),
        "direction_raw": getattr(hit, "direction", None),
        "axis": _axis_from_text(
            " ".join([
                statement,
                getattr(hit, "subject", "") or "",
                getattr(hit, "outcome", "") or "",
            ])
        ),
        "aggregate_tier": getattr(hit, "aggregate_tier", None),
        "conflicted": bool(getattr(hit, "conflicted", False)),
        "config_version": getattr(hit, "config_version", None),
        "evidence_kinds": evidence_kinds,
        "mechanistic": _claim_mechanistic(evidence_kinds),
        "evidence": evidence,
    }


# ---------------------------------------------------------------------------
# 审核闸门(req 4):ingest 之后的文章默认 status="graded"(待审),
# 只有审核 approve 后才会被置为 "in_scope"。Browse / Search / Claims 仅展示
# 已审核入库(in_scope)的文档与其证据,未审核的不对外暴露。
# ---------------------------------------------------------------------------
_PUBLISHED_DOC_STATUSES: tuple[str, ...] = ("in_scope",)


def _published_document_ids(session) -> set[int]:
    """返回已审核入库(in_scope)的 document id 集合。"""
    from litkb.models.tables import Document

    rows = (
        session.query(Document.id)
        .filter(Document.status.in_(_PUBLISHED_DOC_STATUSES))
        .all()
    )
    return {int(r[0]) for r in rows}


def _claims_payload(*, query: str | None = None, limit: int | None = None) -> list[dict]:
    from litkb.models import get_engine, get_sessionmaker
    from litkb.retrieval.claims import search_claims

    engine = get_engine()
    sf = get_sessionmaker(engine)
    try:
        with sf() as session:
            # 审核闸门:仅返回已入库文档对应的 claim。
            published = _published_document_ids(session)
            return [
                _claim_hit_payload(hit)
                for hit in search_claims(
                    session,
                    query=query,
                    limit=limit,
                    restrict_document_ids=published,
                )
            ]
    finally:
        pass


def rebuild_claims_js(claims_js_path: str = "web/data/claims.js") -> int:
    """Rebuild static CLAIMS from the DB so approved ingest records show claims."""
    claims = _claims_payload()

    path = Path(claims_js_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "window.CLAIMS = "
        + json.dumps(claims, ensure_ascii=False, indent=2)
        + ";\n",
        encoding="utf-8",
    )
    logger.info("Rebuilt %s with %d claims", claims_js_path, len(claims))
    return len(claims)


# ---------------------------------------------------------------------------
# Feedback data storage (ratings / disputes / repair)
# ---------------------------------------------------------------------------

_DATA_PATCH_DIR = APP_ROOT / "data_patch"


def _ensure_patch_dir():
    _DATA_PATCH_DIR.mkdir(parents=True, exist_ok=True)


def _term_candidates_path() -> Path:
    """术语候选区 JSON 路径(glossary_candidates)。"""
    _ensure_patch_dir()
    return _DATA_PATCH_DIR / ir.TERM_CANDIDATES_FILE


def _review_queue_path() -> Path:
    """文档审核队列 JSON 路径(review_queue)。"""
    _ensure_patch_dir()
    return _DATA_PATCH_DIR / ir.REVIEW_QUEUE_FILE


def _review_action_log_path() -> Path:
    """Human review edit/action audit log path."""
    _ensure_patch_dir()
    return _DATA_PATCH_DIR / "review_action_log.jsonl"


def _append_review_action(entry: dict[str, Any]) -> None:
    entry = {**entry, "ts": datetime.now(UTC).isoformat()}
    with _review_action_log_path().open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read_review_action_log() -> list[dict[str, Any]]:
    path = _review_action_log_path()
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:  # noqa: BLE001
                out.append({"raw": line})
    return out


def _clean_review_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _claim_review_key(claim: dict[str, Any], index: int) -> str:
    raw = claim.get("claim_id", claim.get("id", index))
    return str(raw)


def _merge_review_claim_edits(
    item: dict[str, Any],
    claim_edits: list[dict[str, Any]],
    *,
    reviewer: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    claims = [dict(c) for c in (item.get("claims") or []) if isinstance(c, dict)]
    if not claim_edits:
        return claims, []

    by_key = {_claim_review_key(c, i): (i, c) for i, c in enumerate(claims)}
    audit: list[dict[str, Any]] = []

    for raw in claim_edits:
        if not isinstance(raw, dict):
            continue
        key = str(raw.get("claim_id", raw.get("id", "")))
        idx = raw.get("index")
        target_idx: int | None = None
        target: dict[str, Any] | None = None
        if key and key in by_key:
            target_idx, target = by_key[key]
        elif isinstance(idx, int) and 0 <= idx < len(claims):
            target_idx = idx
            target = claims[idx]
            key = _claim_review_key(target, idx)
        if target is None or target_idx is None:
            continue

        old_statement = _clean_review_text(target.get("statement"))
        new_statement = _clean_review_text(raw.get("statement"))
        if not new_statement or new_statement == old_statement:
            continue
        reason = _clean_review_text(raw.get("reason"))
        if not reason:
            raise HTTPException(400, "claim 修改后必须填写修改原因")

        edited_at = datetime.now(UTC).isoformat()
        target["statement"] = new_statement
        target["review_edit"] = {
            "reason": reason,
            "reviewer": reviewer,
            "edited_at": edited_at,
            "old_statement": old_statement,
        }
        audit.append({
            "type": "claim_edit",
            "item_id": item.get("id"),
            "doc_id": item.get("doc_id"),
            "claim_id": key,
            "index": target_idx,
            "old_statement": old_statement,
            "new_statement": new_statement,
            "reason": reason,
            "reviewer": reviewer,
        })

    return claims, audit


def _review_meta_for_doc(doc_id: int | str | None) -> dict[str, Any]:
    if doc_id is None:
        return {}
    try:
        items = ir.load_review_queue(_review_queue_path())
    except Exception:
        return {}
    matches = [x for x in items if str(x.get("doc_id")) == str(doc_id)]
    if not matches:
        return {}
    item = next((x for x in reversed(matches) if x.get("status") == "approved"), matches[-1])
    extra = item.get("extra") if isinstance(item.get("extra"), dict) else {}
    merged = {**item, **extra}
    keys = (
        "title", "authors", "affiliations", "venue", "year", "doi",
        "axis", "method", "keywords", "abstract",
    )
    return {k: merged.get(k) for k in keys if merged.get(k) not in (None, "", [])}


def _read_disputes() -> list[dict]:
    path = _DATA_PATCH_DIR / "disputes.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_disputes(disputes: list[dict]):
    _ensure_patch_dir()
    (_DATA_PATCH_DIR / "disputes.json").write_text(
        json.dumps(disputes, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _read_repair_history() -> list[dict]:
    path = _DATA_PATCH_DIR / "repair_history.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_repair_history(history: list[dict]):
    _ensure_patch_dir()
    (_DATA_PATCH_DIR / "repair_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _count_ratings() -> int:
    path = _DATA_PATCH_DIR / "ratings.jsonl"
    if not path.exists():
        return 0
    return sum(1 for _ in path.open())


# ---------------------------------------------------------------------------
# API 端点
# ---------------------------------------------------------------------------

async def _upload_pdf_to_supabase_storage(
    *,
    task_id: str,
    filename: str,
    content: bytes,
) -> str | None:
    """Upload the original PDF to Supabase Storage when production env is configured."""
    if not (SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY):
        return None
    import httpx

    # 用文件内容 sha256(与 Document.file_hash 一致)作确定性对象名,
    # 下载端可据 file_hash 反推 key,Render 重启后仍能从 Storage 取回。
    storage_key = f"{hashlib.sha256(content).hexdigest()}.pdf"
    object_path = quote(f"{SUPABASE_PDF_BUCKET}/{storage_key}", safe="/")
    url = f"{SUPABASE_URL}/storage/v1/object/{object_path}"
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/pdf",
        "x-upsert": "true",
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(url, headers=headers, content=content)
        resp.raise_for_status()
    return storage_key


def _storage_public_pdf_url(key: str) -> str:
    object_path = quote(f"{SUPABASE_PDF_BUCKET}/{key}", safe="/")
    return f"{SUPABASE_URL}/storage/v1/object/public/{object_path}"


async def _list_storage_pdf_by_prefix(prefix: str) -> str | None:
    """用 Storage list API 按前缀(如 PDF_001__)找真实对象名;需 service role key。"""
    if not (SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY):
        return None
    import httpx

    url = f"{SUPABASE_URL}/storage/v1/object/list/{SUPABASE_PDF_BUCKET}"
    headers = {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
    }
    body = {"prefix": "", "search": prefix, "limit": 100}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(url, headers=headers, json=body)
        if resp.status_code != 200:
            return None
        items = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Supabase Storage list failed: %s", exc)
        return None
    if not isinstance(items, list):
        return None
    for item in items:
        name = item.get("name") if isinstance(item, dict) else None
        if name and name.startswith(prefix):
            return name
    return None


async def _fetch_pdf_from_storage(info: dict) -> Path | None:
    """本地缺失时从 Supabase Storage 取原始 PDF,缓存到本地后返回路径。

    依次尝试:① PDF_NNN__标题.pdf(批量导入命名);② file_path 原文件名;
    ③ {file_hash}.pdf(Web 上传命名);④ 按 PDF_NNN__ 前缀列举真实名兜底。
    pdf-originals 桶为 public,直接走公开 URL 取对象。
    """
    if not SUPABASE_URL:
        return None
    import httpx

    doc_id = info["id"]
    cache_name = _safe_pdf_filename(doc_id, info.get("title"), info.get("file_path"))

    candidates = [cache_name]
    file_path = info.get("file_path")
    if file_path:
        base = Path(file_path).name
        if base and base not in candidates:
            candidates.append(base)
    if info.get("file_hash"):
        candidates.append(f"{info['file_hash']}.pdf")

    data = None
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        for key in candidates:
            try:
                resp = await client.get(_storage_public_pdf_url(key))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Storage GET %s failed: %s", key, exc)
                continue
            if resp.status_code == 200 and resp.content:
                data = resp.content
                break
        if data is None:
            listed = await _list_storage_pdf_by_prefix(f"PDF_{doc_id:03d}__")
            if listed:
                try:
                    resp = await client.get(_storage_public_pdf_url(listed))
                    if resp.status_code == 200 and resp.content:
                        data = resp.content
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Storage GET %s failed: %s", listed, exc)

    if data is None:
        return None
    LIBRARY_ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    dest = LIBRARY_ORIGINALS_DIR / cache_name
    try:
        dest.write_bytes(data)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to cache downloaded PDF: %s", exc)
        return None
    return dest.resolve()


@app.post("/api/upload", response_model=UploadResponse)
async def upload_pdf(
    _user: CurrentUser,
    file: UploadFile = UPLOAD_PDF_FILE,
    mode: str = Form("uncertain"),
    workflow: str = Form("litkb"),
):
    """上传 PDF,返回 task_id 用于后续追踪处理进度。

    ``mode``:
      - ``deterministic`` 确定性文档:人工确认相关 → 绕过相关性闸门,跑完整抽取链路;
      - ``uncertain`` 不确定性文档(默认):相关性闸门照常生效,领域外则只挖关键词候选。
    两种模式处理完都进"文档审核队列",不在 ingest 中直接入库。
    """
    original_filename = file.filename or ""
    if not original_filename.lower().endswith(".pdf"):
        raise HTTPException(400, "只接受 PDF 文件")

    mode = "deterministic" if str(mode).lower().startswith("det") else "uncertain"
    # 只保留 853 链路:无论前端传入什么,统一走 853(已移除 litkb classic ingest)。
    workflow = "853"

    content = await file.read()
    file_hash = hashlib.sha256(content).hexdigest()[:16]
    task_id = f"{file_hash}-{int(datetime.now(UTC).timestamp())}"

    upload_dir = DATA_ROOT / "uploads" / task_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = (upload_dir / "source.pdf").resolve()
    pdf_path.write_bytes(content)
    logger.info("Saved uploaded PDF for task %s: %s", task_id, pdf_path)

    storage_key = None
    try:
        storage_key = await _upload_pdf_to_supabase_storage(
            task_id=task_id,
            filename=original_filename,
            content=content,
        )
        if storage_key:
            logger.info(
                "uploaded original PDF to Supabase Storage %s/%s",
                SUPABASE_PDF_BUCKET,
                storage_key,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Supabase Storage upload skipped or failed: %s", exc)

    _new_task(task_id, original_filename, mode=mode, workflow=workflow)
    if storage_key:
        _tasks[task_id]["storage"] = {
            "bucket": SUPABASE_PDF_BUCKET,
            "key": storage_key,
        }
    asyncio.create_task(_run_pipeline(task_id, pdf_path.resolve(), mode=mode, workflow=workflow))

    return UploadResponse(
        task_id=task_id,
        filename=original_filename,
        message=(
            f"PDF 已接收({'853' if workflow == '853' else 'litkb'} workflow, "
            f"{'确定性' if mode == 'deterministic' else '不确定性'}模式),处理已启动"
        ),
    )


@app.get("/api/process/{task_id}")
async def process_sse(task_id: str):
    """SSE 端点:实时推送处理阶段状态变化。"""
    if task_id not in _tasks:
        raise HTTPException(404, "任务不存在")

    async def event_stream():
        prev_snapshot = ""
        while True:
            task = _tasks.get(task_id)
            if not task:
                break

            snapshot = json.dumps({
                "task_id": task["task_id"],
                "status": task["status"],
                "current_stage": task["current_stage"],
                "stages": task["stages"],
                "doc_id": task["doc_id"],
                "error": task["error"],
                "stage_detail": task.get("stage_detail"),
            }, ensure_ascii=False)

            if snapshot != prev_snapshot:
                yield f"data: {snapshot}\n\n"
                prev_snapshot = snapshot

            if task["status"] in ("done", "error", "confirmed"):
                final = json.dumps({
                    "task_id": task["task_id"],
                    "status": task["status"],
                    "stages": task["stages"],
                    "doc_id": task["doc_id"],
                    "result": task.get("result"),
                    "error": task["error"],
                }, ensure_ascii=False)
                yield f"data: {final}\n\n"
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/status/{task_id}", response_model=TaskStatus)
async def get_status(task_id: str, _user: CurrentUser):
    """轮询查看处理状态。"""
    task = _tasks.get(task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    return TaskStatus(
        task_id=task["task_id"],
        filename=task["filename"],
        status=task["status"],
        current_stage=task["current_stage"],
        stages=task["stages"],
        doc_id=task["doc_id"],
        result=task.get("result"),
        error=task["error"],
    )


@app.post("/api/confirm/{task_id}", response_model=ConfirmResponse)
async def confirm_ingest(task_id: str, _user: CurrentUser):
    """确认处理结果,将文档标记为正式入库,并追写 papers.js。"""
    task = _tasks.get(task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    if task["status"] != "done":
        raise HTTPException(400, f"任务状态为 {task['status']},只有 done 才可确认")

    doc_id = task.get("doc_id")
    result = task.get("result") or {}

    if doc_id:
        def _confirm():
            from litkb.models import get_engine, get_sessionmaker
            from litkb.models.tables import Document

            engine = get_engine()
            sf = get_sessionmaker(engine)
            try:
                with sf() as session:
                    doc = session.get(Document, doc_id)
                    if doc:
                        doc.status = "in_scope"
                        session.commit()
            finally:
                pass

        await asyncio.to_thread(_confirm)

        # Write to papers.js so BROWSE page can see it immediately
        try:
            append_to_papers_js(result)
            rebuild_claims_js()
        except Exception as exc:
            logger.warning("Failed to refresh frontend snapshot: %s", exc)

    task["status"] = "confirmed"
    return ConfirmResponse(
        task_id=task_id,
        doc_id=doc_id,
        status="confirmed",
        message="文档已确认入库",
        result=result,
    )


@app.get("/api/documents")
async def list_documents(
    _user: CurrentUser,
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """列出已审核入库的文档(仅 in_scope;ingest 后未审核的不在此显示)。"""
    def _run():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Document

        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                docs = (
                    session.query(Document)
                    .filter(Document.status.in_(_PUBLISHED_DOC_STATUSES))
                    .order_by(Document.id.desc())
                    .offset(offset)
                    .limit(limit)
                    .all()
                )
                return [int(d.id) for d in docs]
        finally:
            pass

    try:
        doc_ids = await asyncio.to_thread(_run)
        summaries = [
            await _get_document_summary(doc_id, extra_meta=_review_meta_for_doc(doc_id))
            for doc_id in doc_ids
        ]
        return [_paper_payload(s) for s in summaries if not s.get("error")]
    except Exception:
        return []


def _chunk_sections_for_frontend(chunks: list[object]) -> list[dict[str, object]]:
    """Group ordered chunk rows into reading-room sections."""
    sections: list[dict[str, object]] = []
    for chunk in chunks:
        text = _front_text(getattr(chunk, "text", ""))
        if not text:
            continue
        heading = _front_text(getattr(chunk, "section_path", ""), 160) or (
            f"Chunk {getattr(chunk, 'order', len(sections)) + 1}"
        )
        if sections and sections[-1]["h"] == heading:
            paras = sections[-1]["paras"]
            if isinstance(paras, list):
                paras.append(text)
        else:
            sections.append({
                "sn": str(len(sections) + 1),
                "h": heading,
                "paras": [text],
            })
    return sections


@app.get("/api/document/{doc_id}")
async def get_document_detail(doc_id: int, _user: CurrentUser):
    """Return a full reading-room payload for one document."""

    def _run_body():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Chunk, Document

        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                doc = session.get(Document, doc_id)
                if not doc:
                    raise HTTPException(404, "Document not found")
                chunks = list(
                    session.query(Chunk)
                    .filter(Chunk.document_id == doc_id)
                    .order_by(Chunk.order)
                    .all()
                )
                return _chunk_sections_for_frontend(chunks)
        finally:
            pass

    summary = await _get_document_summary(doc_id, extra_meta=_review_meta_for_doc(doc_id))
    if summary.get("error"):
        raise HTTPException(404, summary["error"])
    body = await asyncio.to_thread(_run_body)
    return {
        **_paper_payload(summary),
        "raw_status": summary.get("status"),
        "body": body,
        "body_count": len(body),
    }


@app.get("/api/claims")
async def api_claims(
    _user: CurrentUser,
    q: str | None = Query(None),
    limit: int = Query(3000, ge=1, le=10000),
):
    """Return claim records with evidence links from Postgres."""
    return await asyncio.to_thread(_claims_payload, query=q, limit=limit)


@app.get("/api/search")
async def api_search(
    _user: CurrentUser,
    q: str = Query(""),
    limit: int = Query(50, ge=1, le=200),
):
    """Lightweight backend search for frontend pages."""
    query = q.strip()
    docs = await list_documents(limit=limit, offset=0, _user=_user)
    if query:
        low = query.lower()
        docs = [
            d for d in docs
            if low in " ".join([
                str(d.get("title") or ""),
                " ".join(map(str, d.get("authors") or [])),
                str(d.get("abstract") or ""),
                " ".join(map(str, d.get("keywords") or [])),
                str(d.get("doi") or ""),
            ]).lower()
        ]
    claims = await asyncio.to_thread(_claims_payload, query=query or None, limit=limit)
    return {"documents": docs[:limit], "claims": claims[:limit]}


@app.get("/api/document/{doc_id}/pdf")
async def get_document_pdf(doc_id: int):
    """返回文档原始 PDF;本地磁盘没有时回退到 Supabase Storage。"""

    def _load():
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Document

        engine = get_engine()
        sf = get_sessionmaker(engine)
        with sf() as session:
            doc = session.get(Document, doc_id)
            if not doc:
                return None
            return {
                "id": int(doc.id),
                "file_path": doc.file_path,
                "file_hash": doc.file_hash,
                "title": doc.title,
            }

    info = await asyncio.to_thread(_load)
    if info is None:
        raise HTTPException(404, "Document not found")

    pdf_path = _resolve_doc_pdf_path(info["file_path"], info["id"], info["title"])
    if not (pdf_path and pdf_path.exists()):
        # 本地没有(如 Render 重启后磁盘清空)→ 从 Supabase Storage 拉回
        pdf_path = await _fetch_pdf_from_storage(info)
    if not (pdf_path and pdf_path.exists()):
        raise HTTPException(404, "Source PDF not found")

    filename = _safe_pdf_filename(info["id"], info["title"], info["file_path"])
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        headers={
            "Cache-Control": "no-store, max-age=0",
            "Content-Disposition": f'inline; filename="{filename}"',
        },
    )


@app.get("/api/stages")
async def get_stages():
    """返回 pipeline 阶段定义(前端用来渲染进度条)。"""
    return STAGES


@app.get("/api/dbcheck")
async def db_check():
    """临时诊断端点:验证后端能否连上数据库。排查完后请删除本路由。

    浏览器直接访问 /api/dbcheck:
      {"ok": true}                      → 后端能连上数据库
      {"ok": false, "error": "..."}     → 连不上,error 是真实原因
    """
    def _probe() -> str:
        from sqlalchemy import text

        from litkb.models import get_engine

        eng = get_engine()
        url = eng.url.render_as_string(hide_password=True)
        with eng.connect() as conn:
            conn.execute(text("select 1"))
        return url

    try:
        url = await asyncio.to_thread(_probe)
        return {"ok": True, "url": url}
    except Exception as exc:  # noqa: BLE001 — 诊断用,需要把真实异常回传
        # 即使连不上,也报告 engine 实际用的 URL(密码已隐藏),
        # 便于判断进程是否真的读到了 LITKB_DB_URL,还是回退到了 localhost 默认值。
        url = "?"
        try:
            from litkb.models import get_engine

            url = get_engine().url.render_as_string(hide_password=True)
        except Exception:  # noqa: BLE001
            pass
        msg = str(exc)
        try:
            from litkb.settings import get_settings

            raw = get_settings().db_url
            if raw:
                msg = msg.replace(raw, "<db_url>")
        except Exception:  # noqa: BLE001
            pass
        return {"ok": False, "url": url, "error": f"{type(exc).__name__}: {msg[:500]}"}


# ---------------------------------------------------------------------------
# Feedback endpoints (ratings / disputes / repair)
# ---------------------------------------------------------------------------

@app.post("/api/ratings")
async def submit_rating(request: Request, _user: CurrentUser):
    """Accept a rating from the reader ASK panel."""
    body = await request.json()
    _ensure_patch_dir()
    entry = {**body, "ts": datetime.now(UTC).isoformat()}
    with open(_DATA_PATCH_DIR / "ratings.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"ok": True}


@app.post("/api/disputes")
async def submit_dispute(request: Request, _user: CurrentUser):
    """Accept a refutation / error report from the reader."""
    body = await request.json()
    disputes = _read_disputes()
    entry = {
        "id": f"D-{len(disputes)+1:04d}",
        "type": body.get("type", "other"),
        "description": body.get("description", ""),
        "question": body.get("question", ""),
        "answer": body.get("answer", ""),
        "status": "pending",
        "ts": datetime.now(UTC).isoformat(),
    }
    disputes.append(entry)
    _write_disputes(disputes)
    return {"ok": True, "dispute_id": entry["id"]}


@app.get("/api/repair/status")
async def repair_status(_user: CurrentUser):
    """Return maintenance queue statistics."""
    disputes = _read_disputes()
    history = _read_repair_history()
    pending = [d for d in disputes if d.get("status") == "pending"]
    return {
        "pending_count": len(pending),
        "total_ratings": _count_ratings(),
        "repaired_count": len(history),
        "disputes": disputes,
        "history": history[-20:],
    }


@app.post("/api/repair/run")
async def run_repair(_user: CurrentUser):
    """Process all pending disputes."""
    disputes = _read_disputes()
    history = _read_repair_history()
    repaired = 0

    for d in disputes:
        if d.get("status") != "pending":
            continue
        d["status"] = "repaired"
        d["repaired_at"] = datetime.now(UTC).isoformat()
        history.append({
            "dispute_id": d["id"],
            "type": d.get("type"),
            "action": "reviewed_and_flagged",
            "ts": datetime.now(UTC).isoformat(),
        })
        repaired += 1

    _write_disputes(disputes)
    _write_repair_history(history)
    return {"ok": True, "repaired": repaired}


# ---------------------------------------------------------------------------
# 审核闸口 API(文档审核队列 + 词典候选区)
# ---------------------------------------------------------------------------
# ingest 处理完的文档进"文档审核队列"(不直接入库);抽取出的候选词进"候选区"。
# 审核页:① 文档审核 → 批准入库(写 papers.js + 标 in_scope)/ 驳回;
#         ② 词典候选 → 批准写回 domains/<pack>/glossary.yaml / 编辑 / 驳回。

@app.get("/api/review/stats")
async def review_stats(_user: CurrentUser):
    """审核页头部计数。"""
    return ir.review_stats(
        review_queue_path=_review_queue_path(),
        candidates_path=_term_candidates_path(),
    )


@app.get("/api/review/queue")
async def review_queue(
    _user: CurrentUser,
    status: str = Query("pending"),
    include_resolved: bool = Query(False),
):
    """文档审核队列。默认只返回 pending;include_resolved=1 返回全部。"""
    items = ir.load_review_queue(_review_queue_path())
    items = list(reversed(items))  # 新的在前
    if not include_resolved:
        items = [it for it in items if it.get("status") == status]
    return items


@app.get("/api/review/export")
async def review_export(_user: CurrentUser):
    """Download a JSON audit bundle for the review desk."""
    payload = {
        "exported_at": datetime.now(UTC).isoformat(),
        "stats": ir.review_stats(
            review_queue_path=_review_queue_path(),
            candidates_path=_term_candidates_path(),
        ),
        "review_queue": ir.load_review_queue(_review_queue_path()),
        "term_candidates": ir.load_term_candidates(_term_candidates_path()),
        "action_log": _read_review_action_log(),
    }
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return Response(
        json.dumps(payload, ensure_ascii=False, indent=2),
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="litkb-review-export-{stamp}.json"',
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/review/document/{item_id}")
async def review_document(
    item_id: str,
    request: Request,
    _user: CurrentUser,
):
    """对一篇待审文档裁决,可在批准前人工编辑内容。

    body: ``{"action": "approve"|"reject", "reviewer": str, "note": str, "edits": {...}}``
      - ``edits`` 可含:title / authors[] / affiliations[] / venue / year / doi / axis /
        method / keywords[] / abstract —— 这些字段正是 record 页(paper.html)渲染所用。
      - approve → 标 Document.status=in_scope(尽力)+ 追写 papers.js + 队列项 approved;
      - reject  → 标 Document.status=out_of_scope(尽力)+ 队列项 rejected。
    """
    body = await request.json()
    action = str(body.get("action", "")).lower()
    reviewer = body.get("reviewer")
    note = body.get("note")
    edits = body.get("edits") or {}
    claim_edits = body.get("claim_edits") or []
    if action not in ("approve", "reject"):
        raise HTTPException(400, "action 必须是 approve / reject")

    items = ir.load_review_queue(_review_queue_path())
    item = next((x for x in items if x.get("id") == item_id), None)
    if item is None:
        raise HTTPException(404, "审核项不存在")
    doc_id = item.get("doc_id")

    new_status_doc = "in_scope" if action == "approve" else "out_of_scope"

    # 合并编辑值(仅覆盖非空),作为最终入库内容
    _EDITABLE = ("title", "authors", "affiliations", "venue", "year",
                 "doi", "axis", "method", "keywords", "abstract")
    merged = dict(item)
    for k in _EDITABLE:
        if k in edits and edits[k] is not None:
            merged[k] = edits[k]
    merged_claims, claim_audit = _merge_review_claim_edits(
        item,
        claim_edits if isinstance(claim_edits, list) else [],
        reviewer=reviewer,
    )
    if claim_audit:
        merged["claims"] = merged_claims
        merged["claims_count"] = len(merged_claims)

    field_audit: list[dict[str, Any]] = []
    for k in _EDITABLE:
        if k not in edits or edits[k] is None:
            continue
        old_value = item.get(k)
        new_value = merged.get(k)
        if old_value != new_value:
            field_audit.append({
                "type": "field_edit",
                "item_id": item.get("id"),
                "doc_id": doc_id,
                "field": k,
                "old_value": old_value,
                "new_value": new_value,
                "reviewer": reviewer,
            })

    def _apply_db():
        if not doc_id:
            return
        from litkb.models import get_engine, get_sessionmaker
        from litkb.models.tables import Chunk, Claim, Document

        engine = get_engine()
        sf = get_sessionmaker(engine)
        try:
            with sf() as session:
                doc = session.get(Document, doc_id)
                if doc:
                    doc.status = new_status_doc
                    # 尽力把编辑后的核心元数据回写到 DB(列不存在则忽略)
                    if action == "approve":
                        for col in ("title", "doi", "year"):
                            if col in edits and edits[col] is not None and hasattr(doc, col):
                                try:
                                    setattr(doc, col, edits[col])
                                except Exception:  # noqa: BLE001
                                    pass
                        abstract = str(merged.get("abstract") or "").strip()
                        if abstract:
                            chunk = (
                                session.query(Chunk)
                                .filter(Chunk.document_id == doc_id)
                                .filter(Chunk.section_path == "Abstract")
                                .first()
                            )
                            if chunk:
                                chunk.text = abstract
                                chunk.token_count = max(1, len(abstract.split()))
                            else:
                                session.add(Chunk(
                                    document_id=doc_id,
                                    section_path="Abstract",
                                    text=abstract,
                                    token_count=max(1, len(abstract.split())),
                                    order=-1,
                                ))
                        for change in claim_audit:
                            try:
                                claim_id = int(str(change.get("claim_id")))
                            except Exception:
                                continue
                            claim = session.get(Claim, claim_id)
                            if claim:
                                claim.statement = str(change.get("new_statement") or "").strip()
                    session.commit()
        finally:
            pass

    # 尽力更新 DB 状态(无 DB 时跳过,不影响审核闸口的文件态)
    try:
        await asyncio.to_thread(_apply_db)
    except Exception as exc:  # noqa: BLE001
        logger.warning("review_document DB update skipped: %s", exc)

    if action == "approve":
        # 用「编辑后」字段追写 papers.js,让 record 页 / BROWSE 立即正确显示
        try:
            append_to_papers_js(
                {
                    "id": doc_id,
                    "doi": merged.get("doi"),
                    "title": merged.get("title"),
                    "authors": merged.get("authors"),
                    "affiliations": merged.get("affiliations"),
                    "venue": merged.get("venue"),
                    "year": merged.get("year"),
                    "axis": merged.get("axis"),
                    "method": merged.get("method"),
                    "tier_mix": merged.get("tier_mix"),
                    "keywords": merged.get("keywords"),
                    "abstract": merged.get("abstract"),
                }
            )
            rebuild_claims_js()
        except Exception as exc:  # noqa: BLE001
            logger.warning("frontend snapshot refresh failed: %s", exc)

    # 把编辑值并入队列项留痕,并置状态
    extra = {k: merged[k] for k in _EDITABLE if k in edits and edits[k] is not None} \
        if action == "approve" else {}
    if claim_audit:
        extra["claims"] = merged_claims
        extra["claims_count"] = len(merged_claims)
        prev_changes = item.get("review_changes")
        if not isinstance(prev_changes, list):
            prev_changes = []
        extra["review_changes"] = [*prev_changes, *claim_audit]
    if not extra:
        extra = None
    updated = ir.set_review_status(
        _review_queue_path(), item_id,
        "approved" if action == "approve" else "rejected",
        reviewer=reviewer, note=note, extra=extra,
    )
    for entry in [*field_audit, *claim_audit]:
        _append_review_action(entry)
    _append_review_action({
        "type": "document_review",
        "item_id": item_id,
        "doc_id": doc_id,
        "action": action,
        "reviewer": reviewer,
        "note": note,
        "field_edit_count": len(field_audit),
        "claim_edit_count": len(claim_audit),
    })
    return {
        "ok": True,
        "item": updated,
        "doc_status": new_status_doc,
        "record_id": doc_id,
        "claim_edit_count": len(claim_audit),
    }


def _extract_json_object(text: str) -> object | None:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I).strip()
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return None
    first = min(starts)
    last = max(s.rfind("}"), s.rfind("]"))
    if last <= first:
        return None
    try:
        return json.loads(s[first:last + 1])
    except Exception:
        return None


@app.post("/api/llm/complete")
async def llm_complete(request: LLMCompleteRequest, _user: CurrentUser):
    """Server-side OpenAI-compatible completion proxy for local UI pages."""
    from litkb.llm import LLMRequest

    client, provider = _build_llm_client()
    if client is None:
        raise HTTPException(400, "LITKB_LLM_API_KEY is not configured on the server")
    try:
        req = LLMRequest(
            messages=request.messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            json_mode=request.json_mode,
        )
        resp = await asyncio.to_thread(client.complete, req)
        parsed = _extract_json_object(resp.content) if request.json_mode else None
        return {
            "content": resp.content,
            "json": parsed,
            "model": resp.model,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
        }
    finally:
        if provider is not None:
            try:
                provider.close()
            except Exception:
                pass


@app.get("/api/glossary/candidates")
async def glossary_candidates(
    _user: CurrentUser,
    status: str = Query("pending"),
    include_resolved: bool = Query(False),
):
    """词典候选区。默认只返回 pending;include_resolved=1 返回全部。"""
    items = ir.load_term_candidates(_term_candidates_path())
    items = list(reversed(items))
    if not include_resolved:
        items = [it for it in items if it.get("status") == status]
    return items


@app.post("/api/glossary/candidates/{candidate_id}")
async def review_glossary_candidate(
    candidate_id: str,
    request: Request,
    _user: CurrentUser,
):
    """对一条术语候选裁决。

    body: ``{"action": "approve"|"reject", "canonical", "category", "aliases", "weight",
             "reviewer", "note"}``
      - approve → 写回 domains/<pack>/glossary.yaml(version +1)+ 候选 approved;
        可带 canonical/category/aliases/weight 覆盖(编辑后批准);
      - reject  → 候选 rejected。
    """
    body = await request.json()
    action = str(body.get("action", "")).lower()
    reviewer = body.get("reviewer")
    note = body.get("note")
    if action not in ("approve", "reject"):
        raise HTTPException(400, "action 必须是 approve / reject")

    cands_path = _term_candidates_path()

    if action == "reject":
        try:
            cand = ir.set_candidate_status(cands_path, candidate_id, "rejected",
                                           reviewer=reviewer, note=note)
        except KeyError as exc:
            raise HTTPException(404, "候选不存在") from exc
        return {"ok": True, "candidate": cand}

    # approve → 写回正式词典(domains/example,可经 LITKB_DOMAIN 改)
    overrides = {
        k: body[k]
        for k in ("canonical", "category", "aliases", "weight")
        if k in body and body[k] is not None
    }
    try:
        result = await asyncio.to_thread(
            ir.approve_term_candidate,
            cands_path, DEFAULT_DOMAIN, candidate_id,
            reviewer=reviewer, note=note, overrides=overrides,
        )
    except KeyError as exc:
        raise HTTPException(404, "候选不存在") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"写回词典失败: {exc}") from exc
    return result


# ---------------------------------------------------------------------------
# 危险操作:清空文献库内容(保留表结构 / 仅删数据)
# req: settings 页「一键删除」→ 用户键入指定确认语句 → 清空全部业务表的行,
# 但 **不** DROP TABLE(数据结构表保留)。同时清理内容寻址文件、审核/术语队列与前端快照。
# ---------------------------------------------------------------------------
RESET_CONFIRM_PHRASE = "DELETE ALL CONTENT"

# 删除顺序:子表先于父表(即便 SQLite 默认不强制 FK,显式安全顺序对 PostgreSQL 也成立)。
# 不含 self-FK 连坐问题:整表清空后无残留行可指向。
_RESET_TABLE_ORDER = (
    "EvidenceLink",
    "ReviewRecord",
    "FeedbackEvent",
    "Extraction",
    "Chunk",
    "Claim",
    "Entity",
    "Document",
    "PipelineRun",
)


@app.post("/api/library/reset")
async def reset_library(request: Request, _user: CurrentUser):
    """清空整库内容,但保留表结构(不 DROP TABLE / 不改 schema)。

    body: ``{"confirm": "DELETE ALL CONTENT"}`` —— 必须与 RESET_CONFIRM_PHRASE 完全一致,
    否则 400。这是不可逆操作。

    动作(逐项尽力,互不阻塞):
      1) 清空 9 张业务表的全部行(child→parent 顺序,DELETE 而非 DROP);
      2) 清空上传 PDF、原始 PDF、853 处理输出、内容寻址文件库和处理日志(保留目录);
      3) 清空审核队列 / 术语候选 / review action log / 评分 / 申诉等 data_patch 内容文件(保留目录);
      4) 重置前端快照 ``web/data/papers.js`` / ``claims.js`` 为空数组;
      5) 清空 LLM 缓存(若有)。
    """
    import shutil

    body = await request.json()
    confirm = str(body.get("confirm", ""))
    if confirm != RESET_CONFIRM_PHRASE:
        raise HTTPException(
            400,
            f'确认语句不匹配。请在请求体 confirm 字段中精确填写:"{RESET_CONFIRM_PHRASE}"',
        )

    report: dict[str, Any] = {"deleted_rows": {}, "cleared": [], "warnings": []}

    def _clear_dir_contents(path: Path, label: str) -> None:
        path = path.resolve()
        safe_roots = (
            DATA_ROOT.resolve(),
            _DATA_PATCH_DIR.resolve(),
        )
        if not any(path == root or path.is_relative_to(root) for root in safe_roots):
            report["warnings"].append(f"skip unsafe clear path: {path}")
            return
        path.mkdir(parents=True, exist_ok=True)
        for child in path.iterdir():
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except FileNotFoundError:
                    pass
        report["cleared"].append(label)

    def _unlink_file(path: Path, label: str) -> None:
        path = path.resolve()
        safe_roots = (
            DATA_ROOT.resolve(),
            _DATA_PATCH_DIR.resolve(),
            (APP_ROOT / "web" / "data").resolve(),
        )
        if not any(path == root or path.is_relative_to(root) for root in safe_roots):
            report["warnings"].append(f"skip unsafe file path: {path}")
            return
        if path.exists():
            path.unlink()
            report["cleared"].append(label)

    # 1) 清空业务表(保留结构)
    def _wipe_tables() -> dict[str, int]:
        from sqlalchemy import text as _sa_text

        from litkb.models import get_engine, get_sessionmaker
        from litkb.models import tables as _t

        engine = get_engine()
        sf = get_sessionmaker(engine)
        counts: dict[str, int] = {}
        with sf() as session:
            # SQLite:临时关闭 FK,避免 self-FK / 顺序在个别配置下报错;PostgreSQL 忽略此 PRAGMA。
            try:
                if engine.dialect.name == "sqlite":
                    session.execute(_sa_text("PRAGMA foreign_keys=OFF"))
            except Exception:  # noqa: BLE001
                pass
            for cls_name in _RESET_TABLE_ORDER:
                model = getattr(_t, cls_name, None)
                if model is None:
                    continue
                try:
                    n = session.query(model).delete(synchronize_session=False)
                    counts[model.__tablename__] = int(n or 0)
                except Exception as exc:  # noqa: BLE001
                    counts[model.__tablename__] = -1
                    logger.warning("reset: wipe %s failed: %s", cls_name, exc)
            session.commit()
            try:
                if engine.dialect.name == "sqlite":
                    session.execute(_sa_text("PRAGMA foreign_keys=ON"))
            except Exception:  # noqa: BLE001
                pass
        return counts

    try:
        report["deleted_rows"] = await asyncio.to_thread(_wipe_tables)
    except Exception as exc:  # noqa: BLE001
        report["warnings"].append(f"数据库清空失败(已保留结构):{type(exc).__name__}: {exc}")
        logger.warning("reset_library DB wipe skipped: %s", exc)

    # 2) Runtime files: uploaded PDFs, copied originals, 853 stage outputs, and logs.
    try:
        from litkb.settings import get_settings

        data_dir = Path(get_settings().data_dir)
        runtime_dirs = (
            (DATA_ROOT / "uploads", "data/uploads/"),
            (DATA_ROOT / "853-runs", "data/853-runs/"),
            (DATA_ROOT / "library" / "originals", "data/library/originals/"),
            (DATA_ROOT / "store", "data/store/"),
            (data_dir / "store", "store/"),
        )
        seen_dirs: set[Path] = set()
        for path, label in runtime_dirs:
            rp = path.resolve()
            if rp in seen_dirs:
                continue
            seen_dirs.add(rp)
            _clear_dir_contents(path, label)
        for pattern in ("*.log", "*.jsonl", "*.tmp"):
            for fp in DATA_ROOT.glob(pattern):
                if fp.name.startswith("litkb.db"):
                    continue
                _unlink_file(fp, f"data/{fp.name}")
    except Exception as exc:  # noqa: BLE001
        report["warnings"].append(f"runtime files cleanup failed:{exc}")

    # 3) data_patch content files: queues, candidates, review action log, ratings, disputes.
    try:
        _ensure_patch_dir()
        _clear_dir_contents(_DATA_PATCH_DIR, "data_patch/")
    except Exception as exc:  # noqa: BLE001
        report["warnings"].append(f"data_patch 清理失败:{exc}")

    # 4) 前端快照重置为空数组(BROWSE/RECORD/RELATIONS 立即变空)
    for rel, var in (("web/data/papers.js", "PAPERS"), ("web/data/claims.js", "CLAIMS")):
        try:
            p = APP_ROOT / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"window.{var} = [];\n", encoding="utf-8")
            report["cleared"].append(rel)
        except Exception as exc:  # noqa: BLE001
            report["warnings"].append(f"{rel} 重置失败:{exc}")

    # 5) LLM 缓存(可选,best-effort)
    try:
        from litkb.settings import get_settings

        cache_dir = get_settings().llm_cache_dir
        if cache_dir and Path(cache_dir).exists():
            shutil.rmtree(Path(cache_dir), ignore_errors=True)
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            report["cleared"].append("llm_cache/")
    except Exception as exc:  # noqa: BLE001
        report["warnings"].append(f"llm_cache 清理失败:{exc}")

    total = sum(v for v in report["deleted_rows"].values() if isinstance(v, int) and v > 0)
    report["ok"] = True
    report["total_rows_deleted"] = total
    logger.warning(
        "library reset by user=%s: %d rows deleted, cleared=%s",
        (_user or {}).get("username", "?"), total, report["cleared"],
    )
    return report


# ---------------------------------------------------------------------------
# 静态文件 (开发用;生产用 nginx / Cloudflare Pages)
# ---------------------------------------------------------------------------

app.mount("/", StaticFiles(directory="web", html=True), name="web")
