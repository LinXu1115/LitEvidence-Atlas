"""litkb.ingest_review —— 在线 ingest 的"两种上传模式 + 审核闸口"的领域无关核心逻辑。

本模块刻意**不依赖 sqlalchemy / fastapi**(只用 stdlib + pyyaml),因此既能被 ``server.py``
封装为 HTTP 接口,也能脱离数据库与 Web 框架被离线单测覆盖。承载三件事:

1. **关键词候选挖掘**:把 LLM 抽取的 keywords 与正文高频词(DF 差分)合成"候选池",
   并剔除已在 glossary 的词与停用词(:func:`build_candidate_pool`)。
2. **"稳定术语?"审阅**:构造一个比"是不是 xxx 领域词"更严的提示词
   (:func:`build_judge_prompt`),并稳健解析 LLM 返回的 JSON 判定(:func:`parse_term_judgments`)。
3. **两个 JSON 文件存储 + 词典写回**:
   - *术语候选区*(``glossary_candidates``):抽取出的词先落这里,等人审。
   - *文档审核队列*(``review_queue``):ingest 处理完的文档先入此队列,等人审,
     **不在 ingest 中直接入库**。
   - 批准术语候选 → 写回 ``domains/<pack>/glossary.yaml`` 并把该配置 version +1。

设计底线沿用架构文档 §6 Tip 5:**反馈不自动改系统,一切经"候选 → 人批 → 版本号 +1"。**
"确定性上传"只是让人工绕过"相关性闸门"(out_of_scope 阻断),**并不绕过"词典闸门"**——
新词仍要在审核页批准后才进正式 glossary。LLM 会误判短词 / 缩写 / 实验对象 / 普通材料名,
直接写入会污染词典,故一律先进候选区。

领域无关:本模块不认识任何具体领域词;领域信息(领域名、glossary 内容)全部来自
``domains/`` 配置包,与 ``litkb/`` 核心代码解耦(架构文档 §1)。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# 分词与停用词(与 litkb.feedback.terms 同源;此处自带一份以保持本模块零重依赖)
# ---------------------------------------------------------------------------

#: 英文单词(含连字符)或中文 2+ 连续字;小写化在调用处完成。
_TOKEN_RE = re.compile(r"[a-z][a-z\-]{2,}|[\u4e00-\u9fff]{2,}")

#: 极少量通用停用词;领域停用词应放 domains/ 配置,核心不写死领域词。
_DEFAULT_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "this", "that", "from", "are", "was",
        "were", "has", "have", "study", "studies", "paper", "based", "using",
        "results", "result", "method", "methods", "analysis", "data", "show",
        "shows", "shown", "these", "their", "which", "when", "between", "such",
        "also", "here", "than", "into", "more", "most", "can", "may", "our",
        "fig", "figure", "table", "section", "however", "thus", "therefore",
    }
)

#: 候选术语区文件名 / 审核队列文件名(server.py 在其 data_patch 目录下使用)。
TERM_CANDIDATES_FILE = "glossary_candidates.json"
REVIEW_QUEUE_FILE = "review_queue.json"

#: 候选词在批准前的占位权重与类别(维护者批准时可改)。
DEFAULT_TERM_WEIGHT = 0.5
DEFAULT_TERM_CATEGORY = "candidate"


def tokenize(text: str | None) -> list[str]:
    """小写化后抽词(英文词 / 中文 2+ 字),返回出现顺序的 token 列表。"""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def normalize_term(term: str | None) -> str:
    """术语规整:去首尾空白 + 折叠内部空白(用于去重比较,不改大小写)。"""
    return re.sub(r"\s+", " ", (term or "").strip())


# ---------------------------------------------------------------------------
# 领域元信息 / 既有 glossary 读取(直接读 YAML,不经 pydantic 校验,保持轻量)
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def domain_label(pack_dir: str | Path, *, fallback: str = "this domain") -> str:
    """从 ``domain.yaml`` 读人类可读的领域名(供审阅提示词);缺失时回退。"""
    data = _load_yaml(Path(pack_dir) / "domain.yaml")
    return str(data.get("description") or data.get("name") or fallback)


def glossary_terms_lower(pack_dir: str | Path) -> set[str]:
    """读 ``glossary.yaml``,返回 {canonical ∪ aliases} 的**小写**集合(用于过滤已知词)。"""
    data = _load_yaml(Path(pack_dir) / "glossary.yaml")
    out: set[str] = set()
    for term in data.get("terms", []) or []:
        canon = term.get("canonical")
        if canon:
            out.add(normalize_term(canon).lower())
        for alias in term.get("aliases", []) or []:
            if alias:
                out.add(normalize_term(alias).lower())
    return out


# ---------------------------------------------------------------------------
# 候选池构造(LLM keywords + 正文 DF 高频词,剔除已知词/停用词)
# ---------------------------------------------------------------------------

def build_candidate_pool(
    *,
    title: str | None = None,
    abstract: str | None = None,
    chunk_texts: list[str] | None = None,
    llm_keywords: list[str] | None = None,
    existing_terms_lower: set[str] | None = None,
    stopwords: frozenset[str] = _DEFAULT_STOPWORDS,
    max_terms: int = 20,
    min_df: int = 1,
) -> list[dict[str, Any]]:
    """合成候选术语池:LLM keywords(优先)+ 正文 DF 高频词,过滤已知词与停用词。

    Args:
        title / abstract: 标题与摘要文本(各算一个"文档"参与 DF 统计)。
        chunk_texts: 切片正文(每片算一个"文档")。
        llm_keywords: 元数据阶段 LLM 抽取出的关键词(多词短语,信号较强,优先纳入)。
        existing_terms_lower: 已在 glossary 的词的小写集合(:func:`glossary_terms_lower`)。
        stopwords: 通用停用词。
        max_terms: 候选池上限(控制后续 LLM 审阅成本)。
        min_df: 高频词最低文档频次门槛。

    Returns:
        候选项列表,每项 ``{"term": str, "df": int, "origin": "keyword"|"mined"}``;
        keyword 在前(保留原大小写),mined 在后(小写)。已按信号强弱去重排序。
    """
    known = set(existing_terms_lower or set()) | set(stopwords)
    chunk_texts = chunk_texts or []
    llm_keywords = llm_keywords or []

    pool: list[dict[str, Any]] = []
    seen_lower: set[str] = set()

    # 1) LLM keywords —— 信号最强,优先;保留原大小写,只做去重与已知词过滤
    for kw in llm_keywords:
        term = normalize_term(kw)
        low = term.lower()
        if not term or len(low) < 2:
            continue
        if low in known or low in seen_lower:
            continue
        pool.append({"term": term, "df": 0, "origin": "keyword"})
        seen_lower.add(low)

    # 2) 正文 DF 高频词 —— 每个文本块去重后累加文档频次
    docs = [t for t in (title, abstract, *chunk_texts) if t]
    df: Counter[str] = Counter()
    for doc in docs:
        for tok in set(tokenize(doc)):
            if tok not in known:
                df[tok] += 1
    ranked = sorted(
        ((tok, n) for tok, n in df.items() if n >= min_df),
        key=lambda kv: (-kv[1], kv[0]),
    )
    for tok, n in ranked:
        if tok in seen_lower:
            continue
        pool.append({"term": tok, "df": n, "origin": "mined"})
        seen_lower.add(tok)

    return pool[: max(0, max_terms)]


# ---------------------------------------------------------------------------
# "稳定术语?"审阅提示词 + 返回解析
# ---------------------------------------------------------------------------

_JUDGE_PROMPT_HEADER = """你是领域术语审阅助手。请判断下列候选词是否是「{domain_label}」领域中\
**可用于文献筛选、实体归一或知识抽取的稳定术语**,而不仅仅是文中出现过的普通词。

判定从严:对短词、缩写、实验对象、通用材料名、泛化名词要保守——除非它在该领域\
有稳定、专指的技术含义,否则一律 accepted=false。这样可避免污染词典。

仅返回**一个 JSON 数组**,每个候选一个对象,顺序与下方候选一致,不要任何额外文字、\
解释或 Markdown 代码块:
[{{"term": "<原候选词>", "accepted": true, "reason": "...", \
"canonical": "<规范形>", "category": "<类别>", "aliases": []}}]

字段说明:term=回填原候选词;accepted=是否纳入词典候选;reason=简短理由;
canonical=建议的规范写法(可与 term 不同);\
category=术语类别(如 method/metric/concept/entity/practice);
aliases=同义词或缩写数组(没有则空数组)。

候选词:
"""


def build_judge_prompt(candidates: list[str], *, domain_label: str) -> str:
    """构造批量审阅提示词。批量(一次一篇文档的全部候选)以降低 LLM 调用成本。"""
    lines = [f"{i}. {c}" for i, c in enumerate(candidates, start=1)]
    return _JUDGE_PROMPT_HEADER.format(domain_label=domain_label) + "\n".join(lines)


def _coerce_aliases(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(a).strip() for a in value if str(a).strip()]
    if isinstance(value, str) and value.strip():
        return [p.strip() for p in re.split(r"[;,/]", value) if p.strip()]
    return []


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "y", "accepted"}
    return False


def parse_term_judgments(raw: Any) -> list[dict[str, Any]]:
    """稳健解析 LLM 返回的术语判定,返回规整后的判定列表。

    兼容:纯 JSON 数组;``{"results"/"terms"/"judgments": [...]}`` 包裹;含 ```json 围栏的字符串;
    单对象。任何无法解析的情形返回空列表(诚实降级,绝不抛错让整条 ingest 失败)。
    每项规整为 ``{"term", "accepted"(bool), "reason", "canonical", "category", "aliases"(list)}``。
    """
    data: Any = raw
    if isinstance(raw, str):
        text = raw.strip()
        # 去掉 ```json ... ``` 围栏
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text).strip()
        try:
            data = json.loads(text)
        except Exception:
            # 退一步:截取第一个 [...] 或 {...}
            m = re.search(r"\[.*\]", text, re.DOTALL) or re.search(r"\{.*\}", text, re.DOTALL)
            if not m:
                return []
            try:
                data = json.loads(m.group(0))
            except Exception:
                return []

    if isinstance(data, dict):
        for key in ("results", "terms", "judgments", "items", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data]  # 单对象
    if not isinstance(data, list):
        return []

    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        term = normalize_term(item.get("term") or item.get("canonical"))
        if not term:
            continue
        out.append(
            {
                "term": term,
                "accepted": _truthy(item.get("accepted")),
                "reason": str(item.get("reason") or "").strip(),
                "canonical": normalize_term(item.get("canonical")) or term,
                "category": str(item.get("category") or DEFAULT_TERM_CATEGORY).strip()
                or DEFAULT_TERM_CATEGORY,
                "aliases": _coerce_aliases(item.get("aliases")),
            }
        )
    return out


def accepted_candidates(
    judgments: list[dict[str, Any]],
    *,
    df_by_term: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """从判定列表中取 ``accepted=True`` 的项,整理为待落库的候选词条目。"""
    df_by_term = df_by_term or {}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for j in judgments:
        if not j.get("accepted"):
            continue
        canonical = j.get("canonical") or j.get("term")
        low = normalize_term(canonical).lower()
        if not low or low in seen:
            continue
        seen.add(low)
        out.append(
            {
                "term": j.get("term"),
                "canonical": canonical,
                "category": j.get("category") or DEFAULT_TERM_CATEGORY,
                "aliases": j.get("aliases") or [],
                "reason": j.get("reason") or "",
                "df": int(df_by_term.get(j.get("term", ""), 0)),
            }
        )
    return out


# ---------------------------------------------------------------------------
# JSON 文件存储:基础读写
# ---------------------------------------------------------------------------

def load_json_list(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_json_list(path: str | Path, data: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _next_id(items: list[dict[str, Any]], prefix: str) -> str:
    nums = [
        int(re.sub(r"\D", "", str(it.get("id", ""))) or 0)
        for it in items
        if str(it.get("id", "")).startswith(prefix)
    ]
    return f"{prefix}{(max(nums) + 1) if nums else 1:04d}"


# ---------------------------------------------------------------------------
# 术语候选区(glossary_candidates)
# ---------------------------------------------------------------------------

def load_term_candidates(path: str | Path) -> list[dict[str, Any]]:
    return load_json_list(path)


def add_term_candidates(
    path: str | Path,
    new_terms: list[dict[str, Any]],
    *,
    source: dict[str, Any] | None = None,
    existing_glossary_lower: set[str] | None = None,
    mode: str = "uncertain",
) -> list[dict[str, Any]]:
    """把新审阅通过的候选词写入候选区(按 canonical 去重,跳过已在 glossary 的词)。

    Args:
        path: 候选区 JSON 文件路径。
        new_terms: :func:`accepted_candidates` 产出的候选词条目。
        source: 来源信息(``{"doc_id", "title"}``),写入每条候选供审核页展示。
        existing_glossary_lower: 正式 glossary 的小写词集合(已存在则不再收为候选)。
        mode: 触发该候选的上传模式(deterministic / uncertain)。

    Returns:
        本次**实际新增**的候选条目列表(已分配 id / 时间戳 / 状态=pending)。
    """
    existing_glossary_lower = existing_glossary_lower or set()
    items = load_term_candidates(path)
    # 已在候选区且仍待审或已批准的 canonical(小写)→ 不重复收
    blocked = {
        normalize_term(it.get("canonical") or it.get("term")).lower()
        for it in items
        if it.get("status") in (None, "pending", "approved")
    }
    blocked |= existing_glossary_lower

    added: list[dict[str, Any]] = []
    for t in new_terms:
        canonical = t.get("canonical") or t.get("term")
        low = normalize_term(canonical).lower()
        if not low or low in blocked:
            continue
        blocked.add(low)
        entry = {
            "id": _next_id(items + added, "T-"),
            "canonical": normalize_term(canonical),
            "term": t.get("term"),
            "category": t.get("category") or DEFAULT_TERM_CATEGORY,
            "aliases": t.get("aliases") or [],
            "weight": DEFAULT_TERM_WEIGHT,
            "reason": t.get("reason") or "",
            "df": int(t.get("df") or 0),
            "llm_accepted": True,
            "mode": mode,
            "source_doc_id": (source or {}).get("doc_id"),
            "source_title": (source or {}).get("title"),
            "status": "pending",          # pending → approved / rejected
            "created_at": _now(),
        }
        items.append(entry)
        added.append(entry)

    if added:
        save_json_list(path, items)
    return added


def append_glossary_terms(
    pack_dir: str | Path, terms: list[dict[str, Any]]
) -> tuple[int, int, list[str]]:
    """向 ``glossary.yaml`` 追加术语(按 canonical 去重),version +1。返回 (旧, 新, 实际新增)。

    语义与 :func:`litkb.feedback.packio.add_glossary_terms` 一致;此处自带一份以保持
    本模块不依赖 feedback 包(其 __init__ 间接引入 sqlalchemy)。机器写回会规整 YAML
    (注释丢失,git 可追溯),这是"机器写配置"的固有取舍。
    """
    path = Path(pack_dir) / "glossary.yaml"
    data = _load_yaml(path)
    existing = {t.get("canonical") for t in data.get("terms", []) or []}
    added = [t for t in terms if t.get("canonical") and t["canonical"] not in existing]
    data.setdefault("terms", []).extend(added)
    old = int(data.get("version", 1))
    data["version"] = old + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
    return old, old + 1, [t["canonical"] for t in added]


def approve_term_candidate(
    candidates_path: str | Path,
    pack_dir: str | Path,
    candidate_id: str,
    *,
    reviewer: str | None = None,
    note: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """批准一条术语候选 → 写回 ``domains/<pack>/glossary.yaml`` 并标记候选为 approved。

    overrides 可覆盖 ``canonical / category / aliases / weight``(审核页编辑后批准)。

    Raises:
        KeyError: 候选 id 不存在。
        ValueError: 候选已被处理(非 pending)。
    """
    overrides = overrides or {}
    items = load_term_candidates(candidates_path)
    cand = next((it for it in items if it.get("id") == candidate_id), None)
    if cand is None:
        raise KeyError(f"候选 {candidate_id!r} 不存在")
    if cand.get("status") not in (None, "pending"):
        raise ValueError(f"候选 {candidate_id} 已处理(status={cand.get('status')})")

    # 应用编辑覆盖
    canonical = normalize_term(
        overrides.get("canonical") or cand.get("canonical") or cand.get("term")
    )
    category = overrides.get("category") or cand.get("category") or DEFAULT_TERM_CATEGORY
    aliases = (
        overrides.get("aliases")
        if overrides.get("aliases") is not None
        else cand.get("aliases", [])
    )
    weight = float(overrides.get("weight", cand.get("weight", DEFAULT_TERM_WEIGHT)))

    term_dict = {
        "canonical": canonical,
        "aliases": list(aliases or []),
        "weight": weight,
        "category": category,
    }
    old, new, added = append_glossary_terms(pack_dir, [term_dict])

    cand["status"] = "approved"
    cand["canonical"] = canonical
    cand["category"] = category
    cand["aliases"] = term_dict["aliases"]
    cand["weight"] = weight
    cand["reviewer"] = reviewer
    cand["review_note"] = note
    cand["reviewed_at"] = _now()
    cand["glossary_version"] = new
    save_json_list(candidates_path, items)

    return {
        "ok": True,
        "candidate_id": candidate_id,
        "added": added,                 # 空 = canonical 已存在于 glossary(幂等)
        "old_version": old,
        "new_version": new,
        "candidate": cand,
    }


def set_candidate_status(
    candidates_path: str | Path,
    candidate_id: str,
    status: str,
    *,
    reviewer: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """把候选标记为 rejected(或其它非批准状态);批准请走 :func:`approve_term_candidate`。"""
    items = load_term_candidates(candidates_path)
    cand = next((it for it in items if it.get("id") == candidate_id), None)
    if cand is None:
        raise KeyError(f"候选 {candidate_id!r} 不存在")
    cand["status"] = status
    cand["reviewer"] = reviewer
    cand["review_note"] = note
    cand["reviewed_at"] = _now()
    save_json_list(candidates_path, items)
    return cand


# ---------------------------------------------------------------------------
# 文档审核队列(review_queue)—— ingest 处理完的文档先入队,不直接入库
# ---------------------------------------------------------------------------

def load_review_queue(path: str | Path) -> list[dict[str, Any]]:
    return load_json_list(path)


def add_review_item(path: str | Path, item: dict[str, Any]) -> dict[str, Any]:
    """把一篇待审文档加入审核队列(同一 doc_id 的 pending 旧项会被覆盖,支持重跑)。"""
    items = load_review_queue(path)
    doc_id = item.get("doc_id")
    # 去重:同 doc_id 且 pending 的旧项替换掉
    items = [
        it
        for it in items
        if not (it.get("doc_id") == doc_id and it.get("status") == "pending" and doc_id is not None)
    ]
    entry = dict(item)
    entry.setdefault("id", _next_id(items, "R-"))
    entry.setdefault("status", "pending")          # pending → approved / rejected
    entry.setdefault("created_at", _now())
    items.append(entry)
    save_json_list(path, items)
    return entry


def set_review_status(
    path: str | Path,
    item_id: str,
    status: str,
    *,
    reviewer: str | None = None,
    note: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """更新审核队列项的状态(approved / rejected),记录审核者与备注。

    ``extra``:审核时人工编辑过的字段(title/authors/abstract 等)会并入该项留痕,
    使队列项与最终入库内容一致。
    """
    items = load_review_queue(path)
    it = next((x for x in items if x.get("id") == item_id), None)
    if it is None:
        raise KeyError(f"审核项 {item_id!r} 不存在")
    if extra:
        # 只覆盖非 None 的编辑值,保留其余原字段
        for k, v in extra.items():
            if v is not None:
                it[k] = v
    it["status"] = status
    it["reviewer"] = reviewer
    it["review_note"] = note
    it["reviewed_at"] = _now()
    save_json_list(path, items)
    return it


# ---------------------------------------------------------------------------
# 统计(供审核页头部计数)
# ---------------------------------------------------------------------------

def review_stats(
    *, review_queue_path: str | Path, candidates_path: str | Path
) -> dict[str, int]:
    queue = load_review_queue(review_queue_path)
    cands = load_term_candidates(candidates_path)

    def _count(items: list[dict[str, Any]], status: str) -> int:
        return sum(1 for it in items if it.get("status") == status)

    return {
        "docs_pending": _count(queue, "pending"),
        "docs_approved": _count(queue, "approved"),
        "docs_rejected": _count(queue, "rejected"),
        "terms_pending": _count(cands, "pending"),
        "terms_approved": _count(cands, "approved"),
        "terms_rejected": _count(cands, "rejected"),
    }
