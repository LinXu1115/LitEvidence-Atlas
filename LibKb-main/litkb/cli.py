"""litkb 命令行入口。

W1 仅实现 ``litkb version``;第 9 节命令面的其余子命令以占位形式注册,
调用时报告归属窗口并以非零码退出,保证 CLI 骨架与架构文档一致、误用可见。
"""

import sys
from pathlib import Path

import typer

from litkb import __version__


def _mark(ok: bool, err: bool = False) -> str:
    """✓/✗,在非 UTF-8 控制台(如 Windows GBK)自动降级为 ASCII。

    W2 verify-report 建议项:原先 ✓ 在 GBK 控制台触发 UnicodeEncodeError。
    """
    sym = "✓" if ok else "✗"
    stream = sys.stderr if err else sys.stdout
    enc = getattr(stream, "encoding", None) or "utf-8"
    try:
        sym.encode(enc)
    except (UnicodeEncodeError, LookupError):
        return "[OK]" if ok else "[FAIL]"
    return sym


def _parse_ids(ids: str | None) -> list[int] | None:
    """把 ``--ids`` 的逗号分隔串解析为整数列表;空 → None;格式错 → 退出码 1。"""
    if not ids:
        return None
    try:
        return [int(x.strip()) for x in ids.split(",")]
    except ValueError:
        typer.secho(
            f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None


app = typer.Typer(
    name="litkb",
    no_args_is_help=True,
    help="领域无关文献知识库系统(配置驱动 · 人在回路 · 证据可追溯)",
)


@app.command()
def version() -> None:
    """打印 litkb 版本。"""
    typer.echo(f"litkb {__version__}")


# 命令 -> 实现窗口(见 docs/architecture.md 第 9 / 11 节)
_PLANNED: dict[str, str] = {
    "score": "W9",
}


def _make_placeholder(cmd: str, window: str):
    def _cmd() -> None:
        typer.secho(
            f"`litkb {cmd}` 将在 {window} 实现(见 docs/architecture.md 第 11 节)。",
            err=True,
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(code=1)

    _cmd.__doc__ = f"[占位] 将在 {window} 实现。"
    return _cmd


for _name, _window in _PLANNED.items():
    app.command(name=_name)(_make_placeholder(_name, _window))


# ---------------------------------------------------------------------------
# litkb collect —— 目录导入 + 三级去重(W5)
# ---------------------------------------------------------------------------


@app.command()
def collect(
    directory: str = typer.Argument(..., help="待导入的 PDF 目录,如 data/raw"),
    domain: str = typer.Option(
        "domains/example", "--domain", help="提供 config_version 戳的领域包路径。"
    ),
    no_copy: bool = typer.Option(
        False, "--no-copy", help="不复制文件到 store/,只记录源路径(源目录本身是稳定库时用)。"
    ),
    no_recursive: bool = typer.Option(
        False, "--no-recursive", help="只扫描顶层目录,不递归子目录。"
    ),
    threshold: float = typer.Option(
        0.95, "--threshold", min=0.0, max=1.0,
        help="第 3 级标题模糊去重的相似度阈值(超过则标记疑似重复)。",
    ),
) -> None:
    """导入目录中的 PDF:三级去重(hash / DOI / 标题模糊)后写入 document 表。"""
    from pathlib import Path

    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.collect import collect_run
    from litkb.settings import get_settings

    src = Path(directory)
    if not src.is_dir():
        typer.secho(f"{_mark(False, err=True)} 目录不存在:{src}", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败,无法取 config_version 戳;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = collect_run(
                session,
                src,
                pack=pack,
                data_dir=settings.data_dir,
                copy=not no_copy,
                recursive=not no_recursive,
                threshold=threshold,
            )
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    typer.secho(
        f"{_mark(True)} collect 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("dup_suspect"):
        typer.secho(
            f"  注意:{stats.counts['dup_suspect']} 篇疑似重复(status='dup_suspect',"
            "dup_of_id 已指向匹配文档),等待人审(W21)。",
            fg=typer.colors.YELLOW,
        )
    for err in stats.errors:
        typer.secho(f"  失败:{err}", err=True, fg=typer.colors.RED)
    if stats.errors:
        raise typer.Exit(code=2)  # 部分失败:已导入的保留,失败清单如上


# ---------------------------------------------------------------------------
# litkb parse —— PDF 解析 + 切片入 chunk 表(W6)
# ---------------------------------------------------------------------------


@app.command()
def parse(
    domain: str = typer.Option(
        "domains/example", "--domain", help="提供 config_version 戳的领域包路径。"
    ),
    quality_threshold: float = typer.Option(
        0.35, "--quality-threshold", min=0.0, max=1.0,
        help="解析质量阈值;低于此值标记 parse_low_quality(§5 ②)。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 collected 文档。"
    ),
    no_grobid: bool = typer.Option(
        False, "--no-grobid",
        help="跳过 GROBID,仅用 PyMuPDF(无 GROBID 服务的环境)。",
    ),
    grobid_url: str = typer.Option(
        None, "--grobid-url",
        help="覆盖 GROBID 服务地址(缺省取 settings.grobid_url)。",
    ),
) -> None:
    """解析 collected 状态的 PDF:全文提取 → 切片入 chunk 表 → 状态流转。

    默认降级链 GROBID → PyMuPDF(§5 ②);``--no-grobid`` 退回纯 PyMuPDF。
    """
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.parse import GROBIDBackend, PyMuPDFBackend, parse_run

    if no_grobid:
        backends = [PyMuPDFBackend()]
    else:
        backends = [GROBIDBackend(base_url=grobid_url), PyMuPDFBackend()]

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    doc_ids = None
    if ids:
        try:
            doc_ids = [int(x.strip()) for x in ids.split(",")]
        except ValueError:
            typer.secho(
                f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = parse_run(
                session,
                pack=pack,
                backends=backends,
                quality_threshold=quality_threshold,
                doc_ids=doc_ids,
            )
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    typer.secho(
        f"{_mark(True)} parse 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("parse_low_quality"):
        typer.secho(
            f"  注意:{stats.counts['parse_low_quality']} 篇解析质量低"
            "(status='parse_low_quality'),建议人工检查(扫描件/加密/损坏 PDF)。",
            fg=typer.colors.YELLOW,
        )
    for err in stats.errors:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)
    if stats.counts.get("parse_failed"):
        raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# litkb clean —— 文本清洗(§5 ③,W8)
# ---------------------------------------------------------------------------


@app.command()
def clean(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 config_version 戳与目标语言(meta.language)。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 parsed 文档。"
    ),
    include_low_quality: bool = typer.Option(
        False, "--include-low-quality",
        help="额外消费 parse_low_quality 文档(人工检查后显式放行;通常配合 --ids)。",
    ),
) -> None:
    """清洗 parsed 文档的 chunk 文本:断字/页眉脚/页码/参考文献/空白 + 语言检测。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.clean import clean_run

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    doc_ids = None
    if ids:
        try:
            doc_ids = [int(x.strip()) for x in ids.split(",")]
        except ValueError:
            typer.secho(
                f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = clean_run(
                session, pack=pack, doc_ids=doc_ids, include_low_quality=include_low_quality
            )
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    typer.secho(
        f"{_mark(True)} clean 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("lang_mismatch"):
        typer.secho(
            f"  注意:{stats.counts['lang_mismatch']} 篇语言不符领域设置"
            "(status='lang_mismatch'),建议人工复核或排除。",
            fg=typer.colors.YELLOW,
        )
    for err in stats.errors:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# litkb score-rule —— 相关性规则粗筛(§5 ④-1,W9)
# ---------------------------------------------------------------------------


@app.command(name="score-rule")
def score_rule(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 glossary / scoring.rule_stage / config_version 戳。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 cleaned 文档。"
    ),
    rescore: bool = typer.Option(
        False, "--rescore",
        help="同时重筛 out_of_scope 文档(阈值下调后复活;§5 ④)。",
    ),
) -> None:
    """规则粗筛 cleaned 文档:glossary 加权命中 + 位置加权 + 排除词 → 阈值分流。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.score import score_rule_run

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    doc_ids = None
    if ids:
        try:
            doc_ids = [int(x.strip()) for x in ids.split(",")]
        except ValueError:
            typer.secho(
                f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = score_rule_run(
                session, pack=pack, doc_ids=doc_ids, include_out_of_scope=rescore
            )
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    typer.secho(
        f"{_mark(True)} score-rule 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("out_of_scope"):
        typer.secho(
            f"  {stats.counts['out_of_scope']} 篇低于阈值 → out_of_scope"
            "(零 LLM 成本拦截;记录保留,可 --rescore 复活)。",
            fg=typer.colors.YELLOW,
        )
    for err in stats.errors:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# litkb score-llm —— 相关性 LLM 精筛(§5 ④-2,W10)
# ---------------------------------------------------------------------------


@app.command(name="score-llm")
def score_llm(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 relevance prompt / llm_stage 阈值 / config_version 戳。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 rule_passed 文档。"
    ),
) -> None:
    """LLM 精筛 rule_passed 文档:渲染 relevance prompt → 结构化评分 → 三分类落库。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.llm import LLMClient, OpenAICompatProvider, ResponseCache
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.score_llm import score_llm_run
    from litkb.settings import get_settings

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    if not settings.llm_api_key:
        typer.secho(
            f"{_mark(False, err=True)} LITKB_LLM_API_KEY 未设置(在 .env 或环境变量配置)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    doc_ids = None
    if ids:
        try:
            doc_ids = [int(x.strip()) for x in ids.split(",")]
        except ValueError:
            typer.secho(
                f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    provider = OpenAICompatProvider(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        default_llm_model=settings.llm_model,
        default_embedding_model=settings.embedding_model,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    client = LLMClient(
        provider, cache=cache,
        max_retries=settings.llm_max_retries,
        json_max_retries=settings.llm_json_max_retries,
    )

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = score_llm_run(session, pack=pack, client=client, doc_ids=doc_ids)
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        provider.close()
        engine.dispose()

    typer.secho(
        f"{_mark(True)} score-llm 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("borderline"):
        typer.secho(
            f"  {stats.counts['borderline']} 篇 borderline → 进人工审核队列"
            "(status='borderline';审核台见 W21/W22)。",
            fg=typer.colors.YELLOW,
        )
    typer.echo("  " + client.summary().human_readable().replace("\n", "\n  "))
    for err in stats.errors:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# litkb chunk —— 结构感知切片 + 向量化(§5 ④',W11)
# ---------------------------------------------------------------------------


@app.command()
def chunk(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 pipeline.chunking(target/overlap)与 config_version 戳。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 in_scope 文档。"
    ),
) -> None:
    """切片 in_scope 文档并入库 embedding:结构感知切片 → 批量嵌入 → 替换 chunk。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.llm import EmbeddingClient, OpenAICompatProvider, ResponseCache
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.chunk import chunk_run
    from litkb.settings import get_settings

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    emb_key = settings.embedding_api_key or settings.llm_api_key
    if not emb_key:
        typer.secho(
            f"{_mark(False, err=True)} 未设置嵌入密钥"
            "(LITKB_EMBEDDING_API_KEY 或 LITKB_LLM_API_KEY)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    doc_ids = None
    if ids:
        try:
            doc_ids = [int(x.strip()) for x in ids.split(",")]
        except ValueError:
            typer.secho(
                f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    provider = OpenAICompatProvider(
        api_key=emb_key,
        base_url=settings.embedding_base_url or settings.llm_base_url,
        default_embedding_model=settings.embedding_model,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    client = EmbeddingClient(
        provider,
        cache=cache,
        max_retries=settings.llm_max_retries,
        max_inputs=settings.embedding_max_inputs,
    )

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = chunk_run(
                session, pack=pack, embedding_client=client, doc_ids=doc_ids
            )
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        provider.close()
        engine.dispose()

    typer.secho(
        f"{_mark(True)} chunk 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    typer.echo("  " + client.summary().human_readable().replace("\n", "\n  "))
    for err in stats.errors:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# litkb extract —— 结构化信息提取(§5 ⑤,W12)
# ---------------------------------------------------------------------------


@app.command()
def extract(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 schemas / extraction 运行参数 / config_version 戳。",
    ),
    schemas: str = typer.Option(
        None, "--schemas", help="逗号分隔的 schema $id 子集(如 claim.v1);缺省用全部。"
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 chunked 文档。"
    ),
    retry_failed: bool = typer.Option(
        False, "--retry-failed",
        help="同时重试 extract_failed 文档(§5 ⑤ 失败重试)。",
    ),
) -> None:
    """提取 chunked 文档:逐 schema 渲染 extraction prompt → LLM JSON → 校验 → 落库。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.llm import LLMClient, OpenAICompatProvider, ResponseCache
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.extract import extract_run
    from litkb.settings import get_settings

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    if not settings.llm_api_key:
        typer.secho(
            f"{_mark(False, err=True)} LITKB_LLM_API_KEY 未设置(在 .env 或环境变量配置)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    schema_ids = [s.strip() for s in schemas.split(",")] if schemas else None
    doc_ids = None
    if ids:
        try:
            doc_ids = [int(x.strip()) for x in ids.split(",")]
        except ValueError:
            typer.secho(
                f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    provider = OpenAICompatProvider(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        default_llm_model=settings.llm_model,
        default_embedding_model=settings.embedding_model,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    client = LLMClient(
        provider, cache=cache,
        max_retries=settings.llm_max_retries,
        json_max_retries=pack.pipeline.extraction.max_retries,
    )

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = extract_run(
                session, pack=pack, client=client,
                schema_ids=schema_ids, doc_ids=doc_ids,
                retry_failed=retry_failed,
                batch_size=pack.pipeline.extraction.batch_size,
            )
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        provider.close()
        engine.dispose()

    typer.secho(
        f"{_mark(True)} extract 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("extract_failed"):
        typer.secho(
            f"  {stats.counts['extract_failed']} 篇全部提取失败 → extract_failed"
            "(JSON 校验重试耗尽;`--retry-failed` 可重试)。",
            fg=typer.colors.YELLOW,
        )
    if stats.counts.get("needs_review"):
        typer.secho(
            f"  {stats.counts['needs_review']} 条提取物进人审队列"
            f"(锚定失败或 confidence < {pack.pipeline.extraction.confidence_threshold};"
            "审核台见 W21)。",
            fg=typer.colors.YELLOW,
        )
    typer.echo("  " + client.summary().human_readable().replace("\n", "\n  "))
    for err in stats.errors[:10]:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# litkb normalize —— 实体对齐 Normalizer(§5 ⑥,W14 规则层 + W15 向量层)
# ---------------------------------------------------------------------------


@app.command()
def normalize(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 normalization(rules/matching/entity_fields)、"
             "glossary 种子、config_version 戳。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 extracted 文档。"
    ),
    batch_size: int = typer.Option(
        None, "--batch-size", min=1,
        help="每处理这么多实体提及 commit 一次(断点续跑);缺省一次性提交。",
    ),
) -> None:
    """对齐 extracted 文档的实体提及:规则归一 → 精确/别名匹配 → embedding 候选匹配。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.llm import EmbeddingClient, OpenAICompatProvider, ResponseCache
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.normalize import normalize_run
    from litkb.settings import get_settings

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    emb_key = settings.embedding_api_key or settings.llm_api_key
    if not emb_key:
        typer.secho(
            f"{_mark(False, err=True)} 未设置嵌入密钥"
            "(LITKB_EMBEDDING_API_KEY 或 LITKB_LLM_API_KEY)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    doc_ids = None
    if ids:
        try:
            doc_ids = [int(x.strip()) for x in ids.split(",")]
        except ValueError:
            typer.secho(
                f"{_mark(False, err=True)} --ids 格式错误:需为逗号分隔的整数",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    provider = OpenAICompatProvider(
        api_key=emb_key,
        base_url=settings.embedding_base_url or settings.llm_base_url,
        default_embedding_model=settings.embedding_model,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    client = EmbeddingClient(
        provider,
        cache=cache,
        max_retries=settings.llm_max_retries,
        max_inputs=settings.embedding_max_inputs,
    )

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = normalize_run(
                session, pack=pack, embedding_client=client,
                doc_ids=doc_ids, batch_size=batch_size,
            )
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        provider.close()
        engine.dispose()

    typer.secho(
        f"{_mark(True)} normalize 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("needs_review"):
        typer.secho(
            f"  {stats.counts['needs_review']} 个实体进人审队列"
            "(全新实体 / 合并候选;status='candidate',target_type='entity';审核台见 W21)。",
            fg=typer.colors.YELLOW,
        )
    typer.echo("  " + client.summary().human_readable().replace("\n", "\n  "))
    for err in stats.errors[:10]:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# litkb grade —— 证据分级 Grader(§5 ⑦ 第一步,W16)
# ---------------------------------------------------------------------------


@app.command()
def grade(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 evidence_tiers、grading prompt、config_version。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省消费全部 extracted 文档。"
    ),
) -> None:
    """对 extracted 文档做证据分级:研究类型分类 → tier + rationale 落库 → status='graded'。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.llm import LLMClient, OpenAICompatProvider, ResponseCache
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.grade import grade_run
    from litkb.settings import get_settings

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    settings = get_settings()
    if not settings.llm_api_key:
        typer.secho(
            f"{_mark(False, err=True)} LITKB_LLM_API_KEY 未设置(在 .env 或环境变量配置)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    doc_ids = _parse_ids(ids)

    provider = OpenAICompatProvider(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        default_llm_model=settings.llm_model,
        default_embedding_model=settings.embedding_model,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    client = LLMClient(
        provider, cache=cache,
        max_retries=settings.llm_max_retries,
        json_max_retries=settings.llm_json_max_retries,
    )

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = grade_run(session, pack=pack, client=client, doc_ids=doc_ids)
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        provider.close()
        engine.dispose()

    typer.secho(
        f"{_mark(True)} grade 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    typer.echo("  " + client.summary().human_readable().replace("\n", "\n  "))
    for err in stats.errors[:10]:
        typer.secho(f"  警告:{err}", err=True, fg=typer.colors.YELLOW)


# ---------------------------------------------------------------------------
# litkb aggregate —— 声明级聚合 Claim aggregation(§5 ⑦ 第二步,W17)
# ---------------------------------------------------------------------------


@app.command()
def aggregate(
    domain: str = typer.Option(
        "domains/example", "--domain",
        help="领域包路径;提供 aggregation(claim schema/字段、规则)、tiers、config_version。",
    ),
    ids: str = typer.Option(
        None, "--ids", help="逗号分隔的 document ID 子集;缺省取全部 graded 文档参与聚合。"
    ),
) -> None:
    """跨 graded 文档聚合声明:实体对分组 → claim + evidence_link + 方向冲突标记(无 LLM)。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.models import get_engine, get_sessionmaker
    from litkb.pipeline.aggregate import aggregate_run

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    doc_ids = _parse_ids(ids)

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = aggregate_run(session, pack=pack, doc_ids=doc_ids)
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    if pack.evidence_tiers.aggregation.claim_schema is None:
        typer.secho(
            f"{_mark(True)} aggregate 完成(run #{stats.run_id}):未配置 aggregation.claim_schema,"
            "本次为空操作。",
            fg=typer.colors.YELLOW,
        )
        return
    typer.secho(
        f"{_mark(True)} aggregate 完成(run #{stats.run_id}):{stats.human_readable()}",
        fg=typer.colors.GREEN,
    )
    if stats.counts.get("conflicted"):
        typer.secho(
            f"  {stats.counts['conflicted']} 条声明方向冲突(conflicted=true,"
            "target_type='claim' 进人审;审核台见 W21)。",
            fg=typer.colors.YELLOW,
        )
    if stats.counts.get("skipped_unconfirmed"):
        typer.secho(
            f"  {stats.counts['skipped_unconfirmed']} 条提取因 subject/outcome 未对齐到"
            "已确认实体而跳过(确认实体后重跑 aggregate)。",
            fg=typer.colors.YELLOW,
        )


# ---------------------------------------------------------------------------
# litkb search —— 切片级混合检索 BM25/FTS + 向量 + RRF(§5 ⑧,W18)
# ---------------------------------------------------------------------------


@app.command()
def search(
    query: str = typer.Argument(..., help="查询文本。"),
    limit: int = typer.Option(10, "--limit", "-n", min=1, help="返回命中条数。"),
    year_from: int = typer.Option(None, "--year-from", help="文档年份下界(含)。"),
    year_to: int = typer.Option(None, "--year-to", help="文档年份上界(含)。"),
    label: str = typer.Option(None, "--label", help="按 relevance_label 过滤。"),
    tier: str = typer.Option(None, "--tier", help="按证据等级过滤(如 T1)。"),
    section: str = typer.Option(None, "--section", help="章节路径子串(大小写无关)。"),
    entity_id: int = typer.Option(None, "--entity-id", help="按实体过滤(经 claim 链)。"),
    status: str = typer.Option(
        None, "--status", help="覆盖可检索状态集(逗号分隔);缺省 chunked/extracted/graded。"
    ),
    no_vector: bool = typer.Option(
        False, "--no-vector", help="只用 FTS,不做向量召回(免嵌入密钥)。"
    ),
    no_fts: bool = typer.Option(False, "--no-fts", help="只做向量召回,不用 FTS。"),
    regconfig: str = typer.Option("simple", "--regconfig", help="Postgres 文本搜索配置。"),
) -> None:
    """切片级混合检索:FTS + 向量 → RRF 融合 → 带出处的结果(只读,不写库)。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.llm import (
        CostTracker,
        EmbeddingClient,
        OpenAICompatProvider,
        ResponseCache,
    )
    from litkb.models import get_engine, get_sessionmaker
    from litkb.retrieval import SearchFilters, search_chunks
    from litkb.settings import get_settings

    statuses = None
    if status:
        statuses = tuple(s.strip() for s in status.split(",") if s.strip())
    try:
        filters = SearchFilters(
            year_from=year_from, year_to=year_to,
            relevance_label=label, evidence_tier=tier,
            section_like=section, entity_id=entity_id, statuses=statuses,
        )
    except ValueError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 过滤条件非法:{exc}", err=True, fg=typer.colors.RED
        )
        raise typer.Exit(code=1) from None

    use_vector = not no_vector
    use_fts = not no_fts
    if not use_vector and not use_fts:
        typer.secho(
            f"{_mark(False, err=True)} --no-vector 与 --no-fts 不可同时设置(无召回路径)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    settings = get_settings()
    emb_client = None
    provider = None
    if use_vector:
        emb_key = settings.embedding_api_key or settings.llm_api_key
        if not emb_key:
            typer.secho(
                f"{_mark(False, err=True)} 向量召回需嵌入密钥"
                "(LITKB_EMBEDDING_API_KEY 或 LITKB_LLM_API_KEY);或加 --no-vector 仅用 FTS。",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1)
        provider = OpenAICompatProvider(
            api_key=emb_key,
            base_url=settings.embedding_base_url or settings.llm_base_url,
            default_embedding_model=settings.embedding_model,
            timeout=settings.llm_timeout,
        )
        cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
        emb_client = EmbeddingClient(
            provider, cache=cache, cost_tracker=CostTracker(),
            max_retries=settings.llm_max_retries,
        )

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            hits = search_chunks(
                session, query=query, embedding_client=emb_client, filters=filters,
                limit=limit, use_fts=use_fts, use_vector=use_vector, regconfig=regconfig,
            )
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        if provider is not None:
            provider.close()
        engine.dispose()

    arms = (["FTS"] if use_fts else []) + (["向量"] if use_vector else [])
    typer.secho(
        f"{_mark(True)} search:{'+'.join(arms)} · {filters.describe()} · 命中 {len(hits)}",
        fg=typer.colors.GREEN,
    )
    for i, h in enumerate(hits, start=1):
        meta: list[str] = []
        if h.year is not None:
            meta.append(str(h.year))
        if h.evidence_tier:
            meta.append(h.evidence_tier)
        if h.relevance_label:
            meta.append(h.relevance_label)
        if h.section_path:
            meta.append(h.section_path)
        ranks = f"fts={h.fts_rank or '-'} vec={h.vector_rank or '-'}"
        head = f"{i}. [score {h.score:.4f} | {ranks}] doc#{h.document_id}"
        if meta:
            head += " · " + " · ".join(meta)
        typer.echo(head)
        if h.title:
            typer.echo(f"   {h.title}")
        typer.echo(f"   {h.snippet}")


# ---------------------------------------------------------------------------
# litkb ask —— 声明级问答 / RAG:带出处合成,强制引用、无证据不作答(§11 W19)
# ---------------------------------------------------------------------------


@app.command()
def ask(
    question: str = typer.Argument(..., help="自然语言问题。"),
    limit: int = typer.Option(8, "--limit", "-k", min=1, help="投喂证据条数上限。"),
    year_from: int = typer.Option(None, "--year-from", help="文档年份下界(含)。"),
    year_to: int = typer.Option(None, "--year-to", help="文档年份上界(含)。"),
    label: str = typer.Option(None, "--label", help="按 relevance_label 过滤。"),
    tier: str = typer.Option(None, "--tier", help="按证据等级过滤(如 T1)。"),
    section: str = typer.Option(None, "--section", help="章节路径子串(大小写无关)。"),
    entity_id: int = typer.Option(None, "--entity-id", help="按实体过滤(经 claim 链)。"),
    status: str = typer.Option(
        None, "--status", help="覆盖可检索状态集(逗号分隔);缺省 chunked/extracted/graded。"
    ),
    no_vector: bool = typer.Option(
        False, "--no-vector", help="只用 FTS 召回证据(免嵌入密钥)。"
    ),
    no_fts: bool = typer.Option(False, "--no-fts", help="只做向量召回证据。"),
    regconfig: str = typer.Option("simple", "--regconfig", help="Postgres 文本搜索配置。"),
) -> None:
    """声明级问答:检索证据 → LLM 合成(强制引用)→ 无证据则拒答;每条引用可回溯原文。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.llm import (
        CostTracker,
        EmbeddingClient,
        LLMClient,
        OpenAICompatProvider,
        ResponseCache,
    )
    from litkb.models import get_engine, get_sessionmaker
    from litkb.retrieval import SearchFilters, answer_question
    from litkb.settings import get_settings

    statuses = None
    if status:
        statuses = tuple(s.strip() for s in status.split(",") if s.strip())
    try:
        filters = SearchFilters(
            year_from=year_from, year_to=year_to,
            relevance_label=label, evidence_tier=tier,
            section_like=section, entity_id=entity_id, statuses=statuses,
        )
    except ValueError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 过滤条件非法:{exc}", err=True, fg=typer.colors.RED
        )
        raise typer.Exit(code=1) from None

    use_vector = not no_vector
    use_fts = not no_fts
    if not use_vector and not use_fts:
        typer.secho(
            f"{_mark(False, err=True)} --no-vector 与 --no-fts 不可同时设置(无召回路径)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    settings = get_settings()
    if not settings.llm_api_key:
        typer.secho(
            f"{_mark(False, err=True)} 合成答案需 LLM 密钥(LITKB_LLM_API_KEY)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    llm_provider = OpenAICompatProvider(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        default_llm_model=settings.llm_model,
        default_embedding_model=settings.embedding_model,
        timeout=settings.llm_timeout,
    )
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None
    llm_client = LLMClient(
        llm_provider, cache=cache,
        max_retries=settings.llm_max_retries,
        json_max_retries=settings.llm_json_max_retries,
    )

    emb_client = None
    emb_provider = None
    if use_vector:
        emb_key = settings.embedding_api_key or settings.llm_api_key
        emb_provider = OpenAICompatProvider(
            api_key=emb_key,
            base_url=settings.embedding_base_url or settings.llm_base_url,
            default_embedding_model=settings.embedding_model,
            timeout=settings.llm_timeout,
        )
        emb_client = EmbeddingClient(
            emb_provider, cache=cache, cost_tracker=CostTracker(),
            max_retries=settings.llm_max_retries,
        )

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            result = answer_question(
                session, question=question, llm_client=llm_client,
                embedding_client=emb_client, filters=filters, limit=limit,
                use_fts=use_fts, use_vector=use_vector, regconfig=regconfig,
            )
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        if emb_provider is not None:
            emb_provider.close()
        llm_provider.close()
        engine.dispose()

    if result.refused:
        typer.secho(f"{_mark(True)} {result.answer}", fg=typer.colors.YELLOW)
        return

    typer.secho(
        f"{_mark(True)} 据 {result.n_evidence} 条证据合成(引用 {len(result.cited)} 条)",
        fg=typer.colors.GREEN,
    )
    typer.echo("")
    typer.echo(result.answer)
    typer.echo("")
    typer.secho("引用出处(可回溯原文):", fg=typer.colors.CYAN)
    for n, hit in result.cited:
        meta: list[str] = []
        if hit.year is not None:
            meta.append(str(hit.year))
        if hit.section_path:
            meta.append(hit.section_path)
        head = f"  [{n}] doc#{hit.document_id}"
        if meta:
            head += " · " + " · ".join(meta)
        typer.echo(head)
        if hit.title:
            typer.echo(f"      {hit.title}")
        typer.echo(f"      {hit.snippet}")
    if result.invalid_citations:
        typer.secho(
            f"  ⚠️ 答案含越界引用编号 {list(result.invalid_citations)}"
            "(已忽略;可能为模型幻觉)。",
            fg=typer.colors.YELLOW,
        )


# ---------------------------------------------------------------------------
# litkb export —— 导出四件套 markdown / jsonl / csv / bibtex(§11 W20)
# ---------------------------------------------------------------------------


@app.command()
def export(
    domain: str = typer.Option(
        "domains/example", "--domain", "-d",
        help="领域包路径;提供 config_version 戳与缺省导出格式集。",
    ),
    out_dir: str = typer.Option(
        "exports", "--out-dir", "-o", help="输出目录(不存在则创建)。"
    ),
    formats: str = typer.Option(
        None, "--format", "-f",
        help="逗号分隔导出格式(markdown,jsonl,csv,bibtex);缺省取领域 pipeline.export.formats。",
    ),
    basename: str = typer.Option(
        "litkb_export", "--basename", help="输出文件名主干(扩展名按格式决定)。"
    ),
) -> None:
    """导出聚合声明为 markdown 综述 / jsonl / csv / bibtex(嵌配置版本与快照时间;只读)。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.export import FILE_EXTENSIONS, export_run
    from litkb.models import get_engine, get_sessionmaker

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    fmt_list = None
    if formats:
        fmt_list = [f.strip() for f in formats.split(",") if f.strip()]
        unknown = [f for f in fmt_list if f not in FILE_EXTENSIONS]
        if unknown:
            typer.secho(
                f"{_mark(False, err=True)} 未知导出格式 {unknown};"
                f"可选:{sorted(FILE_EXTENSIONS)}",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            stats = export_run(
                session, out_dir=out_dir, pack=pack,
                formats=fmt_list, basename=basename,
            )
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    typer.secho(
        f"{_mark(True)} export 完成:{stats.human_readable()}", fg=typer.colors.GREEN
    )
    for fmt, path in stats.written.items():
        typer.echo(f"  {fmt}: {path}")


# ---------------------------------------------------------------------------
# litkb review —— 统一审核队列 + CLI 审核器(§11 W21);UI 见 W22
# ---------------------------------------------------------------------------

review_app = typer.Typer(no_args_is_help=True, help="人工审核:统一队列 + 裁决(W21/W22)。")


def _load_pack_or_exit(domain: str):
    from litkb.config import DomainPackError, load_domain_pack

    try:
        return load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc


@review_app.command("list")
def review_list(
    domain: str = typer.Option(
        "domains/example", "--domain", "-d", help="领域包路径(提供阈值/抽样率)。"
    ),
    target_type: str = typer.Option(
        None, "--type", "-t", help="只看某类型:claim/document/entity/extraction。"
    ),
    include_sampled: bool = typer.Option(
        False, "--sampled", help="纳入抽检样本(自动通过的提取项)。"
    ),
    limit: int = typer.Option(20, "--limit", "-n", min=1, help="最多显示条数。"),
) -> None:
    """列出统一审核队列(只读)。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.models import get_engine, get_sessionmaker
    from litkb.review import REVIEW_TARGET_TYPES, build_queue

    if target_type is not None and target_type not in REVIEW_TARGET_TYPES:
        typer.secho(
            f"{_mark(False, err=True)} 未知类型 {target_type!r};"
            f"可选:{list(REVIEW_TARGET_TYPES)}",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    pack = _load_pack_or_exit(domain)
    types = (target_type,) if target_type else None

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            items = build_queue(
                session, target_types=types,
                confidence_threshold=pack.pipeline.extraction.confidence_threshold,
                include_sampled=include_sampled,
                sample_rate=pack.pipeline.review_sampling.extraction,
                limit=limit,
            )
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    if not items:
        typer.secho(f"{_mark(True)} 队列为空(无待审项)。", fg=typer.colors.GREEN)
        return
    typer.secho(f"{_mark(True)} 待审 {len(items)} 条:", fg=typer.colors.GREEN)
    for it in items:
        head = f"  [{it.target_type}#{it.target_id}] {it.reason}"
        if it.confidence is not None:
            head += f" · conf={it.confidence:.2f}"
        typer.echo(head)
        typer.echo(f"      {it.summary}")
        if it.source_span:
            typer.echo(f"      span: {it.source_span}")


@review_app.command("act")
def review_act(
    target_type: str = typer.Option(..., "--target-type", "-t", help="目标类型。"),
    target_id: int = typer.Option(..., "--target-id", "-i", help="目标 ID。"),
    verdict: str = typer.Option(..., "--verdict", "-v", help="accept/reject/edit/defer。"),
    reviewer: str = typer.Option(None, "--reviewer", help="审核者标识。"),
    note: str = typer.Option(None, "--note", help="备注。"),
    payload: str = typer.Option(None, "--payload", help="edit 修正值(JSON 字符串)。"),
) -> None:
    """对一条待审项落裁决:写 review_record + 回写对象状态。"""
    import json

    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.models import get_engine, get_sessionmaker
    from litkb.review import VERDICTS, record_review

    if verdict not in VERDICTS:
        typer.secho(
            f"{_mark(False, err=True)} 未知 verdict {verdict!r};可选:{list(VERDICTS)}",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    corrected = None
    if payload:
        try:
            corrected = json.loads(payload)
        except json.JSONDecodeError as exc:
            typer.secho(
                f"{_mark(False, err=True)} --payload 不是合法 JSON:{exc}",
                err=True, fg=typer.colors.RED,
            )
            raise typer.Exit(code=1) from None
    if verdict == "edit" and not corrected:
        typer.secho(
            f"{_mark(False, err=True)} edit 需 --payload 提供修正值(JSON)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            rec = record_review(
                session, target_type=target_type, target_id=target_id,
                verdict=verdict, reviewer=reviewer, corrected_payload=corrected,
                note=note,
            )
            rec_id = rec.id
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    typer.secho(
        f"{_mark(True)} 已记录 review_record #{rec_id}:{verdict} "
        f"→ {target_type}#{target_id}",
        fg=typer.colors.GREEN,
    )


@review_app.command("ui")
def review_ui() -> None:
    """启动 Streamlit 审核台(需 `pip install -e \".[ui]\"`)。"""
    import importlib.util
    import subprocess
    from pathlib import Path

    if importlib.util.find_spec("streamlit") is None:
        typer.secho(
            f"{_mark(False, err=True)} 未安装 streamlit;先 `pip install -e \".[ui]\"`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)
    import litkb.review

    app_path = Path(litkb.review.__file__).parent / "app.py"
    typer.secho(f"{_mark(True)} 启动审核台:streamlit run {app_path}", fg=typer.colors.GREEN)
    raise typer.Exit(code=subprocess.call(["streamlit", "run", str(app_path)]))


app.add_typer(review_app, name="review", help="人工审核:统一队列 + 裁决(W21/W22)。")


# ---------------------------------------------------------------------------
# litkb calibrate —— 校准引擎 Calibrator(W23/W24;§6 反馈改进机制)
# ---------------------------------------------------------------------------

calibrate_app = typer.Typer(
    no_args_is_help=True, help="校准:阈值/术语/few-shot 建议 + 人批应用(W23/W24)。"
)


@calibrate_app.command("run")
def calibrate_run(
    domain: str = typer.Option(
        "domains/example", "--domain", "-d", help="领域包路径(提供现行阈值/术语/schema)。"
    ),
    min_records: int = typer.Option(
        20, "--min", min=1, help="判定人审记录是否充足的阈值(默认 20)。"
    ),
    record: bool = typer.Option(
        False, "--record", help="把可落库建议(threshold/term/fewshot)写入 feedback_event。"
    ),
) -> None:
    """跑校准引擎,打印可读 diff 建议;--record 落库为待批准的 feedback_event。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.feedback import record_suggestions, render_report, run_calibration
    from litkb.models import get_engine, get_sessionmaker

    pack = _load_pack_or_exit(domain)
    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    events: list = []
    try:
        with session_factory() as session:
            report = run_calibration(session, pack, min_records=min_records)
            typer.echo(render_report(report))
            if record:
                events = record_suggestions(session, report)
                session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    if record:
        if events:
            ids = ", ".join(f"#{e.id}" for e in events)
            typer.secho(
                f"{_mark(True)} 已落库 {len(events)} 条建议(feedback_event {ids});"
                f"用 `litkb calibrate apply --id <n>` 批准。",
                fg=typer.colors.GREEN,
            )
        else:
            typer.secho(
                f"{_mark(True)} 无可落库建议(threshold/term/fewshot 均为空)。",
                fg=typer.colors.GREEN,
            )


@calibrate_app.command("list")
def calibrate_list(
    limit: int = typer.Option(50, "--limit", "-n", min=1, help="最多显示条数。"),
) -> None:
    """列出待批准的 feedback_event(applied=False)。"""
    from sqlalchemy import select
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.models import get_engine, get_sessionmaker
    from litkb.models.tables import FeedbackEvent

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            rows = session.execute(
                select(FeedbackEvent.id, FeedbackEvent.kind, FeedbackEvent.payload)
                .where(FeedbackEvent.applied.is_(False))
                .order_by(FeedbackEvent.id)
                .limit(limit)
            ).all()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    if not rows:
        typer.secho(f"{_mark(True)} 无待批准建议。", fg=typer.colors.GREEN)
        return
    from litkb.feedback import payload_problem

    typer.secho(f"{_mark(True)} 待批准 {len(rows)} 条:", fg=typer.colors.GREEN)
    for fid, kind, payload in rows:
        title = (payload or {}).get("title", "")
        problem = payload_problem(kind, payload)
        tag = "[可应用]" if problem is None else f"[需迁移:{problem}]"
        typer.echo(f"  #{fid} {tag} [{kind}] {title}")


@calibrate_app.command("apply")
def calibrate_apply(
    feedback_id: int = typer.Option(
        ..., "--id", "-i", min=1, help="要批准的 feedback_event id。"
    ),
    domain: str = typer.Option(
        "domains/example", "--domain", "-d", help="写回目标领域包路径(将被改动!)。"
    ),
) -> None:
    """批准一条建议:写回 Domain Pack(版本号 +1)+ 标记 applied=True。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.feedback import approve_and_apply
    from litkb.models import get_engine, get_sessionmaker

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    result: dict = {}
    try:
        with session_factory() as session:
            try:
                result = approve_and_apply(session, domain, feedback_id)
            except ValueError as exc:
                typer.secho(f"{_mark(False, err=True)} {exc}", err=True, fg=typer.colors.RED)
                raise typer.Exit(code=1) from None
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    cf, ov, nv = result["config_file"], result["old_version"], result["new_version"]
    if nv is not None:
        typer.secho(
            f"{_mark(True)} 已应用 #{feedback_id}({result['kind']}):{cf} 版本 {ov} → {nv}。",
            fg=typer.colors.GREEN,
        )
    else:
        typer.secho(
            f"{_mark(True)} 已应用 #{feedback_id}({result['kind']}):写入 {cf}"
            f"(few-shot 存储,无版本号)。",
            fg=typer.colors.GREEN,
        )


app.add_typer(calibrate_app, name="calibrate", help="校准引擎:建议 + 人批应用(W23/W24)。")


# ---------------------------------------------------------------------------
# litkb eval —— Golden set 回归评估工具链(W25;§6 评估闭环)
# ---------------------------------------------------------------------------

eval_app = typer.Typer(
    no_args_is_help=True, help="回归评估:golden set 跑 P/R + 分级准确率,对比上一版(W25)。"
)


@eval_app.command("run")
def eval_run(
    domain: str = typer.Option(
        "domains/example", "--domain", "-d", help="领域包路径(提供阈值/术语/线索/版本戳)。"
    ),
    golden: str = typer.Option(
        "tests/golden/example.jsonl", "--golden", "-g", help="golden set JSONL 路径。"
    ),
    reports_dir: str = typer.Option(
        "tests/golden/reports", "--reports-dir", help="历史报告目录(用于与上一版对比)。"
    ),
    save: bool = typer.Option(False, "--save", help="把本次报告落盘到 reports-dir。"),
) -> None:
    """对 golden set 跑回归,打印 P/R + 分级准确率,并与上一配置版本对比(无需数据库)。"""
    from litkb.eval import evaluate, find_prior, render_eval, save_report

    pack = _load_pack_or_exit(domain)
    try:
        report = evaluate(pack, golden)
    except FileNotFoundError as exc:
        typer.secho(
            f"{_mark(False, err=True)} {exc};先用 `litkb eval export-golden` 导出或手工准备。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    except ValueError as exc:
        typer.secho(
            f"{_mark(False, err=True)} golden 文件格式错误:{exc}", err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None

    prior = find_prior(reports_dir, report.config_version)
    typer.echo(render_eval(report, prior))
    if save:
        path = save_report(report, reports_dir)
        typer.secho(f"{_mark(True)} 报告已落盘:{path}", fg=typer.colors.GREEN)


@eval_app.command("export-golden")
def eval_export_golden(
    out: str = typer.Option(..., "--out", "-o", help="输出 JSONL 路径。"),
    domain: str = typer.Option(
        "domains/example", "--domain", "-d", help="领域包路径(占位,保持入参一致)。"
    ),
    kind: str = typer.Option(
        "relevance", "--kind", "-k", help="导出类型:relevance | grading。"
    ),
) -> None:
    """从人审结果导出 golden 候选(留出集),供人复核后纳入 tests/golden/。需数据库。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.eval import dump_golden
    from litkb.eval.data import collect_golden_from_reviews
    from litkb.models import get_engine, get_sessionmaker

    if kind not in ("relevance", "grading"):
        typer.secho(
            f"{_mark(False, err=True)} 未知 kind {kind!r}(应 relevance|grading)。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    records: list = []
    try:
        with session_factory() as session:
            records = collect_golden_from_reviews(session, kind=kind)
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在或结构过旧:请先运行 `litkb init`。",
            err=True, fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    path = dump_golden(records, out)
    typer.secho(
        f"{_mark(True)} 导出 {len(records)} 条 {kind} golden 候选 → {path};请人工复核后纳入。",
        fg=typer.colors.GREEN,
    )


app.add_typer(eval_app, name="eval", help="回归评估:golden set + 对比上一版(W25)。")



# ---------------------------------------------------------------------------
# litkb llm-smoke —— LLM / Embedding 冒烟测试(W4)
# ---------------------------------------------------------------------------


@app.command(name="llm-smoke")
def llm_smoke(
    prompt: str = typer.Option(
        "Respond with a single JSON object: {\"status\": \"ok\"}",
        "--prompt",
        help="发送给 LLM 的测试 prompt。",
    ),
    embed_text: str = typer.Option(
        "hello world",
        "--embed-text",
        help="用于 embedding 冒烟测试的文本。",
    ),
    skip_embedding: bool = typer.Option(
        False, "--skip-embedding", help="跳过 embedding 测试(未配置 embedding 时)。"
    ),
) -> None:
    """LLM / Embedding 冒烟测试:真实 API 调用 + 成本统计输出。"""
    from litkb.llm import (
        CostTracker,
        EmbeddingClient,
        EmbeddingRequest,
        LLMClient,
        LLMProviderError,
        LLMRequest,
        OpenAICompatProvider,
        ResponseCache,
    )
    from litkb.settings import get_settings

    settings = get_settings()
    if not settings.llm_api_key:
        typer.secho(
            f"{_mark(False, err=True)} LITKB_LLM_API_KEY 未设置"
            "(在 .env 或环境变量中配置)",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    tracker = CostTracker()
    cache = ResponseCache(settings.llm_cache_dir) if settings.llm_cache_dir else None

    # ---- LLM 补全测试 ----
    provider = OpenAICompatProvider(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        default_llm_model=settings.llm_model,
        default_embedding_model=settings.embedding_model,
        timeout=settings.llm_timeout,
    )
    llm = LLMClient(
        provider,
        cache=cache,
        cost_tracker=tracker,
        max_retries=settings.llm_max_retries,
        json_max_retries=settings.llm_json_max_retries,
    )

    typer.echo(f"LLM: {settings.llm_base_url} / {settings.llm_model}")
    try:
        req = LLMRequest(
            messages=[{"role": "user", "content": prompt}],
            json_mode=True,
        )
        resp = llm.complete(req)
        typer.secho(
            f"{_mark(True)} LLM 补全成功 ({resp.input_tokens}+{resp.output_tokens} tokens)",
            fg=typer.colors.GREEN,
        )
        preview = resp.content[:200] + ("..." if len(resp.content) > 200 else "")
        typer.echo(f"  响应: {preview}")
    except LLMProviderError as exc:
        typer.secho(
            f"{_mark(False, err=True)} LLM 补全失败:{exc}",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None

    # ---- Embedding 测试 ----
    if not skip_embedding:
        emb_base = settings.embedding_base_url or settings.llm_base_url
        emb_key = settings.embedding_api_key or settings.llm_api_key
        emb_provider = OpenAICompatProvider(
            api_key=emb_key,
            base_url=emb_base,
            default_embedding_model=settings.embedding_model,
            timeout=settings.llm_timeout,
        )
        emb_client = EmbeddingClient(
            emb_provider,
            cache=cache,
            cost_tracker=tracker,
            max_retries=settings.llm_max_retries,
        )

        typer.echo(f"Embedding: {emb_base} / {settings.embedding_model}")
        try:
            emb_resp = emb_client.embed(EmbeddingRequest(texts=[embed_text]))
            typer.secho(
                f"{_mark(True)} Embedding 成功"
                f" (维度 {emb_resp.dimensions}, {emb_resp.total_tokens} tokens)",
                fg=typer.colors.GREEN,
            )
        except LLMProviderError as exc:
            typer.secho(
                f"{_mark(False, err=True)} Embedding 失败:{exc}",
                err=True,
                fg=typer.colors.RED,
            )
            typer.secho(
                "  提示:如果 embedding 服务与 LLM 不在同一地址,"
                "可设置 LITKB_EMBEDDING_BASE_URL / LITKB_EMBEDDING_API_KEY。",
                err=True,
                fg=typer.colors.YELLOW,
            )
            raise typer.Exit(code=1) from None

    # ---- 成本统计 ----
    summary = tracker.summary()
    typer.echo("")
    typer.echo(summary.human_readable())

    if cache is not None:
        cache.close()
    provider.close()


# ---------------------------------------------------------------------------
# litkb domain —— Domain Pack 工具组(W2)
# ---------------------------------------------------------------------------

domain_app = typer.Typer(
    name="domain",
    no_args_is_help=True,
    help="Domain Pack 工具:校验领域包 / 从示例新建领域脚手架。",
)
app.add_typer(domain_app)


@domain_app.command("validate")
def domain_validate(
    path: str = typer.Argument(..., help="领域包根目录,如 domains/example"),
) -> None:
    """加载并校验领域包;失败时列出全部问题(文件 + 字段 + 人话)。"""
    from litkb.config import DomainPackError, load_domain_pack

    try:
        pack = load_domain_pack(path)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {exc.pack_root} 校验失败,"
            f"共 {len(exc.issues)} 个问题:",
            err=True,
            fg=typer.colors.RED,
        )
        for issue in exc.issues:
            typer.secho(f"  - {issue}", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1) from None
    typer.secho(f"{_mark(True)} 校验通过", fg=typer.colors.GREEN)
    typer.echo(pack.summary())


@domain_app.command("new")
def domain_new(
    name: str = typer.Argument(..., help="新领域名(将创建 domains/<name>/)"),
    template: str = typer.Option(
        "domains/example", "--template", help="脚手架来源领域包"
    ),
) -> None:
    """从示例包复制脚手架,新建一个领域目录(随后请逐文件改写为真实领域内容)。"""
    import shutil
    from pathlib import Path

    src = Path(template)
    dst = Path("domains") / name
    if dst.exists():
        typer.secho(
            f"{_mark(False, err=True)} {dst} 已存在,拒绝覆盖", err=True, fg=typer.colors.RED
        )
        raise typer.Exit(code=1)
    if not src.is_dir():
        typer.secho(f"{_mark(False, err=True)} 模板目录不存在:{src}", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1)
    shutil.copytree(src, dst)
    typer.secho(f"{_mark(True)} 已创建 {dst}(基于 {src})", fg=typer.colors.GREEN)
    typer.echo("下一步:逐文件替换为真实领域内容(domain.yaml 的 name 先改),")
    typer.echo(f"然后 `litkb domain validate {dst}` 校验。")


# ---------------------------------------------------------------------------
# litkb init / demo-seed —— 数据库建库与演示数据(W3)
# ---------------------------------------------------------------------------


def _alembic_config(db_url: str | None = None):
    """程序化 Alembic 配置:迁移目录随包定位,URL 与 Settings 单一事实来源。"""
    from pathlib import Path

    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option(
        "script_location", str(Path(__file__).resolve().parent / "models" / "migrations")
    )
    if db_url is not None:
        cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@app.command()
def init(
    sql: bool = typer.Option(
        False, "--sql", help="只打印将执行的 SQL,不连接数据库(离线预览)。"
    ),
) -> None:
    """建库/升级到最新表结构(alembic upgrade head;幂等,可反复执行)。"""
    import io

    from alembic import command as alembic_command

    if sql:
        buf = io.StringIO()
        cfg = _alembic_config(db_url="postgresql+psycopg://offline:offline@offline/offline")
        cfg.output_buffer = buf
        alembic_command.upgrade(cfg, "head", sql=True)
        typer.echo(buf.getvalue())
        return

    from sqlalchemy import text as sa_text
    from sqlalchemy.exc import OperationalError

    from litkb.models import get_engine
    from litkb.settings import get_settings

    settings = get_settings()
    db_url = str(settings.db_url)

    # ---- 本地零依赖路径:SQLite ----
    # SQLite 无需 Docker/Postgres/pgvector。直接用 ORM 元数据 create_all 建出最终结构
    # (ORM 已是迁移 0001–0004 之后的最终形态,且列类型对 SQLite 自适应)。
    if db_url.startswith("sqlite"):
        # 解析出 sqlite 文件路径并确保其父目录存在(否则 create_all 打不开文件)。
        from sqlalchemy.engine import make_url

        url = make_url(db_url)
        if url.database and url.database not in (":memory:", ""):
            db_path = Path(url.database)
            if not db_path.is_absolute():
                db_path = (Path.cwd() / db_path).resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
        engine = get_engine(db_url)
        # 确保所有表都已注册进 metadata 后再建表;ensure_schema 会:
        # 1) create_all 补齐缺表;2) 在 SQLite 上自愈历史 BIGINT 主键旧库
        #    (就地重建为 INTEGER,恢复自增,保留全部数据)。
        import litkb.models.tables  # noqa: F401
        from litkb.models import ensure_schema

        report = ensure_schema(engine)
        engine.dispose()
        if report.healed:
            typer.secho(
                f"{_mark(True)} 已修复历史旧库主键(BIGINT→INTEGER,数据无损): "
                + ", ".join(report.healed_tables),
                fg=typer.colors.YELLOW,
            )
        typer.secho(
            f"{_mark(True)} 数据库结构已就绪(SQLite · {db_url};无需 Docker,重复执行无副作用)",
            fg=typer.colors.GREEN,
        )
        return

    # ---- 云端原配路径:PostgreSQL + alembic 迁移 ----
    engine = get_engine(settings.db_url)
    try:
        with engine.connect() as conn:
            conn.execute(sa_text("SELECT 1"))
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{settings.db_url}", err=True,
            fg=typer.colors.RED,
        )
        typer.secho(f"  原因:{exc.orig}", err=True, fg=typer.colors.RED)
        typer.secho(
            "  排查:1) `docker compose up -d` 且 db 容器 healthy;"
            "2) .env 的 LITKB_DB_URL 指向正确主机/端口;"
            "3) 想要本地零依赖,可把 LITKB_DB_URL 改为 sqlite:///data/litkb.db。",
            err=True,
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    alembic_command.upgrade(_alembic_config(db_url=settings.db_url), "head")
    typer.secho(
        f"{_mark(True)} 数据库结构已就绪(alembic head;重复执行无副作用)", fg=typer.colors.GREEN
    )


@app.command(name="demo-seed")
def demo_seed(
    domain: str = typer.Option(
        "domains/example", "--domain", help="提供 config_version 戳的领域包路径。"
    ),
) -> None:
    """灌入最小演示数据(13.5;幂等,已播种则跳过)。先运行 `litkb init`。"""
    from sqlalchemy.exc import OperationalError, ProgrammingError

    from litkb.config import DomainPackError, load_domain_pack
    from litkb.models import get_engine, get_sessionmaker
    from litkb.models.seed import seed_demo

    try:
        pack = load_domain_pack(domain)
    except DomainPackError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 领域包 {domain} 校验失败,无法取 config_version 戳;"
            f"先 `litkb domain validate {domain}` 修复。",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    engine = get_engine()
    session_factory = get_sessionmaker(engine)
    try:
        with session_factory() as session:
            counts = seed_demo(session, pack)
            session.commit()
    except OperationalError as exc:
        typer.secho(
            f"{_mark(False, err=True)} 无法连接数据库:{exc.orig}", err=True, fg=typer.colors.RED
        )
        typer.secho("  先 `docker compose up -d`,再 `litkb init`。", err=True,
                    fg=typer.colors.YELLOW)
        raise typer.Exit(code=1) from None
    except ProgrammingError:
        typer.secho(
            f"{_mark(False, err=True)} 表不存在:请先运行 `litkb init` 建库。",
            err=True,
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from None
    finally:
        engine.dispose()

    if not counts:
        typer.secho(f"{_mark(True)} 演示数据已存在,跳过(幂等)", fg=typer.colors.GREEN)
        return
    summary = " · ".join(f"{table} +{n}" for table, n in counts.items())
    typer.secho(f"{_mark(True)} 演示数据已写入:{summary}", fg=typer.colors.GREEN)
    typer.echo("  提示:演示行均带 [DEMO] 前缀与全零 file_hash,与真实数据不混淆。")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
