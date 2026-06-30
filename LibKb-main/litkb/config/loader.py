"""Domain Pack 加载入口。

职责:
1. 按 §3 的包结构读取全部配置文件;
2. 缺文件 / YAML、JSON 语法错 / Pydantic 校验错 →
   全部翻译为 :class:`ConfigIssue`(文件 + 字段路径 + 人话),聚合后一次抛出;
3. 全部通过 → 返回 :class:`DomainPack`。

领域无关性:本模块对配置**内容**零假设,任何符合结构的领域目录都能加载。
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from litkb.config.errors import ConfigIssue, DomainPackError
from litkb.config.models import (
    MANDATORY_PROMPTS,
    DomainMeta,
    DomainPack,
    EvidenceTiers,
    ExtractionSchema,
    Glossary,
    NormalizationConfig,
    PipelineConfig,
    PromptTemplate,
    ScoringConfig,
)

#: 包根下必须存在的 YAML 文件 → 对应模型
_YAML_FILES = {
    "domain.yaml": DomainMeta,
    "glossary.yaml": Glossary,
    "scoring.yaml": ScoringConfig,
    "normalization.yaml": NormalizationConfig,
    "evidence_tiers.yaml": EvidenceTiers,
    "pipeline.yaml": PipelineConfig,
}


def _loc_to_str(loc: tuple) -> str:
    """Pydantic 的 loc 元组 → 'terms[2].weight' 风格的字段路径。"""
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            parts[-1] = f"{parts[-1]}[{item}]" if parts else f"[{item}]"
        else:
            parts.append(str(item))
    return ".".join(parts) or "<根>"


def _translate_validation_error(file: str, exc: ValidationError) -> list[ConfigIssue]:
    issues = []
    for err in exc.errors():
        loc = err["loc"]
        # 判别联合的 loc 会带上联合标签(如 'regex'),保留它有助定位
        issues.append(ConfigIssue(file=file, locator=_loc_to_str(loc), message=err["msg"]))
    return issues


def load_domain_pack(path: str | Path) -> DomainPack:
    """加载并校验一个 Domain Pack。

    Args:
        path: 领域包根目录(含 domain.yaml 等)。

    Returns:
        通过全部校验的 :class:`DomainPack`。

    Raises:
        DomainPackError: 任何问题——携带完整 issue 清单。
    """
    root = Path(path)
    issues: list[ConfigIssue] = []

    if not root.is_dir():
        raise DomainPackError(
            str(root),
            [ConfigIssue(file="<包根>", locator="<目录>", message=f"目录不存在:{root}")],
        )

    # ---- 1) YAML 配置 ----
    parsed: dict[str, object] = {}
    for fname, model in _YAML_FILES.items():
        fpath = root / fname
        if not fpath.is_file():
            issues.append(
                ConfigIssue(file=fname, locator="<文件>", message="必需文件缺失")
            )
            continue
        try:
            raw = yaml.safe_load(fpath.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            where = f"第 {mark.line + 1} 行" if mark else "未知位置"
            issues.append(
                ConfigIssue(
                    file=fname,
                    locator="<语法>",
                    message=f"YAML 解析失败({where}):{getattr(exc, 'problem', exc)}",
                )
            )
            continue
        if not isinstance(raw, dict):
            issues.append(
                ConfigIssue(
                    file=fname,
                    locator="<根>",
                    message=f"顶层必须是映射(键值对),实际是 {type(raw).__name__}",
                )
            )
            continue
        try:
            parsed[fname] = model.model_validate(raw)
        except ValidationError as exc:
            issues.extend(_translate_validation_error(fname, exc))

    # ---- 2) schemas/*.schema.json ----
    schemas: dict[str, ExtractionSchema] = {}
    schemas_dir = root / "schemas"
    schema_files = sorted(schemas_dir.glob("*.schema.json")) if schemas_dir.is_dir() else []
    if not schema_files:
        issues.append(
            ConfigIssue(
                file="schemas/",
                locator="<目录>",
                message="至少需要一个 *.schema.json 提取模式(§3.3)",
            )
        )
    for fpath in schema_files:
        rel = f"schemas/{fpath.name}"
        try:
            doc = json.loads(fpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append(
                ConfigIssue(
                    file=rel,
                    locator="<语法>",
                    message=f"JSON 解析失败(第 {exc.lineno} 行):{exc.msg}",
                )
            )
            continue
        schema_id = doc.get("$id") if isinstance(doc, dict) else None
        if not schema_id:
            issues.append(
                ConfigIssue(file=rel, locator="$id", message='缺少 "$id"(如 "claim.v2")')
            )
            continue
        try:
            schema = ExtractionSchema(schema_id=schema_id, json_schema=doc)
        except ValidationError as exc:
            issues.extend(_translate_validation_error(rel, exc))
            continue
        if schema_id in schemas:
            issues.append(
                ConfigIssue(file=rel, locator="$id", message=f'"$id" 重复:{schema_id!r}')
            )
            continue
        schemas[schema_id] = schema

    # ---- 3) prompts/*.j2 ----
    prompts: dict[str, PromptTemplate] = {}
    prompts_dir = root / "prompts"
    for fpath in sorted(prompts_dir.glob("*.j2")) if prompts_dir.is_dir() else []:
        name = fpath.stem
        try:
            prompts[name] = PromptTemplate(
                name=name, source=fpath.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            issues.extend(_translate_validation_error(f"prompts/{fpath.name}", exc))
    missing_prompts = [p for p in MANDATORY_PROMPTS if p not in prompts]
    for p in missing_prompts:
        issues.append(
            ConfigIssue(
                file=f"prompts/{p}.j2", locator="<文件>", message="核心提示词模板缺失"
            )
        )

    if issues:
        raise DomainPackError(str(root), issues)

    return DomainPack(
        root=root,
        meta=parsed["domain.yaml"],  # type: ignore[arg-type]
        glossary=parsed["glossary.yaml"],  # type: ignore[arg-type]
        scoring=parsed["scoring.yaml"],  # type: ignore[arg-type]
        normalization=parsed["normalization.yaml"],  # type: ignore[arg-type]
        evidence_tiers=parsed["evidence_tiers.yaml"],  # type: ignore[arg-type]
        pipeline=parsed["pipeline.yaml"],  # type: ignore[arg-type]
        schemas=schemas,
        prompts=prompts,
    )


def config_version_stamp(pack: DomainPack) -> str:
    """五个顶层配置版本压成单列字符串戳(D11,§1"一切可版本化")。

    格式:``domain=1;glossary=1;scoring=1;normalization=1;evidence_tiers=1``。
    所有产出记录的 ``config_version`` 列统一写入此戳(Tip 6),
    后期据此判断哪些记录因配置升版需要重跑。
    """
    return (
        f"domain={pack.meta.version};"
        f"glossary={pack.glossary.version};"
        f"scoring={pack.scoring.version};"
        f"normalization={pack.normalization.version};"
        f"evidence_tiers={pack.evidence_tiers.version}"
    )
