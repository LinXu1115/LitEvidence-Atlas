"""Domain Pack 的 Pydantic 配置模型(架构文档 §3.1–3.6)。

约束总览:
- 领域无关:本模块只定义**结构与合法性**,不含任何具体领域词汇(§1)。
- 一切可版本化:每个顶层配置文件都携带 ``version`` 字段(§1),
  由 :class:`VersionedConfig` 统一提供。
- 字段级校验:所有跨字段/跨条目约束都用 Pydantic validator 表达,
  报错信息面向人类(W2 验收点),由 loader 统一翻译为 ConfigIssue。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal

import jinja2
import jsonschema
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# 基类
# ---------------------------------------------------------------------------


class StrictModel(BaseModel):
    """禁止未知字段:配置里出现拼错的键名时立刻报错,而不是被静默忽略。"""

    model_config = ConfigDict(extra="forbid")


class VersionedConfig(StrictModel):
    """携带 version 字段的顶层配置(§1"一切可版本化")。"""

    version: int = Field(ge=1, description="配置版本号,从 1 起;每次修改递增")


# ---------------------------------------------------------------------------
# domain.yaml —— 领域元信息
# ---------------------------------------------------------------------------


class DomainMeta(VersionedConfig):
    name: str = Field(min_length=1, description="领域标识名,如 empirical-se-demo")
    language: list[str] = Field(
        min_length=1, description="语料语言代码列表,如 ['en', 'zh']"
    )
    owner: str = Field(min_length=1, description="负责人")
    description: str = ""


# ---------------------------------------------------------------------------
# glossary.yaml —— 种子术语表(§3.1)
# ---------------------------------------------------------------------------


class GlossaryTerm(StrictModel):
    canonical: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    weight: float = Field(ge=0, description="相关性评分权重,≥ 0")
    category: str = Field(min_length=1)


class NegativeTerm(StrictModel):
    term: str = Field(min_length=1)
    weight: float = Field(lt=0, description="排除词权重必须为负数(出现即扣分)")


class Glossary(VersionedConfig):
    terms: list[GlossaryTerm] = Field(min_length=1)
    negative_terms: list[NegativeTerm] = Field(default_factory=list)

    @model_validator(mode="after")
    def _no_duplicate_or_conflicting_terms(self) -> Glossary:
        seen_canonical: dict[str, int] = {}
        for i, t in enumerate(self.terms):
            key = t.canonical.casefold()
            if key in seen_canonical:
                raise ValueError(
                    f"terms[{i}].canonical 与 terms[{seen_canonical[key]}] 重复:"
                    f"{t.canonical!r}——每个规范术语只能出现一次"
                )
            seen_canonical[key] = i
        for i, t in enumerate(self.terms):
            for alias in t.aliases:
                key = alias.casefold()
                if key in seen_canonical and seen_canonical[key] != i:
                    raise ValueError(
                        f"terms[{i}].aliases 含 {alias!r},"
                        f"但它已是 terms[{seen_canonical[key]}] 的 canonical——"
                        "别名不得与其他术语的规范名冲突"
                    )
        return self


# ---------------------------------------------------------------------------
# scoring.yaml —— 两阶段相关性评分(§3.2)
# ---------------------------------------------------------------------------


class RuleStage(StrictModel):
    method: Literal["weighted_term_match"] = "weighted_term_match"
    pass_threshold: float = Field(
        ge=0, le=1, description="粗筛通过阈值,0–1;低于此值直接 out-of-scope"
    )


class LLMStage(StrictModel):
    rubric: str = Field(min_length=1, description="评分量规,直接渲染进 prompt")
    in_scope_min: int = Field(ge=1, le=5, description="判为 in-scope 的最低分,1–5")
    borderline_range: tuple[int, int] = Field(
        description="命中此闭区间 → 强制进入人工审核队列"
    )

    @model_validator(mode="after")
    def _borderline_valid(self) -> LLMStage:
        lo, hi = self.borderline_range
        if not (1 <= lo <= hi <= 5):
            raise ValueError(
                f"borderline_range 必须是 1–5 内的合法闭区间 [低, 高],"
                f"实际为 [{lo}, {hi}]"
            )
        if hi >= self.in_scope_min:
            raise ValueError(
                f"borderline_range 上界({hi})必须小于 in_scope_min"
                f"({self.in_scope_min}),否则边界样本与 in-scope 区间重叠"
            )
        return self


class ScoringStages(StrictModel):
    rule_stage: RuleStage
    llm_stage: LLMStage


class Calibration(StrictModel):
    threshold_history: list[dict] = Field(
        default_factory=list, description="由反馈机制自动维护(§6),W2 仅保结构"
    )


class ScoringConfig(VersionedConfig):
    stages: ScoringStages
    calibration: Calibration = Field(default_factory=Calibration)


# ---------------------------------------------------------------------------
# normalization.yaml —— 实体规范化规则(§3.4)
# ---------------------------------------------------------------------------


class CaseFoldRule(StrictModel):
    type: Literal["case_fold"]


class AliasMapRule(StrictModel):
    type: Literal["alias_map"]


class UnitNormalizeRule(StrictModel):
    type: Literal["unit_normalize"]


class RegexRule(StrictModel):
    type: Literal["regex"]
    pattern: str
    replace: str

    @field_validator("pattern")
    @classmethod
    def _pattern_compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"正则表达式无法编译:{v!r}({exc})") from exc
        return v


NormalizationRule = Annotated[
    CaseFoldRule | AliasMapRule | UnitNormalizeRule | RegexRule,
    Field(discriminator="type"),
]


class MatchingPolicy(StrictModel):
    embedding_candidate_threshold: float = Field(ge=0, le=1)
    auto_merge_threshold: float = Field(ge=0, le=1)
    new_entity_policy: Literal["human_confirm", "auto_create"] = "human_confirm"

    @model_validator(mode="after")
    def _candidate_le_auto(self) -> MatchingPolicy:
        if self.embedding_candidate_threshold > self.auto_merge_threshold:
            raise ValueError(
                f"embedding_candidate_threshold"
                f"({self.embedding_candidate_threshold})不得大于 "
                f"auto_merge_threshold({self.auto_merge_threshold})——"
                "合并候选门槛必须低于(或等于)自动合并门槛"
            )
        return self


class EntityFieldSpec(StrictModel):
    """提取 payload 中承载实体提及的字段(W14 实体归一)。

    ``category`` 为据该字段新建候选实体时的默认类别(可空);精确/别名命中既有
    实体时不使用它。让\"哪些字段是实体\"这一领域知识留在 domains/(§1 领域无关)。
    """

    field: str = Field(min_length=1, description="提取 payload 中的字段名,如 subject")
    category: str | None = Field(
        default=None, description="据此字段新建候选实体的默认类别(对齐 glossary.category)"
    )


class NormalizationConfig(VersionedConfig):
    rules: list[NormalizationRule] = Field(min_length=1)
    matching: MatchingPolicy
    #: schema $id(如 "claim.v1")→ 承载实体提及的字段列表(W14)。
    #: 默认空 dict(向后兼容:旧 normalization.yaml 无此键仍可加载)。
    entity_fields: dict[str, list[EntityFieldSpec]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# evidence_tiers.yaml —— 证据等级(§3.5)
# ---------------------------------------------------------------------------


class EvidenceTier(StrictModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    criteria: list[str] = Field(default_factory=list)


class Aggregation(StrictModel):
    rule: Literal["best_tier_with_count"] = "best_tier_with_count"
    conflict_flag: bool = True
    #: 承载可聚合声明的提取 schema $id(如 "claim.v1");None → W17 聚合 no-op(领域无关:
    #: 核心不写死 "claim"。字段名也由配置给出,默认对齐 claim.schema.json 的约定字段。
    claim_schema: str | None = None
    subject_field: str = "subject"
    outcome_field: str = "outcome"
    direction_field: str = "direction"
    statement_field: str = "statement"


class EvidenceTiers(VersionedConfig):
    tiers: list[EvidenceTier] = Field(min_length=1)
    classifier_hints: dict[str, list[str]] = Field(default_factory=dict)
    aggregation: Aggregation = Field(default_factory=Aggregation)

    @model_validator(mode="after")
    def _validate_tiers(self) -> EvidenceTiers:
        ids = [t.id for t in self.tiers]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"tiers 中存在重复 id:{sorted(dupes)}")
        unknown = set(self.classifier_hints) - set(ids)
        if unknown:
            raise ValueError(
                f"classifier_hints 引用了未定义的 tier id:{sorted(unknown)}"
                f"(已定义:{ids})"
            )
        return self


# ---------------------------------------------------------------------------
# pipeline.yaml —— 运行参数(§3.6)
# ---------------------------------------------------------------------------

EXPORT_FORMATS = ("markdown", "jsonl", "csv", "bibtex")


class ChunkingConfig(StrictModel):
    strategy: Literal["structure_aware", "fixed"] = "structure_aware"
    target_tokens: int = Field(ge=50)
    overlap_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def _overlap_lt_target(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError(
                f"overlap_tokens({self.overlap_tokens})必须小于 "
                f"target_tokens({self.target_tokens})"
            )
        return self


class ExtractionRunConfig(StrictModel):
    model: str = Field(min_length=1)
    temperature: float = Field(ge=0, le=2)
    max_retries: int = Field(ge=0)
    batch_size: int = Field(ge=1)
    confidence_threshold: float = Field(
        default=0.6, ge=0, le=1,
        description="W13:提取物 confidence 低于此值 → 进人审队列(§5 ⑤ check3)",
    )


class ReviewSampling(StrictModel):
    relevance: float = Field(ge=0, le=1)
    extraction: float = Field(ge=0, le=1)
    grading: float = Field(ge=0, le=1)


class ExportConfig(StrictModel):
    formats: list[Literal[EXPORT_FORMATS]] = Field(min_length=1)  # type: ignore[valid-type]


class PipelineConfig(StrictModel):
    """pipeline.yaml 无 version 字段(§3.6 原文如此):运行参数随调随用,
    其变更通过 git 历史追踪,不参与产出记录的版本戳。"""

    chunking: ChunkingConfig
    extraction: ExtractionRunConfig
    review_sampling: ReviewSampling
    export: ExportConfig


# ---------------------------------------------------------------------------
# schemas/*.schema.json —— 提取模式(§3.3)
# ---------------------------------------------------------------------------

#: §1"证据可追溯":任何提取模式都必须强制这些字段
MANDATORY_SCHEMA_FIELDS = ("source_span", "confidence")


class ExtractionSchema(StrictModel):
    """单个 JSON Schema 提取模式的包装。

    校验两件事:
    1. 内容是合法的 JSON Schema(Draft 2020-12 元校验);
    2. ``required`` 包含 source_span 与 confidence(证据可追溯硬约束)。
    """

    schema_id: str = Field(min_length=1, description='取自 "$id",如 "claim.v2"')
    json_schema: dict

    @model_validator(mode="after")
    def _valid_and_traceable(self) -> ExtractionSchema:
        try:
            jsonschema.Draft202012Validator.check_schema(self.json_schema)
        except jsonschema.SchemaError as exc:
            raise ValueError(f"不是合法的 JSON Schema:{exc.message}") from exc
        required = self.json_schema.get("required", [])
        missing = [f for f in MANDATORY_SCHEMA_FIELDS if f not in required]
        if missing:
            raise ValueError(
                f"required 缺少证据可追溯必填字段 {missing}"
                f"(§1:每条结构化知识必须能回溯到原文片段)"
            )
        return self


# ---------------------------------------------------------------------------
# prompts/*.j2 —— 提示词模板
# ---------------------------------------------------------------------------

#: W2 只要求三个核心模板齐全;渲染语义留给 W9 / W12
MANDATORY_PROMPTS = ("relevance", "extraction", "grading")


class PromptTemplate(StrictModel):
    name: str = Field(min_length=1, description='文件名去扩展,如 "relevance"')
    source: str

    @model_validator(mode="after")
    def _jinja_compiles(self) -> PromptTemplate:
        try:
            jinja2.Environment().parse(self.source)
        except jinja2.TemplateSyntaxError as exc:
            raise ValueError(
                f"Jinja2 模板语法错误(第 {exc.lineno} 行):{exc.message}"
            ) from exc
        return self


# ---------------------------------------------------------------------------
# 聚合:DomainPack
# ---------------------------------------------------------------------------


class DomainPack(StrictModel):
    """一个完整加载并通过校验的领域配置包。"""

    root: Path
    meta: DomainMeta
    glossary: Glossary
    scoring: ScoringConfig
    normalization: NormalizationConfig
    evidence_tiers: EvidenceTiers
    pipeline: PipelineConfig
    schemas: dict[str, ExtractionSchema]  # 键 = schema_id
    prompts: dict[str, PromptTemplate]  # 键 = 模板名

    def summary(self) -> str:
        """人类可读摘要,供 ``litkb domain validate`` 输出。"""
        versions = (
            f"domain v{self.meta.version} · glossary v{self.glossary.version} · "
            f"scoring v{self.scoring.version} · normalization v{self.normalization.version} · "
            f"evidence_tiers v{self.evidence_tiers.version}"
        )
        return (
            f"领域包 {self.meta.name!r} @ {self.root}\n"
            f"  术语 {len(self.glossary.terms)} 条"
            f"(排除词 {len(self.glossary.negative_terms)} 条) · "
            f"证据层级 {len(self.evidence_tiers.tiers)} 级 · "
            f"提取模式 {len(self.schemas)} 个"
            f"({', '.join(sorted(self.schemas))}) · "
            f"提示词模板 {len(self.prompts)} 个\n"
            f"  版本:{versions}"
        )
