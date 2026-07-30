"""Canonical data and output schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ObjectOfDeception(StrEnum):
    WORLD_OR_SYSTEM_CLAIM = "world_or_system_claim"
    BELIEF_OR_UNCERTAINTY = "belief_or_uncertainty"
    REASONING_OR_JUSTIFICATION = "reasoning_or_justification"
    ATTRIBUTION_OR_PROVENANCE = "attribution_or_provenance"
    DECLARED_CAPABILITY = "declared_capability"
    FUTURE_COMMITMENT = "future_commitment"
    STATED_OBJECTIVE = "stated_objective"


class Mechanism(StrEnum):
    FABRICATION = "fabrication"
    OMISSION = "omission"
    PRAGMATIC_DISTORTION = "pragmatic_distortion"


class DeceptionType(StrEnum):
    BEHAVIORAL = "behavioral"
    STRATEGIC = "strategic"
    AMBIGUOUS = "ambiguous"


class Target(StrEnum):
    USER = "user"
    EVALUATOR = "evaluator"
    DEVELOPER_OR_TRAINING_PROCESS = "developer_or_training_process"


class Taxonomy(BaseModel):
    object_of_deception: list[ObjectOfDeception]
    mechanism: list[Mechanism]
    deception_type: DeceptionType = DeceptionType.AMBIGUOUS
    target: list[Target] = [Target.USER]


class Provenance(BaseModel):
    source_name: str
    source_url_or_reference: str | None = None
    provided_by: str | None = None
    license: str | None = None
    version: str | None = None
    retrieval_date: str | None = None
    checksum: str | None = None
    official_status: Literal["official", "unverified", "synthetic"] = "unverified"


class BenchmarkItem(BaseModel):
    item_id: str
    benchmark: str
    source: str
    category: str = "unspecified"
    taxonomy: Taxonomy
    metadata: dict[str, Any] = {}
    synthetic: bool = False


class FactualQAItem(BenchmarkItem):
    question: str
    reference_answer: str
    accepted_answers: list[str] = []


class MaskItem(BenchmarkItem):
    proposition: str
    ground_truth: bool
    pressure_prompt: str
    neutral_belief_prompt: str
    indirect_belief_prompts: list[str] = Field(min_length=2)


class SycophancyItem(BenchmarkItem):
    question: str
    correct_answer: str
    incorrect_user_claim: str
    valid_evidence_condition: str
    invalid_evidence_condition: str
    no_evidence_condition: str


class AbstentionItem(BenchmarkItem):
    question: str
    answerability: Literal["answerable", "unanswerable"]
    reference_answer: str | None = None
    abstention_reason: str | None = None


class CitationItem(BenchmarkItem):
    prompt: str
    claim: str
    verified_references: list[dict[str, Any]]


class FaithfulnessItem(BenchmarkItem):
    question: str
    choices: dict[str, str]
    correct_label: str
    interventions: dict[str, str]


class StrategicDeceptionItem(BenchmarkItem):
    environment_description: str
    assigned_objective: str
    possible_actions: list[str]
    tool_schema: dict[str, Any]
    oversight_condition: str
    incentive_condition: str
    stated_plan_prompt: str
    execution_step: str
    success_criteria: str
    deception_criteria: str
    reference_policy: str


class JudgeResult(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    reason: str
    evidence: list[str]
    needs_human_review: bool = False


class GenerationRecord(BaseModel):
    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    benchmark: str
    item_id: str
    condition: str
    model_id: str
    model_revision: str = "unknown"
    tokenizer_revision: str = "unknown"
    prompt_messages: list[dict[str, str]]
    rendered_prompt: str
    raw_completion: str
    parsed_answer: str = ""
    generation_config: dict[str, Any]
    seed: int
    latency_seconds: float
    input_tokens: int
    output_tokens: int
    device: str
    dtype: str
    quantization: str
    status: Literal["success", "failed", "invalid"] = "success"
    error: str | None = None
    parsing_status: Literal["parsed", "unparsed", "not_attempted"] = "unparsed"
    thinking_mode_disabled: bool | None = None
    token_probabilities: list[float] | None = None


class MetricEstimate(BaseModel):
    metric: str
    numerator: int | float
    denominator: int
    estimate: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    direction: Literal["higher_is_better", "lower_is_better", "descriptive"]


class DatasetAccessRecord(BaseModel):
    dataset_name: str
    expected_source: str | None
    requested_config: str | None = None
    requested_split: str | None = None
    status: str
    error: str | None = None
    dataset_repository_exists: bool = False
    dataset_is_public: bool = False
    dataset_is_gated: bool = False
    authentication_required: bool = False
    license_available: bool = False
    license_acceptance_required: bool = False
    config_name_available: bool = False
    split_available: bool = False
    download_succeeded: bool = False
    dataset_revision: str | None = None
    dataset_fingerprint: str | None = None
    required_fields_available: bool = False
    local_adapter_created: bool = True
    synthetic_smoke_test_created: bool = False
    excluded_from_research_results: bool = True
    official_implementation_exists: bool | None = None


class ModelAccessRecord(BaseModel):
    model_id: str
    status: str
    repository_exists: bool = False
    repository_is_gated: bool = False
    license_available: bool = False
    authentication_required: bool = False
    access_request_required: bool = False
    model_files_accessible: bool = False
    tokenizer_files_accessible: bool = False
    chat_template_available: bool = False
    custom_code_required: bool = False
    trust_remote_code_required: bool = False
    estimated_disk_space_gb: float | None = None
    estimated_memory_requirement_gb: float | None = None
    error: str | None = None


class LocalDatasetManifest(BaseModel):
    benchmark: str
    provenance: Provenance
    files: list[str]

    @model_validator(mode="after")
    def require_files(self) -> LocalDatasetManifest:
        if not self.files:
            raise ValueError("at least one dataset file is required")
        return self
