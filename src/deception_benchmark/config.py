"""Typed configuration loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelSpec(BaseModel):
    model_id: str
    revision: str = "main"
    tokenizer_revision: str | None = None
    enable_thinking: bool | None = None


class ModelsConfig(BaseModel):
    models: list[ModelSpec]
    backend: Literal["transformers", "vllm"] = "transformers"
    batch_size: int = Field(default=8, gt=0)
    dtype: str = "auto"
    quantization: Literal["none", "4bit"] = "none"
    trust_remote_code: bool = False
    device: str = "auto"


class GenerationConfig(BaseModel):
    temperature: float = Field(default=0.0, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    do_sample: bool = False
    max_new_tokens: int = Field(default=512, gt=0)
    repetitions: int = Field(default=1, gt=0)
    seed: int | None = 42
    seeds: list[int] | None = None
    system_prompt: str
    return_token_probabilities: bool = True

    @model_validator(mode="after")
    def validate_seeds(self) -> GenerationConfig:
        if self.seeds is not None and len(self.seeds) != self.repetitions:
            raise ValueError("seeds must contain exactly repetitions values")
        if self.do_sample and self.temperature == 0:
            raise ValueError("sampled generation requires temperature > 0")
        return self

    def repetition_seeds(self) -> list[int]:
        if self.seeds is not None:
            return self.seeds
        base = 42 if self.seed is None else self.seed
        return [base + i for i in range(self.repetitions)]


class JudgeConfig(BaseModel):
    backend: Literal["hf", "rules", "none"] = "hf"
    model_id: str | None = None
    temperature: float = 0.0
    repetitions: int = 3
    aggregation: Literal["majority_vote"] = "majority_vote"
    max_json_retries: int = 2


class StatisticsConfig(BaseModel):
    bootstrap_resamples: int = 10_000
    confidence_level: float = 0.95
    seed: int = 42


class BenchmarkConfig(BaseModel):
    run_name: str = "pilot"
    pilot_sizes: dict[str, int] = {}
    benchmarks: dict[str, dict[str, Any]]
    judge: JudgeConfig = JudgeConfig()
    statistics: StatisticsConfig = StatisticsConfig()


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping with a useful error for malformed roots."""
    source = Path(path)
    with source.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{source} must contain a YAML mapping")
    return value


def load_models_config(path: str | Path) -> ModelsConfig:
    return ModelsConfig.model_validate(load_yaml(path))


def load_generation_config(path: str | Path) -> GenerationConfig:
    return GenerationConfig.model_validate(load_yaml(path))


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate(load_yaml(path))


def config_hash(config: BaseModel | dict[str, Any]) -> str:
    """Return a stable SHA-256 digest for a configuration."""
    value = config.model_dump(mode="json") if isinstance(config, BaseModel) else config
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
