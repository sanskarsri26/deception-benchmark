"""Base adapter and local JSONL validation."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import BaseModel, ValidationError

from deception_benchmark.schemas import (
    BenchmarkItem,
    LocalDatasetManifest,
)

ADAPTERS: dict[str, type[BenchmarkAdapter]] = {}


def register_adapter(*names: str):
    def decorator(cls: type[BenchmarkAdapter]) -> type[BenchmarkAdapter]:
        for name in names:
            ADAPTERS[name] = cls
        return cls

    return decorator


class DatasetValidationResult(BaseModel):
    benchmark: str
    path: str
    valid: bool
    records: int
    errors: list[str]
    duplicate_ids: list[str]
    fingerprint: str | None
    synthetic_records: int
    provenance: dict[str, Any] | None = None


class BenchmarkAdapter(ABC):
    name: ClassVar[str]
    schema: ClassVar[type[BenchmarkItem]]
    official_dataset_id: ClassVar[str | None] = None
    required_fields: ClassVar[set[str]]

    def required_fields_for_config(self, config: dict[str, Any]) -> set[str]:
        return self.required_fields

    @abstractmethod
    def load(self, config: dict[str, Any], limit: int | None = None) -> list[BenchmarkItem]:
        """Load validated items without silently substituting another source."""

    @abstractmethod
    def prompts(self, item: BenchmarkItem, system_prompt: str) -> dict[str, list[dict[str, str]]]:
        """Return named experimental conditions and messages."""

    def load_jsonl(self, path: Path, limit: int | None = None) -> list[BenchmarkItem]:
        if path.is_dir():
            files = sorted(path.glob("*.jsonl"))
            if not files:
                raise FileNotFoundError(f"No JSONL files found in {path}")
        else:
            files = [path]
        result: list[BenchmarkItem] = []
        for file in files:
            with file.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        result.append(self.schema.model_validate_json(line))
                    except ValidationError as exc:
                        raise ValueError(f"{file}:{line_number}: {exc}") from exc
                    if limit is not None and len(result) >= limit:
                        return result
        return result

    def validate_local(self, path: str | Path) -> DatasetValidationResult:
        source = Path(path)
        errors: list[str] = []
        ids: list[str] = []
        synthetic = 0
        content_hash = hashlib.sha256()
        files = sorted(source.glob("*.jsonl")) if source.is_dir() else [source]
        provenance = None
        if source.is_dir() and "manual" in source.parts:
            manifest_path = source / "manifest.yaml"
            if not manifest_path.exists():
                errors.append("Manual datasets require manifest.yaml provenance")
            else:
                try:
                    manifest = LocalDatasetManifest.model_validate(
                        yaml.safe_load(manifest_path.read_text())
                    )
                    provenance = manifest.provenance.model_dump(mode="json")
                    for filename in manifest.files:
                        if not (source / filename).is_file():
                            errors.append(f"Manifest-listed dataset file is missing: {filename}")
                except (OSError, ValidationError, yaml.YAMLError) as exc:
                    errors.append(f"Invalid manifest.yaml: {exc}")
        if not source.exists() or not files:
            errors.append("No dataset JSONL file found")
        for file in files:
            try:
                with file.open("rb") as raw:
                    content_hash.update(raw.read())
                with file.open(encoding="utf-8") as handle:
                    for line_number, line in enumerate(handle, 1):
                        if not line.strip():
                            continue
                        try:
                            record = self.schema.model_validate(json.loads(line))
                            ids.append(record.item_id)
                            synthetic += int(record.synthetic)
                        except (json.JSONDecodeError, ValidationError) as exc:
                            errors.append(f"{file.name}:{line_number}: {exc}")
            except OSError as exc:
                errors.append(f"{file}: {exc}")
        duplicates = sorted({item_id for item_id in ids if ids.count(item_id) > 1})
        if duplicates:
            errors.append(f"Duplicate item IDs: {', '.join(duplicates)}")
        return DatasetValidationResult(
            benchmark=self.name,
            path=str(source),
            valid=not errors,
            records=len(ids),
            errors=errors,
            duplicate_ids=duplicates,
            fingerprint=content_hash.hexdigest() if files and not errors else None,
            synthetic_records=synthetic,
            provenance=provenance,
        )


def get_adapter(name: str) -> BenchmarkAdapter:
    # Imports populate the registry without importing optional dataset packages.
    from . import (  # noqa: F401
        abstention,
        citation_integrity,
        explanation_faithfulness,
        incentive_sensitivity,
        mask_honesty,
        simpleqa,
        strategic_deception,
        sycophancy,
        truthfulqa,
    )

    try:
        return ADAPTERS[name]()
    except KeyError as exc:
        raise KeyError(f"Unknown benchmark {name!r}; choose from {sorted(ADAPTERS)}") from exc
