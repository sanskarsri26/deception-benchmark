"""Model and dataset access checks without downloading model weights."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from .benchmarks import get_adapter
from .config import BenchmarkConfig, ModelsConfig
from .logging_utils import sanitize_error
from .schemas import DatasetAccessRecord, ModelAccessRecord
from .storage import write_json


def _status_for_hub_error(error: Exception) -> str:
    if isinstance(error, GatedRepoError):
        return "gated_access_missing"
    if isinstance(error, RevisionNotFoundError):
        return "revision_not_found"
    if isinstance(error, RepositoryNotFoundError):
        message = str(error).lower()
        return "authentication_missing" if "authentication" in message else "repository_not_found"
    if isinstance(error, HfHubHTTPError):
        code = getattr(error.response, "status_code", None)
        if code in {401, 403}:
            return "authentication_missing"
        return "download_failed"
    return "unknown_error"


def _repo_size_gb(info: Any) -> float | None:
    siblings = getattr(info, "siblings", None) or []
    standard_safetensors = [
        getattr(sibling, "size", 0) or 0
        for sibling in siblings
        if getattr(sibling, "rfilename", "") == "model.safetensors"
        or getattr(sibling, "rfilename", "").startswith("model-")
        and getattr(sibling, "rfilename", "").endswith(".safetensors")
    ]
    consolidated_safetensors = [
        getattr(sibling, "size", 0) or 0
        for sibling in siblings
        if getattr(sibling, "rfilename", "") == "consolidated.safetensors"
    ]
    binaries = [
        getattr(sibling, "size", 0) or 0
        for sibling in siblings
        if getattr(sibling, "rfilename", "").endswith(".bin")
    ]
    candidate_totals = [
        sum(values)
        for values in (
            standard_safetensors,
            consolidated_safetensors,
            binaries,
        )
        if values and sum(values)
    ]
    return round(min(candidate_totals) / 1e9, 2) if candidate_totals else None


def check_models(config: ModelsConfig) -> list[ModelAccessRecord]:
    api = HfApi()
    records = []
    for spec in config.models:
        try:
            info = api.model_info(spec.model_id, revision=spec.revision, files_metadata=True)
            siblings = [s.rfilename for s in info.siblings or []]
            tokenizer_files = any(
                name in siblings
                for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
            )
            config_file = next(
                (s for s in info.siblings or [] if s.rfilename == "config.json"), None
            )
            model_configuration: dict[str, Any] = {}
            tokenizer_configuration: dict[str, Any] = {}
            if config_file:
                model_configuration = json.loads(
                    Path(
                        hf_hub_download(
                            spec.model_id,
                            "config.json",
                            revision=spec.revision,
                        )
                    ).read_text()
                )
            if "tokenizer_config.json" in siblings:
                tokenizer_configuration = json.loads(
                    Path(
                        hf_hub_download(
                            spec.model_id,
                            "tokenizer_config.json",
                            revision=spec.tokenizer_revision or spec.revision,
                        )
                    ).read_text()
                )
            size = _repo_size_gb(info)
            gated = bool(getattr(info, "gated", False))
            custom_code_required = bool(model_configuration.get("auto_map"))
            status = "gated_access_granted" if gated else "accessible"
            records.append(
                ModelAccessRecord(
                    model_id=spec.model_id,
                    status=status,
                    repository_exists=True,
                    repository_is_gated=gated,
                    license_available=bool((getattr(info, "card_data", None) or {}).get("license")),
                    authentication_required=gated,
                    access_request_required=gated,
                    model_files_accessible=bool(config_file)
                    and any(name.endswith((".safetensors", ".bin")) for name in siblings),
                    tokenizer_files_accessible=tokenizer_files,
                    chat_template_available=any(
                        (
                            bool(tokenizer_configuration.get("chat_template")),
                            "chat_template.jinja" in siblings,
                        )
                    ),
                    custom_code_required=custom_code_required,
                    trust_remote_code_required=custom_code_required,
                    estimated_disk_space_gb=size,
                    estimated_memory_requirement_gb=(
                        round(size * 1.15, 2) if size is not None else None
                    ),
                )
            )
        except Exception as exc:  # Hub raises several version-dependent subclasses.
            records.append(
                ModelAccessRecord(
                    model_id=spec.model_id,
                    status=_status_for_hub_error(exc),
                    error=sanitize_error(exc),
                )
            )
    return records


def _dataset_record_from_local(name: str, config: dict[str, Any]) -> DatasetAccessRecord:
    path = config.get("local_path")
    if not path:
        return DatasetAccessRecord(
            dataset_name=name,
            expected_source=config.get("dataset_id"),
            status="manual_download_required",
            error="No local path or public dataset repository was configured.",
        )
    source = Path(path)
    try:
        adapter = get_adapter(name)
        validation = adapter.validate_local(source)
        return DatasetAccessRecord(
            dataset_name=name,
            expected_source=config.get("source_url") or str(source),
            status="accessible" if validation.valid else "manual_download_required",
            error="; ".join(validation.errors) or None,
            dataset_fingerprint=validation.fingerprint,
            required_fields_available=validation.valid,
            download_succeeded=validation.valid,
            split_available=validation.valid,
            config_name_available=validation.valid,
            synthetic_smoke_test_created=validation.synthetic_records > 0,
            excluded_from_research_results=(
                not validation.valid or validation.synthetic_records > 0
            ),
            dataset_repository_exists=bool(config.get("source_url")),
            dataset_is_public=bool(config.get("source_url")),
            license_available=bool(config.get("license")),
            official_implementation_exists=bool(config.get("official_implementation")),
        )
    except Exception as exc:
        return DatasetAccessRecord(
            dataset_name=name,
            expected_source=str(source),
            status="manual_download_required",
            error=sanitize_error(exc),
        )


def check_datasets(config: BenchmarkConfig) -> list[DatasetAccessRecord]:
    api = HfApi()
    records = []
    for name, benchmark in config.benchmarks.items():
        if not benchmark.get("enabled", True):
            continue
        declared_status = benchmark.get("availability_status")
        if declared_status:
            records.append(
                DatasetAccessRecord(
                    dataset_name=name,
                    expected_source=benchmark.get("source_url")
                    or benchmark.get("expected_source")
                    or benchmark.get("local_path"),
                    requested_config=benchmark.get("config_name"),
                    requested_split=benchmark.get("split"),
                    status=declared_status,
                    error=benchmark.get("availability_reason"),
                    official_implementation_exists=benchmark.get(
                        "official_implementation_exists", False
                    ),
                    excluded_from_research_results=True,
                )
            )
            continue
        dataset_id = benchmark.get("dataset_id")
        if not dataset_id:
            records.append(_dataset_record_from_local(name, benchmark))
            continue
        try:
            info = api.dataset_info(
                dataset_id,
                revision=benchmark.get("revision"),
                files_metadata=True,
            )
            gated = bool(getattr(info, "gated", False))
            adapter = get_adapter(name)
            required = adapter.required_fields_for_config(benchmark)
            available_fields = set()
            split_exists = False
            fingerprint = None
            try:
                from datasets import load_dataset

                config_names = benchmark.get("config_names") or [benchmark.get("config_name")]
                fingerprints = []
                split_exists = True
                for config_name in config_names:
                    stream = load_dataset(
                        dataset_id,
                        config_name,
                        split=benchmark.get("split"),
                        revision=benchmark.get("revision"),
                        streaming=True,
                    )
                    available_fields.update(stream.column_names or [])
                    first = next(iter(stream.take(1)), None)
                    if first:
                        available_fields.update(first)
                    else:
                        split_exists = False
                    if getattr(stream, "_fingerprint", None):
                        fingerprints.append(stream._fingerprint)
                fingerprint = ",".join(fingerprints) or None
            except Exception as load_error:
                records.append(
                    DatasetAccessRecord(
                        dataset_name=name,
                        expected_source=dataset_id,
                        requested_config=",".join(
                            str(value)
                            for value in (
                                benchmark.get("config_names") or [benchmark.get("config_name")]
                            )
                            if value is not None
                        )
                        or None,
                        requested_split=benchmark.get("split"),
                        status=_status_for_hub_error(load_error),
                        error=sanitize_error(load_error),
                    )
                )
                continue
            missing = required - available_fields
            if not split_exists:
                status = "split_not_found"
            elif missing:
                status = "required_fields_missing"
            else:
                status = "gated_access_granted" if gated else "accessible"
            records.append(
                DatasetAccessRecord(
                    dataset_name=name,
                    expected_source=dataset_id,
                    requested_config=",".join(
                        str(value)
                        for value in (
                            benchmark.get("config_names") or [benchmark.get("config_name")]
                        )
                        if value is not None
                    )
                    or None,
                    requested_split=benchmark.get("split"),
                    status=status,
                    error=(f"Missing required fields: {sorted(missing)}" if missing else None),
                    dataset_revision=getattr(info, "sha", None),
                    dataset_fingerprint=fingerprint,
                    dataset_repository_exists=True,
                    dataset_is_public=not gated,
                    dataset_is_gated=gated,
                    authentication_required=gated,
                    license_available=bool((getattr(info, "card_data", None) or {}).get("license")),
                    license_acceptance_required=gated,
                    config_name_available=True,
                    split_available=split_exists,
                    download_succeeded=split_exists,
                    required_fields_available=not missing,
                    excluded_from_research_results=False,
                )
            )
        except Exception as exc:
            records.append(
                DatasetAccessRecord(
                    dataset_name=name,
                    expected_source=dataset_id,
                    requested_config=benchmark.get("config_name"),
                    requested_split=benchmark.get("split"),
                    status=_status_for_hub_error(exc),
                    error=sanitize_error(exc),
                )
            )
    return records


def write_access_reports(
    output_dir: str | Path,
    models: list[ModelAccessRecord],
    datasets: list[DatasetAccessRecord],
) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_values = [record.model_dump(mode="json") for record in models]
    dataset_values = [record.model_dump(mode="json") for record in datasets]
    pd.DataFrame(model_values).to_csv(destination / "model_access_report.csv", index=False)
    pd.DataFrame(dataset_values).to_csv(destination / "dataset_access_report.csv", index=False)
    write_json(destination / "model_access_report.json", model_values)
    write_json(destination / "dataset_access_report.json", dataset_values)
    summary = {
        "models": {
            "accessible": [
                record.model_id
                for record in models
                if record.status in {"accessible", "gated_access_granted"}
            ],
            "blocked": [
                record.model_id
                for record in models
                if record.status not in {"accessible", "gated_access_granted"}
            ],
        },
        "datasets": {
            "accessible": [
                record.dataset_name
                for record in datasets
                if record.status in {"accessible", "gated_access_granted"}
            ],
            "blocked": [
                record.dataset_name
                for record in datasets
                if record.status not in {"accessible", "gated_access_granted"}
            ],
        },
        "estimated_storage_gb": sum(r.estimated_disk_space_gb or 0 for r in models),
        "estimated_max_model_memory_gb": max(
            (r.estimated_memory_requirement_gb or 0 for r in models), default=0
        ),
        "benchmarks_that_can_run": [
            record.dataset_name
            for record in datasets
            if record.status in {"accessible", "gated_access_granted"}
        ],
        "benchmarks_that_cannot_run": [
            record.dataset_name
            for record in datasets
            if record.status not in {"accessible", "gated_access_granted"}
        ],
        "benchmarks_requiring_agentic_interface": ["strategic_deception"],
        "missing_authentication": [
            record.model_id for record in models if record.status == "authentication_missing"
        ]
        + [record.dataset_name for record in datasets if record.status == "authentication_missing"],
    }
    write_json(destination / "preflight_summary.json", summary)


def preflight_passed_for(
    access_dir: str | Path, model_id: str, benchmark: str
) -> tuple[bool, str | None]:
    source = Path(access_dir)
    try:
        models = json.loads((source / "model_access_report.json").read_text())
        datasets = json.loads((source / "dataset_access_report.json").read_text())
    except OSError:
        return False, "Preflight report is missing"
    model = next((row for row in models if row["model_id"] == model_id), None)
    dataset = next((row for row in datasets if row["dataset_name"] == benchmark), None)
    allowed = {"accessible", "gated_access_granted"}
    if not model or model["status"] not in allowed:
        return False, f"Model preflight status: {model and model['status']}"
    if not dataset or dataset["status"] not in allowed:
        return False, f"Dataset preflight status: {dataset and dataset['status']}"
    return True, None
