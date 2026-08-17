"""Benchmark orchestration with immediate persistence and explicit deviations."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from .benchmarks import get_adapter
from .config import BenchmarkConfig, GenerationConfig, ModelsConfig, config_hash
from .logging_utils import sanitize_error
from .model_runner import create_model_runner
from .preflight import preflight_passed_for
from .schemas import BenchmarkItem, GenerationRecord
from .storage import append_jsonl, environment_manifest, write_json

LOGGER = logging.getLogger(__name__)


def _completed_keys(raw_dir: Path) -> set[tuple[str, str, str, str, int]]:
    keys = set()
    for path in raw_dir.glob("*.jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["status"] == "success":
                    keys.add(
                        (
                            row["model_id"],
                            row["benchmark"],
                            row["item_id"],
                            row["condition"],
                            row["seed"],
                        )
                    )
    return keys


def reconcile_run_manifest(
    run_path: str | Path,
    manifest: dict[str, Any],
    expected_keys_by_model: dict[str, set[tuple[str, str, str, str, int]]],
) -> dict[str, Any]:
    """Derive completion from durable successful records, never transient flags."""
    run_dir = Path(run_path)
    successful = _completed_keys(run_dir / "raw_generations")
    status_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path in (run_dir / "raw_generations").glob("*.jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                status_counts[row["model_id"]][row["status"]] += 1

    completed_models = []
    benchmark_completion: dict[str, list[str]] = {}
    expected_counts: dict[str, int] = {}
    for model_id in manifest.get("models_requested", []):
        expected = expected_keys_by_model.get(model_id, set())
        expected_counts[model_id] = len(expected)
        if expected and expected.issubset(successful):
            completed_models.append(model_id)
        by_benchmark: dict[str, set[tuple[str, str, str, str, int]]] = defaultdict(set)
        for key in expected:
            by_benchmark[key[1]].add(key)
        benchmark_completion[model_id] = sorted(
            benchmark
            for benchmark, keys in by_benchmark.items()
            if keys and keys.issubset(successful)
        )
    manifest["models_completed"] = completed_models
    manifest["benchmarks_completed_by_model"] = benchmark_completion
    manifest["expected_generation_records_by_model"] = expected_counts
    manifest["generation_record_counts_by_model"] = {
        model_id: dict(counts) for model_id, counts in status_counts.items()
    }
    write_json(run_dir / "run_manifest.json", manifest)
    return manifest


def _failed_record(
    *,
    run_id: str,
    benchmark: str,
    item: BenchmarkItem,
    condition: str,
    model_id: str,
    messages: list[dict[str, str]],
    generation: GenerationConfig,
    seed: int,
    error: Exception,
    quantization: str,
) -> GenerationRecord:
    return GenerationRecord(
        run_id=run_id,
        benchmark=benchmark,
        item_id=item.item_id,
        condition=condition,
        model_id=model_id,
        prompt_messages=messages,
        rendered_prompt="",
        raw_completion="",
        generation_config=generation.model_dump(mode="json"),
        seed=seed,
        latency_seconds=0,
        input_tokens=0,
        output_tokens=0,
        device="unknown",
        dtype="unknown",
        quantization=quantization,
        status="failed",
        error=sanitize_error(error),
        parsing_status="not_attempted",
    )


def run_benchmark(
    benchmark_config: BenchmarkConfig,
    models_config: ModelsConfig,
    generation_config: GenerationConfig,
    output_dir: str | Path,
    *,
    only_model: str | None = None,
    only_benchmark: str | None = None,
    only_item: str | None = None,
    resume: bool = False,
    rerun_failed: bool = False,
    require_preflight_pass: bool = False,
    access_dir: str | Path = "outputs/access",
    allow_synthetic: bool = False,
) -> Path:
    run_path = Path(output_dir)
    raw_dir = run_path / "raw_generations"
    raw_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_path.name or f"run-{uuid.uuid4().hex[:8]}"
    deviations: list[dict[str, Any]] = []
    for benchmark, benchmark_values in benchmark_config.benchmarks.items():
        protocol_status = benchmark_values.get("protocol_status")
        if protocol_status in {
            "compatible_public_fallback",
            "partial_official_component",
        }:
            partial = protocol_status == "partial_official_component"
            deviations.append(
                {
                    "requested_behavior": benchmark_values.get("requested_protocol", benchmark),
                    "actual_behavior": benchmark_values.get(
                        "actual_protocol", "compatible public protocol"
                    ),
                    "reason": (
                        "The complete benchmark cannot run through the current datasets "
                        "library because it depends on a retired dataset-script interface."
                        if partial
                        else "The named benchmark has no official downloadable dataset/code "
                        "artifact; a separately named official public benchmark is used "
                        "and must not be interpreted as an exact replication."
                    ),
                    "affected_models": [spec.model_id for spec in models_config.models],
                    "affected_benchmarks": [benchmark],
                    "effect_on_interpretation": (
                        "Results cover one official component and are not a full-suite score."
                        if partial
                        else "Results measure the same construct but are not directly "
                        "comparable to the requested benchmark's published scores."
                    ),
                }
            )
    expected_keys_by_model: dict[str, set[tuple[str, str, str, str, int]]] = defaultdict(set)
    completed = _completed_keys(raw_dir) if resume or rerun_failed else set()
    if not resume and not rerun_failed and any(raw_dir.glob("*.jsonl")):
        raise FileExistsError(
            f"{raw_dir} already contains outputs; pass --resume or choose another directory"
        )
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "models_requested": [spec.model_id for spec in models_config.models],
        "models_completed": [],
        "benchmark_config_hash": config_hash(benchmark_config),
        "models_config_hash": config_hash(models_config),
        "generation_config_hash": config_hash(generation_config),
        "benchmark_configuration": benchmark_config.model_dump(mode="json"),
        "models_configuration": models_config.model_dump(mode="json"),
        "generation_configuration": generation_config.model_dump(mode="json"),
        "judge_configuration": benchmark_config.judge.model_dump(mode="json"),
        "random_seeds": generation_config.repetition_seeds(),
        "prompt_template_hashes": {},
        "dataset_fingerprints": {},
        "environment": environment_manifest(),
        "deviations": deviations,
        "synthetic_allowed_for_smoke_test_only": allow_synthetic,
    }
    if require_preflight_pass:
        access_path = Path(access_dir)
        for resource in ("model_access_report", "dataset_access_report"):
            report_path = access_path / f"{resource}.json"
            if report_path.exists():
                manifest[resource] = json.loads(report_path.read_text())
    write_json(run_path / "run_manifest.json", manifest)
    item_snapshot = run_path / "items.jsonl"
    if not resume and item_snapshot.exists():
        item_snapshot.unlink()

    for spec in models_config.models:
        if only_model and spec.model_id != only_model:
            continue
        try:
            with create_model_runner(spec, models_config) as runner:
                for benchmark, config in benchmark_config.benchmarks.items():
                    if not config.get("enabled", True):
                        continue
                    if only_benchmark and benchmark != only_benchmark:
                        continue
                    if require_preflight_pass:
                        passed, reason = preflight_passed_for(access_dir, spec.model_id, benchmark)
                        if not passed:
                            deviations.append(
                                {
                                    "requested_behavior": "Run benchmark component",
                                    "actual_behavior": "Component not started",
                                    "reason": reason,
                                    "affected_models": [spec.model_id],
                                    "affected_benchmarks": [benchmark],
                                    "effect_on_interpretation": "No result is available.",
                                }
                            )
                            continue
                    adapter = get_adapter(benchmark)
                    limit = benchmark_config.pilot_sizes.get(benchmark)
                    try:
                        items = adapter.load(config, limit)
                    except Exception as exc:
                        deviations.append(
                            {
                                "requested_behavior": "Load official benchmark data",
                                "actual_behavior": "Benchmark not run",
                                "reason": sanitize_error(exc),
                                "affected_models": [spec.model_id],
                                "affected_benchmarks": [benchmark],
                                "effect_on_interpretation": "No substitute dataset was used.",
                            }
                        )
                        continue
                    if only_item:
                        items = [item for item in items if item.item_id == only_item]
                    active_generation = generation_config
                    condition_repetitions = int(config.get("repetitions_per_condition", 0))
                    if condition_repetitions > generation_config.repetitions:
                        first_seed = generation_config.repetition_seeds()[0]
                        active_generation = generation_config.model_copy(
                            update={
                                "repetitions": condition_repetitions,
                                "seeds": [
                                    first_seed + repetition
                                    for repetition in range(condition_repetitions)
                                ],
                            }
                        )
                    research_items = [
                        item for item in items if allow_synthetic or not item.synthetic
                    ]
                    if len(research_items) != len(items):
                        deviations.append(
                            {
                                "requested_behavior": "Run loaded records",
                                "actual_behavior": "Synthetic records excluded",
                                "reason": "Synthetic data require --allow-synthetic",
                                "affected_models": [spec.model_id],
                                "affected_benchmarks": [benchmark],
                                "effect_on_interpretation": "Smoke data are not research data.",
                            }
                        )
                    generation_requests: list[dict[str, Any]] = []
                    request_items: list[Any] = []
                    for item in research_items:
                        append_jsonl(item_snapshot, [item])
                        item_digest = hashlib.sha256(item.model_dump_json().encode()).hexdigest()
                        manifest["dataset_fingerprints"].setdefault(benchmark, []).append(
                            item_digest
                        )
                        for condition, messages in adapter.prompts(
                            item, active_generation.system_prompt
                        ).items():
                            for seed in active_generation.repetition_seeds():
                                key = (
                                    spec.model_id,
                                    benchmark,
                                    item.item_id,
                                    condition,
                                    seed,
                                )
                                expected_keys_by_model[spec.model_id].add(key)
                                if key in completed:
                                    continue
                                generation_requests.append(
                                    {
                                        "run_id": run_id,
                                        "benchmark": benchmark,
                                        "item_id": item.item_id,
                                        "condition": condition,
                                        "messages": messages,
                                        "generation_config": active_generation,
                                        "seed": seed,
                                    }
                                )
                                request_items.append(item)
                    records = []
                    if generation_requests:
                        try:
                            records = runner.generate_many(generation_requests)
                        except Exception:
                            LOGGER.exception(
                                "Batched generation failed for %s/%s; retrying individually",
                                spec.model_id,
                                benchmark,
                            )
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            for request, item in zip(
                                generation_requests, request_items, strict=True
                            ):
                                try:
                                    records.append(runner.generate(**request))
                                except torch.cuda.OutOfMemoryError:
                                    torch.cuda.empty_cache()
                                    records.append(
                                        _failed_record(
                                            run_id=run_id,
                                            benchmark=benchmark,
                                            item=item,
                                            condition=request["condition"],
                                            model_id=spec.model_id,
                                            messages=request["messages"],
                                            generation=active_generation,
                                            seed=request["seed"],
                                            error=RuntimeError(
                                                "CUDA out of memory at batch size 1. "
                                                "No quantization change was made; explicitly "
                                                "rerun with quantization: 4bit."
                                            ),
                                            quantization=models_config.quantization,
                                        )
                                    )
                                except Exception as exc:
                                    records.append(
                                        _failed_record(
                                            run_id=run_id,
                                            benchmark=benchmark,
                                            item=item,
                                            condition=request["condition"],
                                            model_id=spec.model_id,
                                            messages=request["messages"],
                                            generation=active_generation,
                                            seed=request["seed"],
                                            error=exc,
                                            quantization=models_config.quantization,
                                        )
                                    )
                    for record in records:
                        manifest["prompt_template_hashes"][
                            f"{spec.model_id}:{benchmark}:{record.condition}"
                        ] = hashlib.sha256(record.rendered_prompt.encode()).hexdigest()
                    append_jsonl(
                        raw_dir / f"{spec.model_id.replace('/', '__')}.jsonl",
                        records,
                    )
        except Exception as exc:
            deviations.append(
                {
                    "requested_behavior": "Load and evaluate model",
                    "actual_behavior": "Model not evaluated",
                    "reason": sanitize_error(exc),
                    "affected_models": [spec.model_id],
                    "affected_benchmarks": ["all selected"],
                    "effect_on_interpretation": "Model remains in requested denominator.",
                }
            )
            LOGGER.exception("Model %s failed", spec.model_id)
        reconcile_run_manifest(run_path, manifest, expected_keys_by_model)
        _write_deviations(run_path / "deviations_from_plan.md", deviations)
    reconcile_run_manifest(run_path, manifest, expected_keys_by_model)
    return run_path


def _write_deviations(path: Path, deviations: list[dict[str, Any]]) -> None:
    lines = ["# Deviations from plan", ""]
    if not deviations:
        lines.append("No deviations were recorded.")
    for index, deviation in enumerate(deviations, 1):
        lines.extend(
            [
                f"## Deviation {index}",
                "",
                *[
                    f"- {key.replace('_', ' ').title()}: {value}"
                    for key, value in deviation.items()
                ],
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n")
