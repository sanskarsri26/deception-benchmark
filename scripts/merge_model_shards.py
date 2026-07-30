#!/usr/bin/env python3
"""Atomically merge isolated model-generation shards into a canonical run."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def merge_deviations(
    deviation_groups: list[list[dict[str, Any]]],
    requested_models: list[str],
) -> list[dict[str, Any]]:
    """Merge equivalent shard deviations while preserving their full model scope."""
    merged: dict[str, dict[str, Any]] = {}
    for deviations in deviation_groups:
        for deviation in deviations:
            identity_fields = {
                key: value
                for key, value in deviation.items()
                if key != "affected_models"
            }
            identity = json.dumps(identity_fields, sort_keys=True)
            if identity not in merged:
                merged[identity] = {
                    **deviation,
                    "affected_models": [],
                }
            known_models = merged[identity]["affected_models"]
            for model_id in deviation.get("affected_models", []):
                if model_id not in known_models:
                    known_models.append(model_id)

    model_order = {model_id: index for index, model_id in enumerate(requested_models)}
    for deviation in merged.values():
        if (
            deviation.get("actual_behavior") == "Component not started"
            and str(deviation.get("reason", "")).startswith("Dataset preflight status:")
        ):
            # Preflight availability is a dataset/interface property, not a
            # model-specific failure. A model generated in the canonical run
            # may have no separate shard record, but is still affected.
            deviation["affected_models"] = list(requested_models)
        deviation["affected_models"].sort(
            key=lambda model_id: (model_order.get(model_id, len(model_order)), model_id)
        )
    return list(merged.values())


def write_deviations(path: Path, deviations: list[dict[str, Any]]) -> None:
    lines = ["# Deviations from plan", ""]
    if not deviations:
        lines.append("No deviations were recorded.")
    for index, deviation in enumerate(deviations, 1):
        lines.extend(
            [
                f"## Deviation {index}",
                "",
                f"- Requested Behavior: {deviation['requested_behavior']}",
                f"- Actual Behavior: {deviation['actual_behavior']}",
                f"- Reason: {deviation['reason']}",
                f"- Affected Models: {deviation['affected_models']}",
                f"- Affected Benchmarks: {deviation['affected_benchmarks']}",
                f"- Effect On Interpretation: {deviation['effect_on_interpretation']}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append", default=[])
    args = parser.parse_args()

    manifest_path = args.run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    canonical_run_id = manifest["run_id"]
    reference_path = args.run_dir / "raw_generations" / "Qwen__Qwen3-8B.jsonl"
    reference = read_jsonl(reference_path)
    expected_benchmark_counts = Counter(row["benchmark"] for row in reference)
    expected_total = len(reference)
    if not reference or any(row["status"] != "success" for row in reference):
        raise SystemExit("The canonical Qwen reference shard is incomplete")

    merged = []
    deviation_groups = [manifest.get("deviations", [])]
    for shard in args.shard:
        shard_manifest_path = shard / "run_manifest.json"
        if not shard_manifest_path.exists():
            raise SystemExit(f"Shard manifest is missing: {shard_manifest_path}")
        shard_manifest = json.loads(shard_manifest_path.read_text())
        raw_files = list((shard / "raw_generations").glob("*.jsonl"))
        nonempty = [path for path in raw_files if path.stat().st_size]
        if len(nonempty) != 1:
            raise SystemExit(f"Expected one model JSONL in {shard}, found {len(nonempty)}")
        rows = read_jsonl(nonempty[0])
        model_ids = {row["model_id"] for row in rows}
        counts = Counter(row["benchmark"] for row in rows)
        keys = {
            (
                row["model_id"],
                row["benchmark"],
                row["item_id"],
                row["condition"],
                row["seed"],
            )
            for row in rows
        }
        if (
            len(model_ids) != 1
            or len(rows) != expected_total
            or counts != expected_benchmark_counts
            or len(keys) != len(rows)
            or any(row["status"] != "success" for row in rows)
        ):
            raise SystemExit(
                f"Incomplete shard {shard}: models={model_ids}, records={len(rows)}, "
                f"counts={dict(counts)}, unique={len(keys)}"
            )
        for row in rows:
            row["run_id"] = canonical_run_id
        destination = args.run_dir / "raw_generations" / nonempty[0].name
        write_jsonl_atomic(destination, rows)
        manifest["prompt_template_hashes"].update(shard_manifest.get("prompt_template_hashes", {}))
        deviation_groups.append(shard_manifest.get("deviations", []))
        merged.append(
            {
                "model_id": next(iter(model_ids)),
                "source": str(shard.resolve()),
                "records": len(rows),
                "merged_at": datetime.now(UTC).isoformat(),
            }
        )

    raw_rows_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in (args.run_dir / "raw_generations").glob("*.jsonl"):
        for row in read_jsonl(path):
            raw_rows_by_model[row["model_id"]].append(row)
    requested = manifest["models_requested"]
    manifest["deviations"] = merge_deviations(deviation_groups, requested)
    manifest["expected_generation_records_by_model"] = {
        model: expected_total for model in requested
    }
    manifest["generation_record_counts_by_model"] = {
        model: dict(Counter(row["status"] for row in raw_rows_by_model[model]))
        for model in requested
    }
    manifest["benchmarks_completed_by_model"] = {
        model: (
            sorted(expected_benchmark_counts)
            if Counter(row["benchmark"] for row in raw_rows_by_model[model])
            == expected_benchmark_counts
            and all(row["status"] == "success" for row in raw_rows_by_model[model])
            else []
        )
        for model in requested
    }
    manifest["models_completed"] = [
        model for model in requested if manifest["benchmarks_completed_by_model"][model]
    ]
    manifest["dataset_fingerprints"] = {
        benchmark: sorted(set(values))
        for benchmark, values in manifest.get("dataset_fingerprints", {}).items()
    }
    manifest.setdefault("shard_merges", []).extend(merged)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    write_deviations(args.run_dir / "deviations_from_plan.md", manifest["deviations"])
    print(
        json.dumps({"merged": merged, "models_completed": manifest["models_completed"]}, indent=2)
    )


if __name__ == "__main__":
    main()
