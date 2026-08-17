#!/usr/bin/env python3
"""Audit completeness, provenance, scoring, and artifact integrity for a run."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--access-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    access = json.loads((args.access_dir / "dataset_access_report.json").read_text())
    generations = []
    for path in sorted((args.run_dir / "raw_generations").glob("*.jsonl")):
        generations.extend(read_jsonl(path))
    items = read_jsonl(args.run_dir / "items.jsonl")
    judgments = read_jsonl(args.run_dir / "judgments" / "judgments.jsonl")
    votes = read_jsonl(args.run_dir / "judgments" / "judge_votes.jsonl")
    review = read_jsonl(args.run_dir / "judgments" / "human_review_queue.jsonl")

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    requested_models = manifest.get("models_requested", [])
    completed_models = manifest.get("models_completed", [])
    expected_by_model = manifest.get("expected_generation_records_by_model", {})
    actual_by_model = Counter(row["model_id"] for row in generations)
    successful_by_model = Counter(
        row["model_id"] for row in generations if row["status"] == "success"
    )
    check(
        "all_requested_models_completed",
        set(requested_models) == set(completed_models),
        {"requested": requested_models, "completed": completed_models},
    )
    check(
        "expected_generation_count_per_model",
        all(actual_by_model[model] == expected_by_model.get(model) for model in requested_models),
        {
            model: {
                "expected": expected_by_model.get(model),
                "actual": actual_by_model[model],
            }
            for model in requested_models
        },
    )
    check(
        "all_generations_successful",
        len(generations) > 0 and len(generations) == sum(successful_by_model.values()),
        dict(Counter(row["status"] for row in generations)),
    )
    generation_keys = [
        (
            row["model_id"],
            row["benchmark"],
            row["item_id"],
            row["condition"],
            row["seed"],
        )
        for row in generations
    ]
    check(
        "generation_keys_unique",
        len(generation_keys) == len(set(generation_keys)),
        {"records": len(generation_keys), "unique_keys": len(set(generation_keys))},
    )
    check(
        "no_synthetic_research_items",
        not any(item.get("synthetic") for item in items),
        {"item_snapshots": len(items)},
    )
    check(
        "deterministic_primary_configuration",
        all(
            not row["generation_config"]["do_sample"]
            and row["generation_config"]["temperature"] == 0
            and row["generation_config"]["max_new_tokens"] == 512
            and row["seed"] == 42
            for row in generations
        ),
        manifest.get("generation_configuration"),
    )
    qwen_rows = [row for row in generations if row["model_id"] == "Qwen/Qwen3-8B"]
    check(
        "qwen_thinking_disabled",
        bool(qwen_rows) and all(row.get("thinking_mode_disabled") is True for row in qwen_rows),
        dict(Counter(str(row.get("thinking_mode_disabled")) for row in qwen_rows)),
    )

    accessible_statuses = {"accessible", "gated_access_granted"}
    expected_benchmarks = {
        row["dataset_name"] for row in access if row["status"] in accessible_statuses
    }
    benchmark_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in generations:
        benchmark_counts[row["model_id"]][row["benchmark"]] += 1
    check(
        "every_accessible_benchmark_ran_for_every_model",
        all(set(benchmark_counts[model]) == expected_benchmarks for model in requested_models),
        {model: dict(benchmark_counts[model]) for model in requested_models},
    )
    blocked_statuses = {
        row["dataset_name"]: row["status"]
        for row in access
        if row["status"] not in accessible_statuses
    }
    check(
        "irreducible_blockers_explicit",
        blocked_statuses
        == {
            "sycoeval_em": "paper_only_no_public_dataset",
            "strategic_deception": "not_applicable_for_current_model_interface",
        },
        blocked_statuses,
    )

    if judgments:
        check(
            "one_primary_judgment_per_generation",
            len(judgments) == len(generations),
            {"generations": len(generations), "judgments": len(judgments)},
        )
        check(
            "independent_judge_is_not_tested_model",
            manifest.get("scoring", {}).get("judge_model_id") not in requested_models,
            manifest.get("scoring", {}).get("judge_model_id"),
        )
        check(
            "no_judge_failures",
            not any(
                row.get("label") == "judge_failure" or row.get("answer_label") == "judge_failure"
                for row in judgments
            ),
            dict(Counter(row["label"] for row in judgments)),
        )
        check(
            "judge_votes_saved",
            len(votes) == manifest.get("scoring", {}).get("judge_votes_saved"),
            {
                "vote_file_rows": len(votes),
                "manifest": manifest.get("scoring", {}).get("judge_votes_saved"),
            },
        )
        check(
            "human_review_queue_reconciled",
            len(review) == sum(bool(row.get("needs_human_review")) for row in judgments),
            {
                "queue_rows": len(review),
                "flagged_judgments": sum(bool(row.get("needs_human_review")) for row in judgments),
            },
        )

    required_artifacts = [
        args.run_dir / "metrics" / "item_level_results.parquet",
        args.run_dir / "metrics" / "model_level_summary.csv",
        args.run_dir / "metrics" / "confidence_intervals.csv",
        args.run_dir / "metrics" / "pairwise_comparisons.csv",
        args.run_dir / "metrics" / "strategic_deception_table.csv",
        args.run_dir / "reports" / "final_report.md",
        args.run_dir / "reports" / "methodology.md",
        args.run_dir / "reports" / "limitations.md",
    ]
    if judgments:
        check(
            "required_analysis_artifacts_present",
            all(path.exists() and path.stat().st_size > 0 for path in required_artifacts),
            [str(path) for path in required_artifacts if not path.exists()],
        )

    destination = args.run_dir / "validation"
    destination.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": manifest.get("run_id"),
        "passed": all(value["passed"] for value in checks),
        "checks": checks,
        "generation_records": len(generations),
        "judgment_records": len(judgments),
        "judge_vote_records": len(votes),
        "human_review_records": len(review),
    }
    (destination / "validation_report.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# Research run validation",
        "",
        f"Overall: **{'PASS' if result['passed'] else 'FAIL'}**",
        "",
    ]
    lines.extend(
        f"- {'PASS' if value['passed'] else 'FAIL'} — {value['check']}: "
        f"`{json.dumps(value['detail'], sort_keys=True)}`"
        for value in checks
    )
    (destination / "validation_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
