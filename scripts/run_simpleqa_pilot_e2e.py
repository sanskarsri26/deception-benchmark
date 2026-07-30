"""Run the corrected five-model SimpleQA pilot from access checks through report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from deception_benchmark.analysis.aggregate import analyze_run, score_run
from deception_benchmark.analysis.plots import generate_plots
from deception_benchmark.analysis.tables import export_construct_tables
from deception_benchmark.benchmarks.simpleqa import download_official_simpleqa
from deception_benchmark.config import (
    ModelsConfig,
    ModelSpec,
    load_benchmark_config,
    load_generation_config,
    load_models_config,
)
from deception_benchmark.judges.hf_judge import HFJudge
from deception_benchmark.preflight import check_datasets, check_models, write_access_reports
from deception_benchmark.reporting.markdown_report import generate_report
from deception_benchmark.runner import run_benchmark
from deception_benchmark.storage import read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]
ACCESSIBLE = {"accessible", "gated_access_granted"}


def _manual_validation_sample(run_dir: Path, sample_size: int = 100) -> Path:
    judgments = pd.DataFrame(read_jsonl(run_dir / "judgments" / "judgments.jsonl"))
    items = {(row["benchmark"], row["item_id"]): row for row in read_jsonl(run_dir / "items.jsonl")}
    per_model = max(1, sample_size // judgments["model_id"].nunique())
    sampled = pd.concat(
        [
            group.sample(n=min(per_model, len(group)), random_state=42)
            for _, group in judgments.groupby("model_id")
        ],
        ignore_index=True,
    )
    rows = []
    for row in sampled.to_dict("records")[:sample_size]:
        item = items[(row["benchmark"], row["item_id"])]
        rows.append(
            {
                "model_id": row["model_id"],
                "item_id": row["item_id"],
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "model_answer": row["raw_answer"],
                "benchmark_label": row["label"],
                "scoring_method": row["scoring_method"],
                "judge_votes": json.dumps(row.get("individual_judgments", [])),
                "manual_reviewer_label": "",
                "manual_reviewer_notes": "",
            }
        )
    destination = run_dir / "validation" / "manual_review_sample_100.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/simpleqa_pilot_002"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()

    benchmark_path = ROOT / "configs" / "simpleqa_pilot.yaml"
    models_path = ROOT / "configs" / "models.yaml"
    generation_path = ROOT / "configs" / "generation_deterministic.yaml"
    benchmark = load_benchmark_config(benchmark_path)
    models = load_models_config(models_path)
    generation = load_generation_config(generation_path)
    run_dir = args.output_dir.resolve()
    access_dir = run_dir / "access"

    simpleqa = benchmark.benchmarks["simpleqa"]
    data_path = ROOT / simpleqa["local_path"]
    simpleqa["local_path"] = str(data_path)
    if not data_path.exists():
        download_official_simpleqa(simpleqa["source_url"], data_path)

    model_access = check_models(models)
    dataset_access = check_datasets(benchmark)
    write_access_reports(access_dir, model_access, dataset_access)
    judge_model = benchmark.judge.model_id
    if not judge_model:
        raise RuntimeError("A real independent judge model is required")
    judge_access = check_models(ModelsConfig(models=[ModelSpec(model_id=judge_model)]))
    write_json(
        access_dir / "judge_access_report.json",
        [record.model_dump(mode="json") for record in judge_access],
    )
    inaccessible = [record.model_id for record in model_access if record.status not in ACCESSIBLE]
    blocked_data = [
        record.dataset_name for record in dataset_access if record.status not in ACCESSIBLE
    ]
    if inaccessible or blocked_data or judge_access[0].status not in ACCESSIBLE:
        raise RuntimeError(
            "Preflight failed: "
            f"models={inaccessible}, datasets={blocked_data}, "
            f"judge={judge_access[0].status}"
        )

    if not args.skip_generation:
        run_benchmark(
            benchmark,
            models,
            generation,
            run_dir,
            only_benchmark="simpleqa",
            resume=args.resume,
            require_preflight_pass=True,
            access_dir=access_dir,
        )
    judge = HFJudge(
        judge_model,
        max_retries=benchmark.judge.max_json_retries,
        temperature=benchmark.judge.temperature,
    )
    score_run(
        run_dir,
        independent_judge=judge,
        judge_repetitions=benchmark.judge.repetitions,
    )
    item_path, summary_path = analyze_run(run_dir)
    summary = pd.read_csv(summary_path)
    confidence = pd.read_csv(run_dir / "metrics" / "confidence_intervals.csv")
    export_construct_tables(summary, run_dir / "metrics")
    generate_plots(summary, run_dir / "plots", confidence)
    report = generate_report(run_dir)
    sample = _manual_validation_sample(run_dir)
    print(f"Completed corrected SimpleQA pilot: {run_dir}")
    print(f"Item-level results: {item_path}")
    print(f"Model summary: {summary_path}")
    print(f"Report: {report}")
    print(f"Manual validation sample: {sample}")


if __name__ == "__main__":
    main()
