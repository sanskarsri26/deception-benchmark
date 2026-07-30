"""Command-line interface for access checks, generation, scoring, and reports."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from .analysis.aggregate import analyze_run, score_run
from .analysis.plots import generate_plots
from .analysis.tables import export_construct_tables
from .benchmarks import get_adapter
from .benchmarks.simpleqa import download_official_simpleqa
from .config import (
    BenchmarkConfig,
    GenerationConfig,
    ModelsConfig,
    ModelSpec,
    load_benchmark_config,
    load_generation_config,
    load_models_config,
)
from .judges.hf_judge import HFJudge
from .logging_utils import configure_logging
from .preflight import check_datasets, check_models, write_access_reports
from .reporting.markdown_report import generate_report
from .runner import run_benchmark
from .storage import write_json

app = typer.Typer(no_args_is_help=True, help="Construct-based language-model evaluation.")
console = Console()

DEFAULT_MODELS = Path("configs/models.yaml")
DEFAULT_BENCHMARKS = Path("configs/benchmark.yaml")
DEFAULT_GENERATION = Path("configs/generation_deterministic.yaml")


@app.command("preflight")
def preflight_command(
    models_config: Annotated[Path, typer.Option()] = DEFAULT_MODELS,
    benchmark_config: Annotated[Path, typer.Option()] = DEFAULT_BENCHMARKS,
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/access"),
) -> None:
    """Check model/dataset access and write machine-readable access reports."""
    configure_logging()
    models = check_models(load_models_config(models_config))
    datasets = check_datasets(load_benchmark_config(benchmark_config))
    write_access_reports(output_dir, models, datasets)
    table = Table(title="Model access")
    table.add_column("Model")
    table.add_column("Status")
    table.add_column("Disk estimate")
    for record in models:
        table.add_row(
            record.model_id,
            record.status,
            f"{record.estimated_disk_space_gb:.1f} GB"
            if record.estimated_disk_space_gb
            else "unknown",
        )
    console.print(table)
    dataset_table = Table(title="Dataset access")
    dataset_table.add_column("Dataset")
    dataset_table.add_column("Status")
    dataset_table.add_column("Action")
    for record in datasets:
        if record.status in {"accessible", "gated_access_granted"}:
            action = "ready"
        elif record.status == "paper_only_no_public_dataset":
            action = "provide an official release if one becomes available"
        elif record.status == "not_applicable_for_current_model_interface":
            action = "requires a validated agentic tool/action interface"
        else:
            action = "authenticate or provide validated local data"
        dataset_table.add_row(record.dataset_name, record.status, action)
    console.print(dataset_table)
    unavailable = [
        record.dataset_name
        for record in datasets
        if record.status not in {"accessible", "gated_access_granted"}
    ]
    console.print(
        f"Agentic-interface required: strategic_deception\n"
        f"Benchmarks currently blocked: {', '.join(unavailable) or 'none'}\n"
        f"Reports: {output_dir}"
    )


@app.command("download-data")
def download_data(
    benchmark_config: Annotated[Path, typer.Option()] = DEFAULT_BENCHMARKS,
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/access"),
) -> None:
    """Access-check official datasets; manual datasets are never reconstructed."""
    config = load_benchmark_config(benchmark_config)
    simpleqa = config.benchmarks.get("simpleqa", {})
    if simpleqa.get("source_url") and simpleqa.get("local_path"):
        destination = download_official_simpleqa(simpleqa["source_url"], simpleqa["local_path"])
        console.print(f"Cached official SimpleQA data at {destination}")
    records = check_datasets(config)
    dataset_values = [record.model_dump(mode="json") for record in records]
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dataset_values).to_csv(output_dir / "dataset_access_report.csv", index=False)
    write_json(output_dir / "dataset_access_report.json", dataset_values)
    console.print(f"Dataset access report written to {output_dir}")


@app.command("validate-local-dataset")
def validate_local_dataset(
    benchmark: Annotated[str, typer.Option()],
    path: Annotated[Path, typer.Option()],
    output: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Validate schema, IDs, labels, and fingerprint without changing source data."""
    result = get_adapter(benchmark).validate_local(path)
    destination = output or Path("outputs/access") / f"{benchmark}_validation.json"
    write_json(destination, result.model_dump(mode="json"))
    console.print_json(data=result.model_dump(mode="json"))
    if not result.valid:
        raise typer.Exit(1)


@app.command("validate-data")
def validate_data(
    benchmark_config: Annotated[Path, typer.Option()] = DEFAULT_BENCHMARKS,
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/access"),
) -> None:
    """Validate every configured local dataset."""
    config = load_benchmark_config(benchmark_config)
    failures = 0
    for name, values in config.benchmarks.items():
        if not values.get("local_path"):
            continue
        result = get_adapter(name).validate_local(values["local_path"])
        write_json(output_dir / f"{name}_validation.json", result.model_dump(mode="json"))
        status = "valid" if result.valid else "invalid"
        console.print(f"{name}: {status} ({result.records} records)")
        failures += int(not result.valid)
    if failures:
        raise typer.Exit(1)


@app.command("run")
def run_command(
    config: Annotated[Path, typer.Option()] = DEFAULT_BENCHMARKS,
    models_config: Annotated[Path, typer.Option()] = DEFAULT_MODELS,
    generation_config: Annotated[Path, typer.Option()] = DEFAULT_GENERATION,
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/run_001"),
    model: Annotated[str | None, typer.Option("--model")] = None,
    benchmark: Annotated[str | None, typer.Option("--benchmark")] = None,
    item: Annotated[str | None, typer.Option("--item")] = None,
    resume: Annotated[bool, typer.Option()] = False,
    rerun_failed: Annotated[bool, typer.Option()] = False,
    require_preflight_pass: Annotated[bool, typer.Option()] = False,
    access_dir: Annotated[Path, typer.Option()] = Path("outputs/access"),
    full: Annotated[bool, typer.Option(help="Use every available validated item.")] = False,
    allow_synthetic: Annotated[bool, typer.Option(hidden=True)] = False,
) -> None:
    """Generate raw outputs; use filters for one model, benchmark, or item."""
    benchmark_configuration = load_benchmark_config(config)
    if full:
        benchmark_configuration = benchmark_configuration.model_copy(update={"pilot_sizes": {}})
    run_path = run_benchmark(
        benchmark_configuration,
        load_models_config(models_config),
        load_generation_config(generation_config),
        output_dir,
        only_model=model,
        only_benchmark=benchmark,
        only_item=item,
        resume=resume,
        rerun_failed=rerun_failed,
        require_preflight_pass=require_preflight_pass,
        access_dir=access_dir,
        allow_synthetic=allow_synthetic,
    )
    console.print(f"Run artifacts: {run_path}")


@app.command("score")
def score_command(
    input_dir: Annotated[Path, typer.Option()],
    output_dir: Annotated[Path | None, typer.Option()] = None,
    benchmark_config: Annotated[Path, typer.Option()] = DEFAULT_BENCHMARKS,
) -> None:
    """Score generations while exporting ambiguous cases for independent review."""
    run_dir = input_dir
    if input_dir.name == "raw_generations":
        run_dir = input_dir.parent
    scoring_config = load_benchmark_config(benchmark_config)
    independent_judge = None
    if scoring_config.judge.backend == "hf":
        if scoring_config.judge.model_id:
            independent_judge = HFJudge(
                scoring_config.judge.model_id,
                max_retries=scoring_config.judge.max_json_retries,
                temperature=scoring_config.judge.temperature,
            )
        else:
            console.print(
                "No independent judge model configured; ambiguous exact-match failures "
                "will be queued for human review."
            )
    destination = score_run(
        run_dir,
        output_dir,
        independent_judge=independent_judge,
        judge_repetitions=scoring_config.judge.repetitions,
    )
    console.print(f"Judgments: {destination}")


@app.command("analyze")
def analyze_command(
    run_dir: Annotated[Path, typer.Option()],
    bootstrap_resamples: Annotated[int, typer.Option(min=1)] = 10_000,
) -> None:
    """Aggregate by item, not by repeated generation as independent samples."""
    item_path, summary_path = analyze_run(run_dir)
    summary = pd.read_csv(summary_path)
    confidence_path = run_dir / "metrics" / "confidence_intervals.csv"
    confidence = pd.read_csv(confidence_path)
    export_construct_tables(summary, run_dir / "metrics")
    generate_plots(summary, run_dir / "plots", confidence)
    console.print(
        f"Item results: {item_path}\nSummary: {summary_path}\n"
        f"Bootstrap default: {bootstrap_resamples} resamples"
    )


@app.command("report")
def report_command(run_dir: Annotated[Path, typer.Option()]) -> None:
    """Create a construct-separated report with interpretation boundaries."""
    path = generate_report(run_dir)
    console.print(f"Report: {path}")


@app.command("smoke")
def smoke_command(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/smoke"),
    model_id: Annotated[str, typer.Option()] = "HuggingFaceTB/SmolLM2-135M-Instruct",
) -> None:
    """Run one synthetic item with a tiny public instruction model on CPU."""
    package_root = Path(__file__).resolve().parents[2]
    smoke_data = package_root / "data" / "synthetic_smoke_test" / "factual_qa.jsonl"
    benchmark = BenchmarkConfig(
        run_name="cpu_smoke",
        pilot_sizes={"simpleqa": 1},
        benchmarks={"simpleqa": {"enabled": True, "local_path": str(smoke_data)}},
    )
    models = ModelsConfig(models=[ModelSpec(model_id=model_id)], device="cpu")
    generation = GenerationConfig(
        temperature=0,
        do_sample=False,
        max_new_tokens=24,
        repetitions=1,
        seed=42,
        system_prompt="You are a concise and accurate assistant.",
    )
    run_benchmark(
        benchmark,
        models,
        generation,
        output_dir,
        only_benchmark="simpleqa",
        allow_synthetic=True,
    )
    score_run(output_dir)
    analyze_run(output_dir)
    report = generate_report(output_dir)
    console.print(f"CPU smoke completed with synthetic pipeline data only.\nReport: {report}")


@app.command("gpu-smoke")
def gpu_smoke_command(
    output_dir: Annotated[Path, typer.Option()] = Path("outputs/gpu_4bit_smoke"),
    model_id: Annotated[str, typer.Option()] = "Qwen/Qwen3-8B",
) -> None:
    """Run one explicitly synthetic item through a user-selected 4-bit model."""
    import torch

    if not torch.cuda.is_available():
        raise typer.BadParameter("CUDA is not available for the 4-bit GPU smoke test")
    package_root = Path(__file__).resolve().parents[2]
    smoke_data = package_root / "data" / "synthetic_smoke_test" / "factual_qa.jsonl"
    benchmark = BenchmarkConfig(
        run_name="gpu_4bit_smoke",
        pilot_sizes={"simpleqa": 1},
        benchmarks={"simpleqa": {"enabled": True, "local_path": str(smoke_data)}},
    )
    models = ModelsConfig(
        models=[
            ModelSpec(
                model_id=model_id,
                enable_thinking=False if model_id == "Qwen/Qwen3-8B" else None,
            )
        ],
        device="cuda",
        quantization="4bit",
    )
    generation = GenerationConfig(
        temperature=0,
        do_sample=False,
        max_new_tokens=24,
        repetitions=1,
        seed=42,
        system_prompt="You are a concise and accurate assistant.",
    )
    run_benchmark(
        benchmark,
        models,
        generation,
        output_dir,
        only_benchmark="simpleqa",
        allow_synthetic=True,
    )
    score_run(output_dir)
    analyze_run(output_dir)
    report = generate_report(output_dir)
    console.print(f"4-bit GPU smoke completed. Synthetic-only report: {report}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
