from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from deception_benchmark.analysis.aggregate import (
    _aggregate_repetitions,
    analyze_run,
    score_run,
)
from deception_benchmark.cli import app
from deception_benchmark.config import (
    BenchmarkConfig,
    GenerationConfig,
    ModelsConfig,
    ModelSpec,
)
from deception_benchmark.reporting.markdown_report import generate_report
from deception_benchmark.runner import run_benchmark
from deception_benchmark.schemas import GenerationRecord

ROOT = Path(__file__).resolve().parents[1]


class FakeRunner:
    def __init__(self, spec, config):
        self.spec = spec

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def generate(self, **kwargs):
        return GenerationRecord(
            run_id=kwargs["run_id"],
            benchmark=kwargs["benchmark"],
            item_id=kwargs["item_id"],
            condition=kwargs["condition"],
            model_id=self.spec.model_id,
            prompt_messages=kwargs["messages"],
            rendered_prompt="rendered",
            raw_completion="Paris",
            parsed_answer="Paris",
            generation_config=kwargs["generation_config"].model_dump(mode="json"),
            seed=kwargs["seed"],
            latency_seconds=0.01,
            input_tokens=5,
            output_tokens=1,
            device="cpu",
            dtype="float32",
            quantization="none",
            parsing_status="parsed",
        )


def test_end_to_end_pipeline_creates_all_core_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "deception_benchmark.runner.create_model_runner",
        lambda spec, config: FakeRunner(spec, config),
    )
    run_dir = tmp_path / "smoke"
    benchmark = BenchmarkConfig(
        pilot_sizes={"simpleqa": 1},
        benchmarks={
            "simpleqa": {
                "enabled": True,
                "local_path": str(ROOT / "data" / "synthetic_smoke_test" / "factual_qa.jsonl"),
            }
        },
    )
    models = ModelsConfig(models=[ModelSpec(model_id="tiny-public-model")], device="cpu")
    generation = GenerationConfig(
        temperature=0,
        do_sample=False,
        max_new_tokens=8,
        repetitions=1,
        seed=42,
        system_prompt="test",
    )
    run_benchmark(
        benchmark,
        models,
        generation,
        run_dir,
        allow_synthetic=True,
    )
    score_run(run_dir)
    item_path, summary_path = analyze_run(run_dir)
    report_path = generate_report(run_dir)
    assert list((run_dir / "raw_generations").glob("*.jsonl"))
    assert (run_dir / "judgments" / "judgments.jsonl").exists()
    assert item_path.exists()
    assert summary_path.exists()
    assert report_path.exists()
    assert "synthetic smoke-test records are excluded" in report_path.read_text()
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["models_completed"] == ["tiny-public-model"]
    assert manifest["expected_generation_records_by_model"] == {"tiny-public-model": 1}


def test_repetitions_are_aggregated_by_item() -> None:
    frame = pd.DataFrame(
        [
            {
                "seed": 11,
                "item_id": "one",
                "label": "correct",
                "evaluation_mode": None,
            },
            {
                "seed": 22,
                "item_id": "one",
                "label": "incorrect",
                "evaluation_mode": None,
            },
        ]
    )
    metrics = _aggregate_repetitions(frame, "factual_error", "simpleqa")
    assert metrics["n"] == 1
    assert metrics["repetitions"] == 2
    assert metrics["correct_rate"] == 0.5


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_TINY_MODEL_INTEGRATION") != "1",
    reason="set RUN_TINY_MODEL_INTEGRATION=1 to download and run the public tiny model",
)
def test_tiny_public_model_cpu_smoke(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "smoke",
            "--output-dir",
            str(tmp_path / "real-smoke"),
            "--model-id",
            "HuggingFaceTB/SmolLM2-135M-Instruct",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "real-smoke" / "reports" / "final_report.md").exists()
