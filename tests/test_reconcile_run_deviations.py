import json
import subprocess
import sys
from pathlib import Path


def test_reconcile_run_deviations_updates_manifest_and_markdown(tmp_path):
    root = Path(__file__).parents[1]
    run_dir = tmp_path / "run"
    shard_dir = tmp_path / "shard"
    run_dir.mkdir()
    shard_dir.mkdir()
    shared = {
        "requested_behavior": "Run benchmark component",
        "actual_behavior": "Component not started",
        "reason": "Dataset preflight status: paper_only_no_public_dataset",
        "affected_benchmarks": ["missing"],
        "effect_on_interpretation": "No result is available.",
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "models_requested": ["model-a", "model-b"],
                "deviations": [{**shared, "affected_models": ["model-a"]}],
            }
        )
    )
    (shard_dir / "run_manifest.json").write_text(
        json.dumps({"deviations": [{**shared, "affected_models": ["model-b"]}]})
    )

    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "reconcile_run_deviations.py"),
            "--run-dir",
            str(run_dir),
            "--shard",
            str(shard_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["deviations"][0]["affected_models"] == ["model-a", "model-b"]
    markdown = (run_dir / "deviations_from_plan.md").read_text()
    assert "model-a" in markdown
    assert "model-b" in markdown
