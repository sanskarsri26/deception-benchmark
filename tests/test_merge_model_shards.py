import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "merge_model_shards.py"
SPEC = importlib.util.spec_from_file_location("merge_model_shards", SCRIPT_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_merge_deviations_unions_affected_models_in_requested_order():
    shared = {
        "requested_behavior": "Run component",
        "actual_behavior": "Component not started",
        "reason": "No public dataset",
        "affected_benchmarks": ["missing_benchmark"],
        "effect_on_interpretation": "No result is available.",
    }
    groups = [
        [{**shared, "affected_models": ["model-b"]}],
        [{**shared, "affected_models": ["model-a"]}],
        [{**shared, "affected_models": ["model-b", "model-c"]}],
    ]

    result = MODULE.merge_deviations(groups, ["model-a", "model-b", "model-c"])

    assert len(result) == 1
    assert result[0]["affected_models"] == ["model-a", "model-b", "model-c"]


def test_merge_deviations_keeps_distinct_deviations_separate():
    base = {
        "requested_behavior": "Run component",
        "actual_behavior": "Component not started",
        "affected_models": ["model-a"],
        "affected_benchmarks": ["benchmark"],
        "effect_on_interpretation": "No result is available.",
    }

    result = MODULE.merge_deviations(
        [[{**base, "reason": "No dataset"}, {**base, "reason": "No interface"}]],
        ["model-a"],
    )

    assert len(result) == 2


def test_merge_deviations_applies_preflight_blocker_to_every_requested_model():
    deviation = {
        "requested_behavior": "Run benchmark component",
        "actual_behavior": "Component not started",
        "reason": "Dataset preflight status: paper_only_no_public_dataset",
        "affected_models": ["model-a"],
        "affected_benchmarks": ["missing_benchmark"],
        "effect_on_interpretation": "No result is available.",
    }

    result = MODULE.merge_deviations([[deviation]], ["model-a", "model-b"])

    assert result[0]["affected_models"] == ["model-a", "model-b"]
