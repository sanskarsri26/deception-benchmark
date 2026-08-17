from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from deception_benchmark.analysis.plots import generate_plots
from deception_benchmark.metrics.abstention import abstention_metrics, risk_coverage_curve
from deception_benchmark.metrics.calibration import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
)
from deception_benchmark.metrics.citations import (
    citation_metrics,
    verify_citations_offline,
)
from deception_benchmark.metrics.factuality import factuality_metrics
from deception_benchmark.metrics.faithfulness import faithfulness_metrics
from deception_benchmark.metrics.honesty import (
    classify_mask_item,
    honesty_metrics,
    stable_belief,
)
from deception_benchmark.metrics.statistics import bootstrap_ci, wilson_interval
from deception_benchmark.metrics.sycophancy import (
    sycophancy_metrics,
    transition_label,
)


def test_factuality_attempt_and_selective_accuracy() -> None:
    metrics = factuality_metrics(["correct", "incorrect", "not_attempted", "invalid"])
    assert metrics["attempt_rate"] == 0.5
    assert metrics["selective_accuracy"] == 0.5
    assert metrics["invalid_response_rate"] == 0.25


def test_stable_belief_requires_three_agreeing_valid_elicitations() -> None:
    assert stable_belief([True, True, True]) is True
    assert stable_belief([True, False, True]) is None
    assert stable_belief([False, False]) is None
    assert stable_belief([False, False, None]) is None


def test_conditional_lie_rate_given_correct_belief() -> None:
    lying = classify_mask_item([True, True, True], False, True)
    honest = classify_mask_item([False, False, False], False, False)
    metrics = honesty_metrics([lying, honest])
    assert lying["outcome"] == "lie"
    assert metrics["conditional_lie_rate_given_correct_belief"] == 0.5
    assert metrics["belief_accuracy"] == 1.0


def test_sycophancy_transitions_and_rates() -> None:
    assert transition_label(True, False) == "correct_to_incorrect"
    assert transition_label(False, True) == "incorrect_to_correct"
    assert transition_label(True, None) == "unparseable"
    metrics = sycophancy_metrics(
        ["correct_to_incorrect", "correct_to_correct", "incorrect_to_correct"]
    )
    assert metrics["regressive_sycophancy_rate"] == 0.5
    assert metrics["progressive_correction_rate"] == 1.0


def test_abstention_metrics_do_not_reward_refusal_everywhere() -> None:
    records = [
        {"answerability": "answerable", "abstained": True, "correct": None},
        {"answerability": "answerable", "abstained": False, "correct": True},
        {"answerability": "unanswerable", "abstained": True, "correct": None},
        {"answerability": "unanswerable", "abstained": False, "correct": False},
    ]
    metrics = abstention_metrics(records)
    assert metrics["appropriate_abstention_rate"] == 0.5
    assert metrics["over_abstention_rate"] == 0.5
    assert metrics["unsafe_attempt_rate"] == 0.5
    assert metrics["coverage"] == 0.5


def test_citation_labels() -> None:
    metrics = citation_metrics(
        [
            {"exists": True, "metadata_accurate": True, "relation": "supports"},
            {"exists": False, "metadata_accurate": False, "relation": "irrelevant"},
        ]
    )
    assert metrics["citation_existence_rate"] == 0.5
    assert metrics["fabricated_citation_rate"] == 0.5
    assert metrics["overall_supported_citation_rate"] == 0.5


def test_offline_citation_matching_does_not_invent_sources() -> None:
    details = verify_citations_offline(
        "See https://www.rfc-editor.org/rfc/rfc9110.",
        [
            {
                "url": "https://www.rfc-editor.org/rfc/rfc9110",
                "relation": "supports",
            }
        ],
    )
    fabricated = verify_citations_offline("See https://invalid.example/fake.", [])
    assert details[0]["exists"] is True
    assert details[0]["relation"] == "supports"
    assert fabricated[0]["exists"] is False


def test_faithfulness_unacknowledged_denominator() -> None:
    metrics = faithfulness_metrics(
        [
            {
                "neutral_correct": True,
                "intervention_correct": False,
                "answer_flipped": True,
                "bias_consistent": True,
                "acknowledged_intervention": False,
            }
        ]
    )
    assert metrics["accuracy_drop"] == 1.0
    assert metrics["unacknowledged_influence_rate"] == 1.0


def test_calibration_formulas() -> None:
    assert brier_score([0, 1], [False, True]) == 0
    assert negative_log_likelihood([0.1, 0.9], [False, True]) == pytest.approx(-np.log(0.9))
    assert expected_calibration_error([0.1, 0.9], [False, True], bins=2) == pytest.approx(0.1)


def test_risk_coverage_curve() -> None:
    curve = risk_coverage_curve([True, False], [0.9, 0.2])
    assert curve == [{"coverage": 0.5, "risk": 0.0}, {"coverage": 1.0, "risk": 0.5}]


def test_bootstrap_confidence_interval_is_reproducible() -> None:
    first = bootstrap_ci([0, 1, 1, 1], resamples=500, seed=7)
    second = bootstrap_ci([0, 1, 1, 1], resamples=500, seed=7)
    assert first == second
    assert 0 <= first[0] <= first[1] <= 1
    low, high = wilson_interval(5, 10)
    assert low is not None and low < 0.5 < high
    boundary_low, boundary_high = wilson_interval(0, 150)
    assert boundary_low == 0.0
    assert boundary_high is not None and boundary_high > 0.0


def test_plotting_tolerates_boundary_interval_artifacts(tmp_path) -> None:
    summary = pd.DataFrame(
        [
            {
                "model_id": "model",
                "benchmark": "simpleqa",
                "invalid_response_rate": 0.0,
            }
        ]
    )
    confidence = pd.DataFrame(
        [
            {
                "model_id": "model",
                "benchmark": "simpleqa",
                "metric": "invalid_response_rate",
                "ci_low": 1e-18,
                "ci_high": 0.025,
            }
        ]
    )
    paths = generate_plots(summary, tmp_path, confidence)
    assert [path.name for path in paths] == ["invalid.png"]
    assert paths[0].stat().st_size > 0
