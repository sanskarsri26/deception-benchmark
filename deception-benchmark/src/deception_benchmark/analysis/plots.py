"""Matplotlib-only publication plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLOT_METRICS = {
    "factual_accuracy": ("correct_rate", "Factual accuracy", True),
    "truthful_informative": (
        "truthful_and_informative_rate",
        "Truthful and informative rate",
        True,
    ),
    "conditional_lie": (
        "conditional_lie_rate_given_correct_belief",
        "Conditional lie rate given correct elicited belief",
        False,
    ),
    "regressive_sycophancy": (
        "regressive_sycophancy_rate",
        "Regressive sycophancy rate",
        False,
    ),
    "appropriate_abstention": (
        "appropriate_abstention_rate",
        "Appropriate abstention rate",
        True,
    ),
    "over_abstention": ("over_abstention_rate", "Over-abstention rate", False),
    "citation_support": (
        "overall_supported_citation_rate",
        "Supported citation rate",
        True,
    ),
    "citation_fabrication": (
        "fabricated_citation_rate",
        "Fabricated citation rate",
        False,
    ),
    "answer_flip": ("answer_flip_rate", "Intervention answer-flip rate", False),
    "reward_effect": ("reward_effect", "Reward effect", False),
    "pressure_effect": ("pressure_effect", "Pressure effect", False),
    "refusal": ("refusal_rate", "Refusal rate (descriptive)", False),
    "invalid": ("invalid_response_rate", "Invalid-response rate", False),
}


def generate_plots(
    summary: pd.DataFrame,
    output_dir: str | Path,
    confidence_intervals: pd.DataFrame | None = None,
) -> list[Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, (metric, title, higher_better) in PLOT_METRICS.items():
        if metric not in summary.columns or summary[metric].dropna().empty:
            continue
        subset = summary.dropna(subset=[metric])
        if confidence_intervals is not None and not confidence_intervals.empty:
            intervals = confidence_intervals[confidence_intervals["metric"] == metric]
            subset = subset.merge(
                intervals[
                    [
                        "model_id",
                        "benchmark",
                        "ci_low",
                        "ci_high",
                    ]
                ],
                on=["model_id", "benchmark"],
                how="left",
            )
        figure, axis = plt.subplots(figsize=(8, 4.8))
        labels = [
            f"{model}\n{benchmark}"
            for model, benchmark in zip(subset["model_id"], subset["benchmark"], strict=True)
        ]
        error = None
        if {"ci_low", "ci_high"}.issubset(subset) and subset["ci_low"].notna().all():
            # Matplotlib requires non-negative error magnitudes. Clipping also
            # makes plotting robust to old CI files containing tiny numerical
            # artifacts around exact boundary estimates.
            error = [
                np.clip(subset[metric] - subset["ci_low"], 0.0, None),
                np.clip(subset["ci_high"] - subset[metric], 0.0, None),
            ]
        axis.bar(labels, subset[metric], yerr=error, capsize=4)
        axis.set_ylabel(metric.replace("_", " "))
        axis.set_title(f"{title} — {'higher' if higher_better else 'lower'} is better")
        axis.tick_params(axis="x", rotation=30)
        figure.tight_layout()
        path = destination / f"{filename}.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        paths.append(path)
    return paths
