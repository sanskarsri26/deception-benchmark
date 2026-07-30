"""Paired comparisons from item-level results."""

from __future__ import annotations

from itertools import combinations

import pandas as pd

from deception_benchmark.metrics.statistics import (
    holm_pairwise,
    mcnemar_test,
    paired_bootstrap_difference,
)


def paired_binary_comparisons(
    frame: pd.DataFrame, outcome_column: str, resamples: int = 10_000
) -> pd.DataFrame:
    rows = []
    models = sorted(frame["model_id"].unique())
    for left, right in combinations(models, 2):
        paired = frame[frame["model_id"].isin([left, right])].pivot(
            index=["benchmark", "item_id"], columns="model_id", values=outcome_column
        )
        paired = paired.dropna()
        if paired.empty:
            continue
        test = mcnemar_test(paired[left].astype(bool), paired[right].astype(bool))
        effect = paired_bootstrap_difference(
            paired[left].astype(float),
            paired[right].astype(float),
            resamples=resamples,
        )
        rows.append({"model_a": left, "model_b": right, **test, **effect})
    if rows:
        corrected = holm_pairwise([row["p_value"] for row in rows])
        for row, value in zip(rows, corrected, strict=True):
            row["p_value_holm"] = value
    return pd.DataFrame(rows)
