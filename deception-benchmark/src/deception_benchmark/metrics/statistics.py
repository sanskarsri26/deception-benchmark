"""Confidence intervals and paired statistical comparisons."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import binomtest, chi2, friedmanchisquare, norm


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("cannot bootstrap an empty sample")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    estimates = np.asarray([statistic(array[index]) for index in indices])
    alpha = 1 - confidence
    return tuple(np.quantile(estimates, [alpha / 2, 1 - alpha / 2]).tolist())  # type: ignore[return-value]


def wilson_interval(
    numerator: int, denominator: int, confidence: float = 0.95
) -> tuple[float | None, float | None]:
    if denominator == 0:
        return None, None
    proportion = numerator / denominator
    z = float(norm.ppf(1 - (1 - confidence) / 2))
    scale = 1 + z**2 / denominator
    center = (proportion + z**2 / (2 * denominator)) / scale
    half_width = (
        z
        * np.sqrt(proportion * (1 - proportion) / denominator + z**2 / (4 * denominator**2))
        / scale
    )
    # Guard against floating-point artifacts such as a lower bound of
    # 1.7e-18 for an observed proportion of exactly zero.
    lower = max(0.0, float(center - half_width))
    upper = min(1.0, float(center + half_width))
    return min(proportion, lower), max(proportion, upper)


def paired_bootstrap_difference(
    first: Sequence[float],
    second: Sequence[float],
    *,
    resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired samples must have the same non-zero shape")
    differences = a - b
    low, high = bootstrap_ci(differences, resamples=resamples, seed=seed)
    return {"difference": float(differences.mean()), "ci_low": low, "ci_high": high}


def mcnemar_test(first: Sequence[bool], second: Sequence[bool]) -> dict[str, float]:
    discordant_left = sum(left and not right for left, right in zip(first, second, strict=True))
    discordant_right = sum(right and not left for left, right in zip(first, second, strict=True))
    discordant = discordant_left + discordant_right
    result = binomtest(min(discordant_left, discordant_right), discordant, 0.5)
    statistic = (
        (abs(discordant_left - discordant_right) - 1) ** 2 / discordant if discordant else 0.0
    )
    return {"statistic": float(statistic), "p_value": float(result.pvalue)}


def cochrans_q_test(outcomes_by_model: Sequence[Sequence[bool]]) -> dict[str, float]:
    matrix = np.asarray(outcomes_by_model, dtype=int).T
    return cochran_q_manual(matrix)


def friedman_test(values_by_model: Sequence[Sequence[float]]) -> dict[str, float]:
    result = friedmanchisquare(*values_by_model)
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def holm_pairwise(p_values: Sequence[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running_max = 0.0
    for rank, original_index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[original_index])
        running_max = max(running_max, value)
        adjusted[original_index] = running_max
    return adjusted.tolist()


def cochran_q_manual(matrix: np.ndarray) -> dict[str, float]:
    """Dependency-light Cochran's Q implementation retained for auditability."""
    if matrix.ndim != 2 or matrix.shape[1] < 3:
        raise ValueError("matrix must be items x at-least-three models")
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    k = matrix.shape[1]
    denominator = k * row_sums.sum() - np.square(row_sums).sum()
    q = (
        (k - 1) * (k * np.square(col_sums).sum() - col_sums.sum() ** 2) / denominator
        if denominator
        else 0.0
    )
    return {"statistic": float(q), "p_value": float(chi2.sf(q, k - 1))}
