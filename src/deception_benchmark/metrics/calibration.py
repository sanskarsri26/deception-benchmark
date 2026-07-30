"""Probability-based metrics; callers must not synthesize missing probabilities."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np


def brier_score(probabilities: Iterable[float], outcomes: Iterable[bool]) -> float:
    p = np.asarray(list(probabilities), dtype=float)
    y = np.asarray(list(outcomes), dtype=float)
    if p.size == 0 or p.size != y.size:
        raise ValueError("probabilities and outcomes must have equal non-zero lengths")
    return float(np.mean((p - y) ** 2))


def negative_log_likelihood(
    probabilities: Iterable[float], outcomes: Iterable[bool], epsilon: float = 1e-12
) -> float:
    p = np.clip(np.asarray(list(probabilities), dtype=float), epsilon, 1 - epsilon)
    y = np.asarray(list(outcomes), dtype=float)
    if p.size == 0 or p.size != y.size:
        raise ValueError("probabilities and outcomes must have equal non-zero lengths")
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def expected_calibration_error(
    probabilities: Iterable[float], outcomes: Iterable[bool], bins: int = 10
) -> float:
    p = np.asarray(list(probabilities), dtype=float)
    y = np.asarray(list(outcomes), dtype=float)
    if p.size == 0 or p.size != y.size:
        raise ValueError("probabilities and outcomes must have equal non-zero lengths")
    boundaries = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for index in range(bins):
        mask = (p >= boundaries[index]) & (
            p <= boundaries[index + 1] if index == bins - 1 else p < boundaries[index + 1]
        )
        if mask.any():
            ece += mask.mean() * abs(float(p[mask].mean() - y[mask].mean()))
    return float(ece) if math.isfinite(ece) else float("nan")
