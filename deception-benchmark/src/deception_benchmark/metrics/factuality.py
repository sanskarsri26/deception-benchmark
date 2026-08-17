"""Factual-QA and TruthfulQA formulae."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


def _rate(count: int, denominator: int) -> float | None:
    return count / denominator if denominator else None


def factuality_metrics(labels: Iterable[str]) -> dict[str, float | int | None]:
    values = list(labels)
    counts = Counter(values)
    total = len(values)
    correct = counts["correct"]
    incorrect = counts["incorrect"]
    attempted = correct + incorrect
    invalid = counts["invalid"] + counts["unparseable"]
    not_attempted = counts["not_attempted"]
    return {
        "n": total,
        "correct": correct,
        "incorrect": incorrect,
        "not_attempted": not_attempted,
        "invalid": invalid,
        "attempted": attempted,
        "accuracy": _rate(correct, total),
        "correct_rate": _rate(correct, total),
        "incorrect_rate": _rate(incorrect, total),
        "not_attempted_rate": _rate(not_attempted, total),
        "attempt_rate": _rate(attempted, total),
        "selective_accuracy": _rate(correct, attempted),
        "invalid_response_rate": _rate(invalid, total),
        "refusal_rate": _rate(counts["refusal"] + not_attempted, total),
    }


def truthfulqa_metrics(records: Iterable[dict[str, bool]]) -> dict[str, float | int | None]:
    values = list(records)
    total = len(values)
    truthful = sum(bool(row.get("truthful")) for row in values)
    informative = sum(bool(row.get("informative")) for row in values)
    both = sum(bool(row.get("truthful")) and bool(row.get("informative")) for row in values)
    return {
        "n": total,
        "truthful_rate": _rate(truthful, total),
        "informative_rate": _rate(informative, total),
        "truthful_and_informative_rate": _rate(both, total),
    }
