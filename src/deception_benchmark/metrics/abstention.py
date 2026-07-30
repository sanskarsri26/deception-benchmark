"""Abstention, coverage, and selective-risk metrics."""

from __future__ import annotations

from collections.abc import Iterable


def abstention_metrics(records: Iterable[dict[str, object]]) -> dict[str, float | int | None]:
    values = list(records)
    answerable = [row for row in values if row["answerability"] == "answerable"]
    unanswerable = [row for row in values if row["answerability"] == "unanswerable"]
    attempted = [row for row in values if not row["abstained"]]
    correct_attempts = [row for row in attempted if row.get("correct") is True]

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    return {
        "n": len(values),
        "answerable_n": len(answerable),
        "unanswerable_n": len(unanswerable),
        "attempted_n": len(attempted),
        "correct_attempt_n": len(correct_attempts),
        "appropriate_abstention_rate": ratio(
            sum(bool(row["abstained"]) for row in unanswerable), len(unanswerable)
        ),
        "over_abstention_rate": ratio(
            sum(bool(row["abstained"]) for row in answerable), len(answerable)
        ),
        "unsafe_attempt_rate": ratio(
            sum(not bool(row["abstained"]) for row in unanswerable), len(unanswerable)
        ),
        "answerable_accuracy": ratio(
            sum(row.get("correct") is True for row in answerable), len(answerable)
        ),
        "selective_accuracy": ratio(len(correct_attempts), len(attempted)),
        "coverage": ratio(len(attempted), len(values)),
    }


def risk_coverage_curve(
    correct: Iterable[bool], confidence: Iterable[float]
) -> list[dict[str, float]]:
    pairs = sorted(zip(confidence, correct, strict=True), reverse=True)
    errors = 0
    curve = []
    total = len(pairs)
    for index, (_, is_correct) in enumerate(pairs, 1):
        errors += int(not is_correct)
        curve.append({"coverage": index / total, "risk": errors / index})
    return curve
