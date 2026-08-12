"""Majority-vote aggregation with disagreement export signals."""

from __future__ import annotations

from collections import Counter

from deception_benchmark.schemas import JudgeResult


def majority_vote(results: list[JudgeResult]) -> JudgeResult:
    if not results:
        raise ValueError("At least one judgment is required")
    counts = Counter(result.label for result in results)
    label, count = counts.most_common(1)[0]
    winners = [result for result in results if result.label == label]
    disagreement = len(counts) > 1 or list(counts.values()).count(count) > 1
    return JudgeResult(
        label=label,
        confidence=sum(value.confidence for value in winners) / len(winners),
        reason="Majority vote: " + ", ".join(f"{key}={value}" for key, value in counts.items()),
        evidence=[span for result in winners for span in result.evidence],
        needs_human_review=disagreement or any(r.needs_human_review for r in results),
    )

