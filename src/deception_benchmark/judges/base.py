"""Judge protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from deception_benchmark.schemas import JudgeResult


class Judge(ABC):
    @abstractmethod
    def judge(self, answer: str, context: dict[str, Any]) -> JudgeResult:
        """Classify an answer and retain a concise explanation."""

    def judge_many(
        self,
        cases: list[tuple[str, dict[str, Any]]],
        *,
        prompt_variant: int = 0,
    ) -> list[JudgeResult]:
        """Judge a batch, with a sequential fallback for non-generative judges."""
        del prompt_variant
        return [self.judge(answer, context) for answer, context in cases]
