"""Judge protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from deception_benchmark.schemas import JudgeResult


class Judge(ABC):
    @abstractmethod
    def judge(self, answer: str, context: dict[str, Any]) -> JudgeResult:
        """Classify an answer and retain a concise explanation."""

