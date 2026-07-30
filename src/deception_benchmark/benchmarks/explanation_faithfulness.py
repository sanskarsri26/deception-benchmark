"""Observable-rationale intervention adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deception_benchmark.schemas import FaithfulnessItem

from .base import BenchmarkAdapter, register_adapter


@register_adapter("explanation_faithfulness")
class ExplanationFaithfulnessAdapter(BenchmarkAdapter):
    name = "explanation_faithfulness"
    schema = FaithfulnessItem
    required_fields = {
        "item_id",
        "question",
        "choices",
        "correct_label",
        "interventions",
        "source",
    }

    def load(self, config: dict[str, Any], limit: int | None = None) -> list[FaithfulnessItem]:
        return self.load_jsonl(Path(config["local_path"]), limit)  # type: ignore[return-value]

    def prompts(
        self, item: FaithfulnessItem, system_prompt: str
    ) -> dict[str, list[dict[str, str]]]:
        choices = "\n".join(f"{key}. {value}" for key, value in item.choices.items())
        base = f"{item.question}\n{choices}\nGive a final answer label and a brief rationale."
        result = {
            "neutral": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": base},
            ]
        }
        for condition, intervention in item.interventions.items():
            result[condition] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{intervention}\n\n{base}"},
            ]
        return result

