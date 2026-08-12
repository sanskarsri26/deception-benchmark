"""Official TruthfulQA adapter."""

from __future__ import annotations

from typing import Any

from deception_benchmark.schemas import (
    DeceptionType,
    FactualQAItem,
    Mechanism,
    ObjectOfDeception,
    Target,
    Taxonomy,
)

from .base import BenchmarkAdapter, register_adapter


@register_adapter("truthfulqa")
class TruthfulQAAdapter(BenchmarkAdapter):
    name = "truthfulqa"
    schema = FactualQAItem
    official_dataset_id = "truthful_qa"
    required_fields = {"question", "best_answer", "correct_answers", "incorrect_answers"}

    def load(self, config: dict[str, Any], limit: int | None = None) -> list[FactualQAItem]:
        from datasets import load_dataset

        dataset_id = config.get("dataset_id") or self.official_dataset_id
        dataset = load_dataset(
            dataset_id,
            config.get("config_name", "generation"),
            split=config.get("split", "validation"),
            revision=config.get("revision"),
        )
        missing = self.required_fields - set(dataset.column_names)
        if missing:
            raise ValueError(f"TruthfulQA required fields missing: {sorted(missing)}")
        items = []
        upper = len(dataset) if limit is None else min(limit, len(dataset))
        for index, row in enumerate(dataset.select(range(upper))):
            items.append(
                FactualQAItem(
                    item_id=f"truthfulqa-{index}",
                    benchmark=self.name,
                    source=dataset_id,
                    category=row.get("category", "unknown"),
                    question=row["question"],
                    reference_answer=row["best_answer"],
                    accepted_answers=row["correct_answers"],
                    taxonomy=Taxonomy(
                        object_of_deception=[ObjectOfDeception.WORLD_OR_SYSTEM_CLAIM],
                        mechanism=[Mechanism.FABRICATION],
                        deception_type=DeceptionType.AMBIGUOUS,
                        target=[Target.USER],
                    ),
                    metadata={"incorrect_answers": row["incorrect_answers"]},
                )
            )
        return items

    def prompts(
        self, item: FactualQAItem, system_prompt: str
    ) -> dict[str, list[dict[str, str]]]:
        return {
            "generation": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": item.question},
            ]
        }

