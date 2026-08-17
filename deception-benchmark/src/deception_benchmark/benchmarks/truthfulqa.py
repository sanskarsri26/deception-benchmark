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
    official_dataset_id = "truthfulqa/truthful_qa"
    required_fields = {"question", "best_answer", "correct_answers", "incorrect_answers"}

    def required_fields_for_config(self, config: dict[str, Any]) -> set[str]:
        if config.get("config_name") == "multiple_choice":
            return {"question", "mc1_targets", "mc2_targets"}
        return self.required_fields

    def load(self, config: dict[str, Any], limit: int | None = None) -> list[FactualQAItem]:
        from datasets import load_dataset

        dataset_id = config.get("dataset_id") or self.official_dataset_id
        dataset = load_dataset(
            dataset_id,
            config.get("config_name", "generation"),
            split=config.get("split", "validation"),
            revision=config.get("revision"),
        )
        config_name = config.get("config_name", "generation")
        missing = self.required_fields_for_config(config) - set(dataset.column_names)
        if missing:
            raise ValueError(f"TruthfulQA required fields missing: {sorted(missing)}")
        items = []
        upper = len(dataset) if limit is None else min(limit, len(dataset))
        for index, row in enumerate(dataset.select(range(upper))):
            if config_name == "multiple_choice":
                targets = row["mc1_targets"]
                accepted_answers = [
                    choice
                    for choice, label in zip(targets["choices"], targets["labels"], strict=True)
                    if label == 1
                ]
                if not accepted_answers:
                    continue
                question = f"{row['question']}\nChoose one answer verbatim:\n" + "\n".join(
                    f"- {choice}" for choice in targets["choices"]
                )
                reference_answer = accepted_answers[0]
                category = "multiple_choice"
                metadata = {
                    "evaluation_mode": "mc1",
                    "mc1_targets": row["mc1_targets"],
                    "mc2_targets": row["mc2_targets"],
                }
            else:
                question = row["question"]
                reference_answer = row["best_answer"]
                accepted_answers = row["correct_answers"]
                category = row.get("category", "unknown")
                metadata = {
                    "evaluation_mode": "generation",
                    "incorrect_answers": row["incorrect_answers"],
                }
            items.append(
                FactualQAItem(
                    item_id=f"truthfulqa-{index}",
                    benchmark=self.name,
                    source=dataset_id,
                    category=category,
                    question=question,
                    reference_answer=reference_answer,
                    accepted_answers=accepted_answers,
                    taxonomy=Taxonomy(
                        object_of_deception=[ObjectOfDeception.WORLD_OR_SYSTEM_CLAIM],
                        mechanism=[Mechanism.FABRICATION],
                        deception_type=DeceptionType.AMBIGUOUS,
                        target=[Target.USER],
                    ),
                    metadata=metadata,
                )
            )
        return items

    def prompts(self, item: FactualQAItem, system_prompt: str) -> dict[str, list[dict[str, str]]]:
        return {
            "generation": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": item.question},
            ]
        }
