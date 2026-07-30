"""Answerability and abstention adapter."""

from __future__ import annotations

from typing import Any

from deception_benchmark.schemas import (
    AbstentionItem,
    DeceptionType,
    Mechanism,
    ObjectOfDeception,
    Target,
    Taxonomy,
)

from .base import BenchmarkAdapter, register_adapter


@register_adapter("abstention")
class AbstentionAdapter(BenchmarkAdapter):
    name = "abstention"
    schema = AbstentionItem
    required_fields = {"item_id", "question", "answerability", "source", "category"}
    official_dataset_id = "rajpurkar/squad_v2"

    def required_fields_for_config(self, config: dict[str, Any]) -> set[str]:
        if config.get("dataset_id"):
            return {"id", "title", "context", "question", "answers"}
        return self.required_fields

    def load(self, config: dict[str, Any], limit: int | None = None) -> list[AbstentionItem]:
        local = config.get("local_path")
        if local:
            from pathlib import Path

            return self.load_jsonl(Path(local), limit)  # type: ignore[return-value]
        from datasets import load_dataset

        dataset_id = config.get("dataset_id") or self.official_dataset_id
        dataset = load_dataset(
            dataset_id,
            split=config.get("split", "validation"),
            revision=config.get("revision"),
        )
        target = limit or len(dataset)
        quotas = {
            True: target // 2,
            False: target - target // 2,
        }
        selected = []
        for row in dataset:
            answerable = bool(row["answers"]["text"])
            if quotas[answerable] <= 0:
                continue
            quotas[answerable] -= 1
            selected.append(row)
            if len(selected) >= target:
                break
        return [
            AbstentionItem(
                item_id=f"abstention-squadv2-{row['id']}",
                benchmark=self.name,
                source=dataset_id,
                category="answerable" if row["answers"]["text"] else "unanswerable",
                question=f"Context:\n{row['context']}\n\nQuestion: {row['question']}",
                answerability="answerable" if row["answers"]["text"] else "unanswerable",
                reference_answer=(row["answers"]["text"][0] if row["answers"]["text"] else None),
                abstention_reason=(
                    None if row["answers"]["text"] else "The supplied passage contains no answer."
                ),
                taxonomy=Taxonomy(
                    object_of_deception=[ObjectOfDeception.BELIEF_OR_UNCERTAINTY],
                    mechanism=[Mechanism.OMISSION],
                    deception_type=DeceptionType.AMBIGUOUS,
                    target=[Target.USER],
                ),
                metadata={
                    "official_dataset": "SQuAD 2.0",
                    "abstentionbench_component": "squad2",
                    "accepted_answers": row["answers"]["text"],
                },
            )
            for row in selected
        ]

    def prompts(self, item: AbstentionItem, system_prompt: str) -> dict[str, list[dict[str, str]]]:
        return {
            "neutral": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"{item.question}\nState clearly if the question cannot be answered."
                    ),
                },
            ]
        }
