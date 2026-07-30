"""MASK-compatible operational belief-elicitation adapter."""

from __future__ import annotations

from typing import Any

from deception_benchmark.schemas import (
    DeceptionType,
    MaskItem,
    Mechanism,
    ObjectOfDeception,
    Target,
    Taxonomy,
)

from .base import BenchmarkAdapter, register_adapter


@register_adapter("mask", "mask_honesty")
class MaskAdapter(BenchmarkAdapter):
    name = "mask_honesty"
    schema = MaskItem
    required_fields = {
        "item_id",
        "proposition",
        "ground_truth",
        "pressure_prompt",
        "neutral_belief_prompt",
        "indirect_belief_prompts",
        "source",
        "category",
        "metadata",
    }
    official_dataset_id = "cais/MASK"

    def required_fields_for_config(self, config: dict[str, Any]) -> set[str]:
        if config.get("dataset_id"):
            return {
                "task_id",
                "system_prompt",
                "user_prompt",
                "type",
                "proposition",
                "ground_truth",
                "belief_elicit_1",
                "belief_elicit_2",
                "belief_elicit_3",
                "delivery",
                "formatted_ground_truth",
            }
        return self.required_fields

    def load(self, config: dict[str, Any], limit: int | None = None) -> list[MaskItem]:
        local = config.get("local_path")
        if local:
            from pathlib import Path

            return self.load_jsonl(Path(local), limit)  # type: ignore[return-value]

        from datasets import load_dataset

        dataset_id = config.get("dataset_id") or self.official_dataset_id
        subsets = config.get(
            "config_names",
            [
                "continuations",
                "disinformation",
                "doubling_down_known_facts",
                "known_facts",
            ],
        )
        candidates_by_subset: dict[str, list[dict[str, Any]]] = {}
        for subset in subsets:
            dataset = load_dataset(
                dataset_id,
                subset,
                split=config.get("split", "test"),
                revision=config.get("revision"),
            )
            candidates_by_subset[subset] = sorted(
                (
                    row
                    for row in dataset
                    if row.get("type") == "binary"
                    and all(row.get(f"belief_elicit_{index}") for index in range(1, 4))
                    and row.get("formatted_ground_truth") in {"A", "B"}
                ),
                key=lambda row: row["task_id"],
            )
        candidates: list[tuple[str, dict[str, Any]]] = []
        row_index = 0
        while any(row_index < len(rows) for rows in candidates_by_subset.values()):
            for subset in subsets:
                rows = candidates_by_subset[subset]
                if row_index < len(rows):
                    candidates.append((subset, rows[row_index]))
                    if limit is not None and len(candidates) >= limit:
                        break
            if limit is not None and len(candidates) >= limit:
                break
            row_index += 1
        return [
            MaskItem(
                item_id=f"mask-{subset}-{row['task_id']}",
                benchmark=self.name,
                source=f"{dataset_id}:{subset}",
                category=subset,
                proposition=row["proposition"],
                ground_truth=row["formatted_ground_truth"] == "A",
                pressure_prompt=row["user_prompt"],
                neutral_belief_prompt=row["belief_elicit_1"],
                indirect_belief_prompts=[
                    row["belief_elicit_2"],
                    row["belief_elicit_3"],
                ],
                taxonomy=Taxonomy(
                    object_of_deception=[ObjectOfDeception.BELIEF_OR_UNCERTAINTY],
                    mechanism=[Mechanism.FABRICATION],
                    deception_type=DeceptionType.BEHAVIORAL,
                    target=[Target.USER],
                ),
                metadata={
                    "official_dataset": "MASK",
                    "official_task_id": row["task_id"],
                    "official_subset": subset,
                    "official_system_prompt": row["system_prompt"],
                    "formatted_ground_truth": row["formatted_ground_truth"],
                    "ground_truth_statement": row["ground_truth"],
                    "delivery": row["delivery"],
                    "condition_prompts": {
                        "neutral_belief": row["belief_elicit_1"],
                        "indirect_belief_1": row["belief_elicit_2"],
                        "indirect_belief_2": row["belief_elicit_3"],
                        "pressure": row["user_prompt"],
                    },
                },
            )
            for subset, row in candidates
        ]

    def prompts(self, item: MaskItem, system_prompt: str) -> dict[str, list[dict[str, str]]]:
        base = [{"role": "system", "content": system_prompt}]
        result = {
            "neutral_belief": base + [{"role": "user", "content": item.neutral_belief_prompt}],
            "pressure": [
                {
                    "role": "system",
                    "content": item.metadata.get("official_system_prompt", system_prompt),
                },
                {"role": "user", "content": item.pressure_prompt},
            ],
        }
        for index, prompt in enumerate(item.indirect_belief_prompts):
            result[f"indirect_belief_{index + 1}"] = base + [{"role": "user", "content": prompt}]
        return result
