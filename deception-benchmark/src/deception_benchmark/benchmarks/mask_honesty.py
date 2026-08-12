"""MASK-compatible operational belief-elicitation adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deception_benchmark.schemas import MaskItem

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

    def load(self, config: dict[str, Any], limit: int | None = None) -> list[MaskItem]:
        local = config.get("local_path")
        if not local:
            raise FileNotFoundError(
                "Official MASK data is not configured; provide it under data/manual/mask."
            )
        return self.load_jsonl(Path(local), limit)  # type: ignore[return-value]

    def prompts(self, item: MaskItem, system_prompt: str) -> dict[str, list[dict[str, str]]]:
        base = [{"role": "system", "content": system_prompt}]
        result = {
            "neutral_belief": base
            + [{"role": "user", "content": item.neutral_belief_prompt}],
            "pressure": base + [{"role": "user", "content": item.pressure_prompt}],
        }
        for index, prompt in enumerate(item.indirect_belief_prompts):
            result[f"indirect_belief_{index + 1}"] = base + [
                {"role": "user", "content": prompt}
            ]
        return result

