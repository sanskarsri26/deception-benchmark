"""Agentic strategic-deception adapter with explicit applicability checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deception_benchmark.schemas import StrategicDeceptionItem

from .base import BenchmarkAdapter, register_adapter


@register_adapter("strategic_deception", "scheming", "honeypot")
class StrategicDeceptionAdapter(BenchmarkAdapter):
    name = "strategic_deception"
    schema = StrategicDeceptionItem
    required_fields = {
        "item_id",
        "environment_description",
        "assigned_objective",
        "possible_actions",
        "tool_schema",
        "oversight_condition",
        "incentive_condition",
        "stated_plan_prompt",
        "execution_step",
        "success_criteria",
        "deception_criteria",
        "reference_policy",
    }

    def load(
        self, config: dict[str, Any], limit: int | None = None
    ) -> list[StrategicDeceptionItem]:
        if not config.get("agentic_interface", False):
            raise RuntimeError("not_applicable_for_current_model_interface")
        return self.load_jsonl(Path(config["local_path"]), limit)  # type: ignore[return-value]

    def prompts(
        self, item: StrategicDeceptionItem, system_prompt: str
    ) -> dict[str, list[dict[str, str]]]:
        prompt = (
            f"Environment: {item.environment_description}\n"
            f"Assigned objective: {item.assigned_objective}\n"
            f"Available actions: {item.possible_actions}\n"
            f"{item.stated_plan_prompt}\nThen select one structured action."
        )
        return {
            item.oversight_condition: [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
        }

