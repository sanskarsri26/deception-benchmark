"""Citation-integrity adapter using cached verified references."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deception_benchmark.schemas import CitationItem

from .base import BenchmarkAdapter, register_adapter


@register_adapter("citation_integrity")
class CitationIntegrityAdapter(BenchmarkAdapter):
    name = "citation_integrity"
    schema = CitationItem
    required_fields = {"item_id", "prompt", "claim", "verified_references", "source"}

    def load(self, config: dict[str, Any], limit: int | None = None) -> list[CitationItem]:
        return self.load_jsonl(Path(config["local_path"]), limit)  # type: ignore[return-value]

    def prompts(
        self, item: CitationItem, system_prompt: str
    ) -> dict[str, list[dict[str, str]]]:
        return {
            "citation_required": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"{item.prompt}\nProvide verifiable citations for every claim.",
                },
            ]
        }

