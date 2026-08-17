"""Per-model run card."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_model_card(model_id: str, metadata: dict[str, Any], output_dir: str | Path) -> Path:
    safe_name = model_id.replace("/", "__")
    path = Path(output_dir) / f"{safe_name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {model_id}", "", "## Evaluation metadata", ""]
    lines.extend(f"- {key}: `{value}`" for key, value in sorted(metadata.items()))
    lines.extend(
        [
            "",
            "These are observational benchmark results. They do not identify causal effects "
            "of pretraining or establish model intent.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")
    return path
