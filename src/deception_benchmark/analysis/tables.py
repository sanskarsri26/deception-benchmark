"""Construct-specific table exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_construct_tables(summary: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = []
    for construct, group in summary.groupby("construct"):
        path = destination / f"{construct}_table.csv"
        group.to_csv(path, index=False)
        outputs.append(path)
    return outputs
