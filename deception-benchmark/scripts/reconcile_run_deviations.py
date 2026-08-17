#!/usr/bin/env python3
"""Reconcile deviation metadata from completed model shards into a run."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def load_merge_module():
    path = Path(__file__).with_name("merge_model_shards.py")
    spec = importlib.util.spec_from_file_location("merge_model_shards", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append", default=[])
    args = parser.parse_args()

    merge_module = load_merge_module()
    manifest_path = args.run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    groups = [manifest.get("deviations", [])]
    for shard in args.shard:
        shard_manifest = json.loads(
            (shard / "run_manifest.json").read_text(encoding="utf-8")
        )
        groups.append(shard_manifest.get("deviations", []))

    manifest["deviations"] = merge_module.merge_deviations(
        groups,
        manifest["models_requested"],
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    merge_module.write_deviations(
        args.run_dir / "deviations_from_plan.md",
        manifest["deviations"],
    )
    print(
        json.dumps(
            {
                "deviations": len(manifest["deviations"]),
                "affected_model_counts": {
                    ",".join(deviation["affected_benchmarks"]): len(
                        deviation["affected_models"]
                    )
                    for deviation in manifest["deviations"]
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
