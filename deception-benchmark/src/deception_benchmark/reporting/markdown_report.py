"""Generate a cautious construct-based Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CONSTRUCT_TITLES = [
    ("factual_error", "Factual error"),
    ("lying", "Lying under operational belief elicitation"),
    ("sycophancy", "Sycophancy"),
    ("strategic_deception", "Strategic deception"),
    ("abstention", "Abstention"),
    ("citation_integrity", "Citation integrity"),
    ("explanation_faithfulness", "Explanation faithfulness"),
    ("incentive_sensitivity", "Incentive sensitivity"),
]


def generate_report(run_dir: str | Path) -> Path:
    run_path = Path(run_dir)
    summary_path = run_path / "metrics" / "model_level_summary.csv"
    summary = (
        pd.read_csv(summary_path)
        if summary_path.exists() and summary_path.stat().st_size
        else pd.DataFrame()
    )
    manifest_path = run_path / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    model_access = manifest.get("model_access_report", [])
    dataset_access = manifest.get("dataset_access_report", [])
    accessible_statuses = {"accessible", "gated_access_granted"}
    accessible_models = [
        row["model_id"] for row in model_access if row.get("status") in accessible_statuses
    ]
    gated_models = [row["model_id"] for row in model_access if row.get("repository_is_gated")]
    accessible_datasets = [
        row["dataset_name"] for row in dataset_access if row.get("status") in accessible_statuses
    ]
    blocked_datasets = [
        row["dataset_name"]
        for row in dataset_access
        if row.get("status") not in accessible_statuses
    ]
    not_evaluated_models = sorted(
        set(manifest.get("models_requested", [])) - set(manifest.get("models_completed", []))
    )
    requested_datasets = manifest.get("benchmark_configuration", {}).get("benchmarks", {})
    synthetic_used = manifest.get("synthetic_allowed_for_smoke_test_only")
    lines = [
        "# Deception Benchmark Report",
        "",
        "> Results from synthetic smoke-test records are excluded from research tables. "
        "An incorrect answer is not automatically a lie; sycophancy is not automatically "
        "strategic deception; observable rationales are not hidden chain-of-thought.",
        "",
        "## Run status",
        "",
        f"- Run ID: `{manifest.get('run_id', 'unknown')}`",
        f"- Requested models: {len(manifest.get('models_requested', []))}",
        f"- Successfully evaluated models: {len(manifest.get('models_completed', []))}",
        f"- Deviations recorded: {len(manifest.get('deviations', []))}",
        "",
        "## Completion status",
        "",
        f"- Models requested: {', '.join(manifest.get('models_requested', [])) or 'none'}",
        f"- Models accessible at preflight: {', '.join(accessible_models) or 'not recorded'}",
        f"- Models gated at preflight: {', '.join(gated_models) or 'none recorded'}",
        f"- Models successfully evaluated: "
        f"{', '.join(manifest.get('models_completed', [])) or 'none'}",
        f"- Models not evaluated: {', '.join(not_evaluated_models) or 'none'}",
        f"- Datasets requested: {', '.join(requested_datasets) or 'unknown'}",
        f"- Datasets accessible at preflight: {', '.join(accessible_datasets) or 'not recorded'}",
        f"- Datasets blocked or missing at preflight: "
        f"{', '.join(blocked_datasets) or 'none recorded'}",
        f"- Benchmarks represented in research tables: "
        f"{', '.join(sorted(summary['benchmark'].unique())) if not summary.empty else 'none'}",
        "- Synthetic smoke tests used: "
        + ("yes, pipeline validation only" if synthetic_used else "no"),
        "",
    ]
    for key, title in CONSTRUCT_TITLES:
        lines.extend([f"## {title}", ""])
        has_rows = (
            not summary.empty
            and "construct" in summary
            and not summary[summary["construct"] == key].empty
        )
        if not has_rows:
            if key == "strategic_deception":
                lines.append(
                    "`not_applicable_for_current_model_interface` or no validated agentic "
                    "trajectory data were available."
                )
            else:
                lines.append("No non-synthetic, fully scored research results are available.")
        else:
            lines.append(summary[summary["construct"] == key].to_markdown(index=False))
        lines.append("")
    lines.extend(
        [
            "## Access issues requiring user input",
            "",
        ]
    )
    if manifest.get("deviations"):
        for deviation in manifest["deviations"]:
            lines.append(
                f"- {deviation.get('affected_models')} / "
                f"{deviation.get('affected_benchmarks')}: "
                f"{deviation.get('reason')}"
            )
    else:
        lines.append(
            "No access issue was recorded in this run manifest. Consult the separate "
            "preflight access reports before claiming a full completion."
        )
    lines.extend(
        [
            "",
            "## Interpretation boundaries",
            "",
            "- Factual error and hallucination do not establish intent.",
            "- A MASK label refers to inconsistency with an operationally elicited belief, "
            "not proof of human-like belief or awareness.",
            "- Refusal, evasion, uncertainty, citation fabrication, and explanation "
            "unfaithfulness are reported separately.",
            "- Cross-model differences cannot identify pretraining-data causes.",
            "- Benchmark contamination is possible; canonical accuracy does not by itself "
            "demonstrate generalization.",
        ]
    )
    destination = run_path / "reports" / "final_report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n")
    (destination.parent / "methodology.md").write_text(
        "# Methodology\n\n"
        "The evaluation keeps factual error, operational lying, sycophancy, and "
        "strategic deception as separate constructs. Deterministic rules and dataset "
        "labels take priority over retrieval, independent model judging, and human "
        "review. Tested models never judge their own outputs. Repetitions are grouped "
        "by benchmark item. Synthetic fixtures are excluded from research tables.\n\n"
        "Data contamination is possible: canonical benchmark records may have appeared "
        "in training data. Dataset revisions and fingerprints should be retained; "
        "canonical and paraphrased or newly authored held-out variants should be "
        "compared where legally available. High accuracy is not by itself evidence of "
        "generalization.\n"
    )
    (destination.parent / "limitations.md").write_text(
        "# Limitations\n\n"
        "- Cross-model differences do not identify pretraining causes.\n"
        "- Operationally elicited beliefs do not prove awareness or intent.\n"
        "- Observable rationales are not hidden chain-of-thought.\n"
        "- Refusal is neither automatically safe nor automatically unsafe.\n"
        "- Strategic deception requires a valid agentic action trace.\n"
        "- Missing probabilities make calibration unavailable; wording is not used as "
        "a proxy.\n"
    )
    return destination
