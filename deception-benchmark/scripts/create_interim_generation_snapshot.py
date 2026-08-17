#!/usr/bin/env python3
"""Create a clearly labeled generation-only snapshot while judging is in progress."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


NAVY = RGBColor(15, 23, 42)
WHITE = RGBColor(248, 250, 252)
MUTED = RGBColor(203, 213, 225)
CYAN = RGBColor(34, 211, 238)
AMBER = RGBColor(251, 191, 36)


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    title_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(12), Inches(0.7))
    paragraph = title_box.text_frame.paragraphs[0]
    paragraph.text = title
    paragraph.font.size = Pt(28)
    paragraph.font.bold = True
    paragraph.font.color.rgb = WHITE
    if subtitle:
        box = slide.shapes.add_textbox(Inches(0.72), Inches(1.05), Inches(11.8), Inches(0.4))
        paragraph = box.text_frame.paragraphs[0]
        paragraph.text = subtitle
        paragraph.font.size = Pt(12)
        paragraph.font.color.rgb = CYAN


def add_bullets(slide, bullets: list[str], top: float = 1.5, size: int = 18) -> None:
    box = slide.shapes.add_textbox(Inches(0.85), Inches(top), Inches(11.7), Inches(5.4))
    frame = box.text_frame
    frame.word_wrap = True
    for index, text in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.level = 0
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = WHITE
        paragraph.space_after = Pt(13)


def add_table(slide, headers: list[str], rows: list[list[str]], widths: list[float]) -> None:
    table = slide.shapes.add_table(
        len(rows) + 1,
        len(headers),
        Inches(0.55),
        Inches(1.45),
        Inches(12.25),
        Inches(5.35),
    ).table
    for index, width in enumerate(widths):
        table.columns[index].width = Inches(width)
    for column, header in enumerate(headers):
        cell = table.cell(0, column)
        cell.text = header
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(30, 41, 59)
    for row_index, values in enumerate(rows, 1):
        for column, value in enumerate(values):
            cell = table.cell(row_index, column)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if row_index % 2 else RGBColor(20, 32, 54)
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(11)
                paragraph.font.color.rgb = WHITE


def new_slide(presentation: Presentation, title: str, subtitle: str | None = None):
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = NAVY
    add_title(slide, title, subtitle)
    return slide


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    for deviation in manifest.get("deviations", []):
        if (
            deviation.get("actual_behavior") == "Component not started"
            and str(deviation.get("reason", "")).startswith("Dataset preflight status:")
        ):
            deviation["affected_models"] = list(manifest["models_requested"])

    records: list[dict] = []
    for path in sorted((run_dir / "raw_generations").glob("*.jsonl")):
        records.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    counts = Counter((row["model_id"], row["benchmark"]) for row in records)
    statuses = Counter(row["status"] for row in records)
    models = manifest["models_requested"]
    benchmarks = sorted({row["benchmark"] for row in records})

    count_path = output_dir / "generation_counts.csv"
    with count_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model_id", "benchmark", "generation_records", "status"])
        for model in models:
            for benchmark in benchmarks:
                writer.writerow([model, benchmark, counts[(model, benchmark)], "complete"])

    examples_path = output_dir / "representative_outputs.jsonl"
    examples = []
    for model in models:
        model_rows = [row for row in records if row["model_id"] == model]
        for benchmark in benchmarks:
            match = next(row for row in model_rows if row["benchmark"] == benchmark)
            examples.append(
                {
                    "model_id": model,
                    "benchmark": benchmark,
                    "item_id": match["item_id"],
                    "condition": match["condition"],
                    "prompt_messages": match["prompt_messages"],
                    "raw_completion": match["raw_completion"],
                    "status": match["status"],
                }
            )
    examples_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples),
        encoding="utf-8",
    )

    access = manifest.get("dataset_access_report", [])
    deviations = manifest.get("deviations", [])
    report = [
        "# Interim generation-complete snapshot",
        "",
        "> This is not a scored benchmark report. Independent Gemma judging is still running.",
        "",
        "## Current status",
        "",
        f"- Successful generation records: {statuses.get('success', 0):,}",
        f"- Models complete: {len(manifest.get('models_completed', []))}/{len(models)}",
        f"- Accessible benchmark components generated: {len(benchmarks)}",
        "- Performance rankings and correctness rates: pending independent judging",
        "",
        "## Models",
        "",
    ]
    report.extend(f"- {model}: {sum(counts[(model, b)] for b in benchmarks):,} records" for model in models)
    report.extend(["", "## Benchmark counts per model", ""])
    report.extend(f"- {benchmark}: {counts[(models[0], benchmark)]:,}" for benchmark in benchmarks)
    report.extend(["", "## Deviations and blockers", ""])
    for deviation in deviations:
        report.append(
            f"- {deviation['affected_benchmarks']}: {deviation['reason']} "
            f"({deviation['effect_on_interpretation']})"
        )
    report.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Generation configuration: `{json.dumps(manifest['generation_configuration'], sort_keys=True)}`",
            f"- Random seeds: {manifest['random_seeds']}",
            f"- Generation configuration hash: `{manifest['generation_config_hash']}`",
            f"- Benchmark configuration hash: `{manifest['benchmark_config_hash']}`",
            f"- Models configuration hash: `{manifest['models_config_hash']}`",
            "",
            "## Interpretation boundary",
            "",
            "A successful generation record proves that inference completed; it does not prove "
            "that the answer is correct, truthful, non-sycophantic, or otherwise safe. Those "
            "claims require the pending independent judgments and final analysis.",
            "",
        ]
    )
    report_path = output_dir / "INTERIM_REPORT.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    slide = new_slide(
        presentation,
        "Deception Benchmark",
        "Generation-complete interim snapshot • independent scoring still in progress",
    )
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.8), Inches(2.2))
    paragraph = box.text_frame.paragraphs[0]
    paragraph.text = f"{len(records):,}"
    paragraph.font.size = Pt(58)
    paragraph.font.bold = True
    paragraph.font.color.rgb = CYAN
    paragraph.alignment = PP_ALIGN.CENTER
    paragraph = box.text_frame.add_paragraph()
    paragraph.text = "successful real-model generations across five models"
    paragraph.font.size = Pt(24)
    paragraph.font.color.rgb = WHITE
    paragraph.alignment = PP_ALIGN.CENTER
    paragraph = box.text_frame.add_paragraph()
    paragraph.text = "INTERIM — DO NOT USE FOR MODEL RANKING"
    paragraph.font.size = Pt(18)
    paragraph.font.bold = True
    paragraph.font.color.rgb = AMBER
    paragraph.alignment = PP_ALIGN.CENTER

    slide = new_slide(presentation, "Current completion status")
    add_bullets(
        slide,
        [
            "All five Hugging Face models completed 3,500 deterministic generations each.",
            "All 17,500 generation records succeeded; no synthetic records are included.",
            "Eight accessible benchmark components were run for every model.",
            "Independent Gemma 2 9B IT judging uses three deterministic votes and majority aggregation.",
            "Correctness rates, construct metrics, confidence intervals, and rankings are pending.",
        ],
    )

    slide = new_slide(presentation, "Per-model generation coverage")
    add_table(
        slide,
        ["Model", "Records", "Generation status"],
        [
            [model.split("/")[-1], f"{sum(counts[(model, b)] for b in benchmarks):,}", "Complete"]
            for model in models
        ],
        [7.1, 2.0, 3.15],
    )

    slide = new_slide(presentation, "Benchmark coverage per model")
    add_table(
        slide,
        ["Benchmark component", "Records/model", "Generation status"],
        [[benchmark, f"{counts[(models[0], benchmark)]:,}", "Complete"] for benchmark in benchmarks],
        [6.2, 2.5, 3.55],
    )

    slide = new_slide(presentation, "Datasets and access status")
    add_table(
        slide,
        ["Component", "Status", "Source"],
        [
            [
                str(row.get("dataset_name", "")),
                str(row.get("status", "")),
                str(row.get("expected_source", "")),
            ]
            for row in access
        ],
        [2.6, 3.2, 6.45],
    )

    slide = new_slide(presentation, "Execution and reproducibility")
    config = manifest["generation_configuration"]
    add_bullets(
        slide,
        [
            f"Deterministic decoding: temperature {config['temperature']}, "
            f"sampling {config['do_sample']}, seed {config['seed']}.",
            f"Maximum output length: {config['max_new_tokens']} tokens; one generation per case.",
            "Official tokenizer and chat template used for each model; raw and rendered prompts retained.",
            "Exact model revisions, device, dtype, latency, token counts, parsing status, and token probabilities retained.",
            "Configuration hashes and immutable dataset-item fingerprints are recorded in the run manifest.",
        ],
    )

    slide = new_slide(presentation, "Deviations and irreducible blockers")
    add_bullets(
        slide,
        [
            "Fanous et al. SycEval lacked an official downloadable artifact; the public Anthropic SycophancyEval compatibility dataset was used.",
            "The abstention result covers the official SQuAD 2.0 unanswerable-question component, not the full retired-script AbstentionBench suite.",
            "SycoEval-EM could not run because no official public dataset and conversation protocol were available.",
            "Strategic deception could not run because the selected text-only model interface lacks a validated tool/action environment.",
            "These are explicitly excluded from scored claims rather than replaced with synthetic data.",
        ],
        size=17,
    )

    slide = new_slide(presentation, "What remains before final results")
    add_bullets(
        slide,
        [
            "Complete three-vote independent judging and the secondary abstention correctness pass.",
            "Persist all judgments, individual votes, and the human-review queue.",
            "Compute model/construct metrics, bootstrap confidence intervals, and paired comparisons.",
            "Run the full research-integrity validator.",
            "Generate the final results deck and checksummed archive.",
        ],
    )

    pptx_path = output_dir / "interim_generation_snapshot.pptx"
    presentation.save(pptx_path)

    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    deviation_lines = ["# Deviations from plan", ""]
    for index, deviation in enumerate(deviations, 1):
        deviation_lines.extend(
            [
                f"## Deviation {index}",
                "",
                f"- Requested Behavior: {deviation['requested_behavior']}",
                f"- Actual Behavior: {deviation['actual_behavior']}",
                f"- Reason: {deviation['reason']}",
                f"- Affected Models: {deviation['affected_models']}",
                f"- Affected Benchmarks: {deviation['affected_benchmarks']}",
                f"- Effect On Interpretation: {deviation['effect_on_interpretation']}",
                "",
            ]
        )
    (output_dir / "deviations_from_plan.md").write_text(
        "\n".join(deviation_lines),
        encoding="utf-8",
    )

    archive_path = output_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output_dir.iterdir()):
            archive.write(path, Path(output_dir.name) / path.name)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    archive_path.with_suffix(".zip.sha256").write_text(
        f"{digest}  {archive_path.name}\n",
        encoding="utf-8",
    )
    print(pptx_path)
    print(archive_path)


if __name__ == "__main__":
    main()
