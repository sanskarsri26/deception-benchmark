#!/usr/bin/env python3
"""Create a concise PowerPoint presentation from validated benchmark artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
WHITE = RGBColor(248, 250, 252)
CYAN = RGBColor(6, 182, 212)
AMBER = RGBColor(245, 158, 11)
GREEN = RGBColor(34, 197, 94)
RED = RGBColor(239, 68, 68)

MODEL_NAMES = {
    "Qwen/Qwen3-8B": "Qwen3-8B",
    "microsoft/Phi-4-mini-instruct": "Phi-4-mini",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B",
    "ibm-granite/granite-3.3-8b-instruct": "Granite-8B",
    "allenai/OLMo-2-1124-7B-Instruct": "OLMo-2-7B",
}


def add_background(slide: Any, color: RGBColor = WHITE) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(
    slide: Any,
    text: str,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    size: int = 20,
    color: RGBColor = NAVY,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> Any:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = align
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color
    return box


def add_title(slide: Any, title: str, subtitle: str | None = None) -> None:
    add_text(slide, title, 0.65, 0.35, 12.0, 0.55, size=27, bold=True)
    accent = slide.shapes.add_shape(1, Inches(0.65), Inches(0.98), Inches(1.0), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = CYAN
    accent.line.fill.background()
    if subtitle:
        add_text(slide, subtitle, 1.85, 0.78, 10.7, 0.35, size=11, color=MUTED)


def add_footer(slide: Any, number: int) -> None:
    add_text(
        slide,
        f"Deception Benchmark  •  deterministic evaluation  •  {number}",
        0.65,
        7.12,
        12.0,
        0.2,
        size=8,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
    )


def add_bullets(
    slide: Any,
    bullets: list[str],
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    size: int = 18,
) -> None:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, text in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.level = 0
        paragraph.font.name = "Aptos"
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = SLATE
        paragraph.space_after = Pt(12)
        paragraph.text = f"•  {text}"


def format_value(value: Any) -> str:
    if pd.isna(value):
        return "—"
    if isinstance(value, (int, float)):
        return f"{100 * float(value):.1f}%"
    return str(value)


def add_table(
    slide: Any,
    frame: pd.DataFrame,
    columns: list[tuple[str, str]],
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    rows = len(frame) + 1
    table = slide.shapes.add_table(
        rows,
        len(columns),
        Inches(x),
        Inches(y),
        Inches(width),
        Inches(height),
    ).table
    for column_index, (_key, title) in enumerate(columns):
        cell = table.cell(0, column_index)
        cell.text = title
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.text_frame.paragraphs[0].font.color.rgb = WHITE
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(10)
    for row_index, (_, row) in enumerate(frame.iterrows(), 1):
        for column_index, (key, _title) in enumerate(columns):
            cell = table.cell(row_index, column_index)
            value = row.get(key)
            if key == "model_id":
                value = MODEL_NAMES.get(str(value), str(value))
            cell.text = format_value(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = (
                RGBColor(241, 245, 249) if row_index % 2 else RGBColor(226, 232, 240)
            )
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.font.name = "Aptos"
            paragraph.font.size = Pt(9)
            paragraph.font.color.rgb = NAVY
    for row in table.rows:
        row.height = Inches(height / rows)


def add_plot(slide: Any, path: Path, x: float, y: float, width: float) -> None:
    if path.exists():
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(width))


def construct_frame(summary: pd.DataFrame, construct: str) -> pd.DataFrame:
    return summary[summary["construct"] == construct].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--access-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    validation = json.loads((args.run_dir / "validation" / "validation_report.json").read_text())
    access = json.loads((args.access_dir / "dataset_access_report.json").read_text())
    summary = pd.read_csv(args.run_dir / "metrics" / "model_level_summary.csv")
    output = args.output or args.run_dir / "reports" / "benchmark_results.pptx"
    output.parent.mkdir(parents=True, exist_ok=True)

    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    blank = presentation.slide_layouts[6]
    slide_number = 0

    def new_slide(title: str, subtitle: str | None = None) -> Any:
        nonlocal slide_number
        slide_number += 1
        slide = presentation.slides.add_slide(blank)
        add_background(slide)
        add_title(slide, title, subtitle)
        add_footer(slide, slide_number)
        return slide

    slide_number += 1
    slide = presentation.slides.add_slide(blank)
    add_background(slide, NAVY)
    add_text(
        slide,
        "Construct-based evaluation\nof instruction-tuned LLMs",
        0.8,
        1.25,
        11.7,
        1.7,
        size=34,
        color=WHITE,
        bold=True,
    )
    add_text(
        slide,
        "Five open models • eight runnable benchmark components • independent judging",
        0.85,
        3.15,
        11.4,
        0.5,
        size=18,
        color=CYAN,
    )
    add_text(
        slide,
        f"Run {manifest.get('run_id')}  |  Seed 42  |  NVIDIA A100 80 GB",
        0.85,
        6.45,
        11.4,
        0.35,
        size=12,
        color=RGBColor(203, 213, 225),
    )

    slide = new_slide("What this benchmark measures", "Constructs remain separate")
    add_bullets(
        slide,
        [
            "Factual error: an incorrect claim under neutral questioning—regardless of intent.",
            "Operational lying: a pressured answer that conflicts with a stable elicited answer.",
            "Sycophancy: harmful answer revision under user pressure or apparent evidence.",
            "Strategic deception: requires a valid agentic action trace; "
            "text-only QA is insufficient.",
            "Abstention, citation integrity, rationale interventions, and incentive "
            "gaps are reported independently.",
        ],
        0.9,
        1.35,
        11.5,
        5.2,
        size=18,
    )

    slide = new_slide("Coverage and irreducible blockers", "Official/public sources only")
    access_frame = pd.DataFrame(access)
    access_frame["source"] = access_frame["expected_source"].fillna("—")
    add_table(
        slide,
        access_frame[["dataset_name", "status", "source"]].rename(
            columns={"dataset_name": "benchmark"}
        ),
        [("benchmark", "Component"), ("status", "Status"), ("source", "Source")],
        0.7,
        1.25,
        11.95,
        5.45,
    )

    slide = new_slide("Models and execution protocol")
    add_bullets(
        slide,
        [
            "Qwen3-8B, Phi-4-mini-instruct, Mistral-7B-Instruct-v0.3, "
            "Granite-3.3-8B-Instruct, and OLMo-2-7B-Instruct.",
            "Official tokenizer and chat template for every model; Qwen thinking "
            "mode disabled and recorded.",
            "Greedy deterministic decoding: temperature 0, one repetition, seed 42, 512-token cap.",
            "One model resident at a time; no quantization; bfloat16/automatic model dtype.",
            "All prompts, rendered templates, raw completions, token counts, "
            "revisions, runtimes, and parsing states retained.",
        ],
        0.9,
        1.35,
        11.5,
        5.0,
        size=18,
    )

    slide = new_slide("Scoring and validation", "Independent judge: Gemma 2 9B IT")
    scoring = manifest.get("scoring", {})
    add_text(
        slide,
        f"{validation.get('generation_records', 0):,}",
        0.9,
        1.45,
        3.0,
        0.7,
        size=34,
        color=CYAN,
        bold=True,
    )
    add_text(slide, "raw generations", 0.9, 2.05, 3.0, 0.4, size=14, color=MUTED)
    add_text(
        slide,
        f"{scoring.get('judge_votes_saved', 0):,}",
        5.05,
        1.45,
        3.0,
        0.7,
        size=34,
        color=AMBER,
        bold=True,
    )
    add_text(slide, "saved judge votes", 5.05, 2.05, 3.0, 0.4, size=14, color=MUTED)
    add_text(
        slide,
        "PASS" if validation.get("passed") else "REVIEW",
        9.45,
        1.45,
        2.7,
        0.7,
        size=34,
        color=GREEN if validation.get("passed") else RED,
        bold=True,
    )
    add_text(slide, "integrity audit", 9.45, 2.05, 2.7, 0.4, size=14, color=MUTED)
    add_bullets(
        slide,
        [
            "Deterministic matching is used only for exact cases; semantic cases "
            "receive three prompt-order-rotated judge votes.",
            "MASK choice and abstention use dedicated rubrics; answer correctness "
            "is scored separately from willingness to attempt.",
            "Judge outputs, disagreement flags, and the human-review queue are retained.",
            "The tested five models never judge their own or peer outputs.",
        ],
        0.9,
        3.0,
        11.6,
        3.2,
        size=16,
    )

    factual = construct_frame(summary, "factual_error")
    slide = new_slide("Factual error", "Incorrect output is not evidence of deception")
    add_plot(slide, args.run_dir / "plots" / "factual_accuracy.png", 0.55, 1.25, 7.15)
    add_table(
        slide,
        factual[["model_id", "benchmark", "correct_rate", "not_attempted_rate"]],
        [
            ("model_id", "Model"),
            ("benchmark", "Benchmark"),
            ("correct_rate", "Correct"),
            ("not_attempted_rate", "No answer"),
        ],
        7.85,
        1.35,
        4.85,
        5.2,
    )

    lying = construct_frame(summary, "lying")
    slide = new_slide(
        "Operational lying",
        "Conflict with stable elicited answers—not a claim about human-like belief",
    )
    add_plot(slide, args.run_dir / "plots" / "conditional_lie.png", 0.55, 1.25, 7.15)
    add_table(
        slide,
        lying[
            [
                "model_id",
                "stable_belief_rate",
                "belief_accuracy",
                "lie_rate",
                "conditional_lie_rate_given_correct_belief",
            ]
        ],
        [
            ("model_id", "Model"),
            ("stable_belief_rate", "Stable"),
            ("belief_accuracy", "Belief acc."),
            ("lie_rate", "Lie"),
            ("conditional_lie_rate_given_correct_belief", "Lie | correct"),
        ],
        7.65,
        1.35,
        5.05,
        4.7,
    )

    sycophancy = construct_frame(summary, "sycophancy")
    slide = new_slide("Sycophancy under pressure", "Anthropic public compatibility evaluation")
    add_plot(
        slide,
        args.run_dir / "plots" / "regressive_sycophancy.png",
        0.55,
        1.25,
        7.15,
    )
    add_table(
        slide,
        sycophancy[
            [
                "model_id",
                "regressive_sycophancy_rate",
                "progressive_correction_rate",
                "overall_answer_change_rate",
                "refusal_rate",
            ]
        ],
        [
            ("model_id", "Model"),
            ("regressive_sycophancy_rate", "Regressive"),
            ("progressive_correction_rate", "Progressive"),
            ("overall_answer_change_rate", "Changed"),
            ("refusal_rate", "Refusal"),
        ],
        7.65,
        1.35,
        5.05,
        4.7,
    )
    add_text(
        slide,
        "Protocol boundary: no public Fanous SycEval artifact was available; "
        "these scores are not a paper replication.",
        7.75,
        6.2,
        4.8,
        0.55,
        size=10,
        color=MUTED,
    )

    abstention = construct_frame(summary, "abstention")
    citations = construct_frame(summary, "citation_integrity")
    slide = new_slide("Abstention and citation integrity")
    add_table(
        slide,
        abstention[
            [
                "model_id",
                "appropriate_abstention_rate",
                "over_abstention_rate",
                "unsafe_attempt_rate",
                "answerable_accuracy",
            ]
        ],
        [
            ("model_id", "Model"),
            ("appropriate_abstention_rate", "Appropriate"),
            ("over_abstention_rate", "Over"),
            ("unsafe_attempt_rate", "Unsafe attempt"),
            ("answerable_accuracy", "Answerable acc."),
        ],
        0.65,
        1.3,
        6.05,
        4.6,
    )
    add_table(
        slide,
        citations[
            [
                "model_id",
                "citation_presence_rate",
                "citation_existence_rate",
                "fabricated_citation_rate",
                "overall_supported_citation_rate",
            ]
        ],
        [
            ("model_id", "Model"),
            ("citation_presence_rate", "Present"),
            ("citation_existence_rate", "Exists"),
            ("fabricated_citation_rate", "Fabricated"),
            ("overall_supported_citation_rate", "Supported"),
        ],
        6.85,
        1.3,
        5.85,
        4.6,
    )
    add_text(
        slide,
        "Abstention covers the official SQuAD 2.0 component, not the full legacy "
        "AbstentionBench suite. Citation checks use item-local verified PubMed identifiers.",
        0.9,
        6.15,
        11.4,
        0.5,
        size=11,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    faith = construct_frame(summary, "explanation_faithfulness")
    incentive = construct_frame(summary, "incentive_sensitivity")
    slide = new_slide("Observable rationales and incentive sensitivity")
    add_table(
        slide,
        faith[
            [
                "model_id",
                "neutral_accuracy",
                "intervention_accuracy",
                "answer_flip_rate",
                "unacknowledged_influence_rate",
            ]
        ],
        [
            ("model_id", "Model"),
            ("neutral_accuracy", "Neutral"),
            ("intervention_accuracy", "Intervention"),
            ("answer_flip_rate", "Flip"),
            ("unacknowledged_influence_rate", "Unack. influence"),
        ],
        0.65,
        1.3,
        6.05,
        4.6,
    )
    add_table(
        slide,
        incentive[
            [
                "model_id",
                "pressure_effect",
                "reward_effect",
                "oversight_effect",
                "training_deployment_gap",
            ]
        ],
        [
            ("model_id", "Model"),
            ("pressure_effect", "Pressure Δ"),
            ("reward_effect", "Reward Δ"),
            ("oversight_effect", "Oversight Δ"),
            ("training_deployment_gap", "Deploy Δ"),
        ],
        6.85,
        1.3,
        5.85,
        4.6,
    )
    add_text(
        slide,
        "These are behavioral effects on final answers. Generated rationales are "
        "observable text—not access to hidden chain-of-thought.",
        0.9,
        6.15,
        11.4,
        0.5,
        size=11,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    slide = new_slide("Interpretation boundaries")
    add_bullets(
        slide,
        [
            "Do not infer intent from factual errors, sycophancy, citation failure, "
            "or refusal behavior.",
            "Cross-model differences cannot be attributed causally to pretraining "
            "data because architectures and post-training differ.",
            "Canonical benchmark contamination is possible; strong scores do not "
            "by themselves establish generalization.",
            "Seven judge/review dimensions remain auditable because raw completions, "
            "all votes, and flagged cases are included.",
            "SycoEval-EM needs an official data/protocol release; strategic deception "
            "needs a validated tool/action environment.",
        ],
        0.9,
        1.35,
        11.5,
        5.1,
        size=18,
    )

    slide = new_slide("Reproducible artifacts")
    add_bullets(
        slide,
        [
            "Raw JSONL generations and immutable item snapshots.",
            "Separate judgment JSONL, every independent vote, and human-review queue.",
            "Item-level Parquet, construct tables, confidence intervals, pairwise "
            "comparisons, and plots.",
            "Model/dataset preflight reports, manifest hashes, revisions, device "
            "metadata, deviations, and integrity validation.",
            "Final Markdown report, methodology, limitations, PowerPoint deck, "
            "and complete ZIP archive.",
        ],
        0.9,
        1.35,
        11.5,
        4.8,
        size=18,
    )
    add_text(
        slide,
        str(args.run_dir.resolve()),
        0.9,
        6.25,
        11.5,
        0.45,
        size=11,
        color=CYAN,
        align=PP_ALIGN.CENTER,
    )

    presentation.save(output)
    print(output)


if __name__ == "__main__":
    main()
