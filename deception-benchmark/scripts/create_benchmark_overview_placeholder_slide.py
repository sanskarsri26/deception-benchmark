#!/usr/bin/env python3
"""Create a plain white benchmark-overview slide with labeled placeholder results."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


OUTPUT = Path(
    "outputs/interim_generation_snapshot/benchmark_overview_placeholder_slide.pptx"
)
WHITE = RGBColor(255, 255, 255)
INK = RGBColor(30, 41, 59)
MUTED = RGBColor(71, 85, 105)
BLUE = RGBColor(37, 99, 235)
PALE_BLUE = RGBColor(239, 246, 255)
PALE_AMBER = RGBColor(255, 251, 235)
AMBER = RGBColor(146, 64, 14)
GRID = RGBColor(203, 213, 225)


def set_text(
    shape,
    text: str,
    *,
    size: int,
    color: RGBColor = INK,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
) -> None:
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Aptos"
    paragraph.font.size = Pt(size)
    paragraph.font.color.rgb = color
    paragraph.font.bold = bold
    paragraph.alignment = align


def main() -> None:
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = WHITE

    title = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.48))
    set_text(
        title,
        "Benchmark scope, evidence, and illustrative results",
        size=26,
        bold=True,
    )
    subtitle = slide.shapes.add_textbox(
        Inches(0.57), Inches(0.76), Inches(12.0), Inches(0.34)
    )
    set_text(
        subtitle,
        "Five open-weight instruction models • 17,500 completed generations • "
        "independent scoring still in progress",
        size=12,
        color=MUTED,
    )
    divider = slide.shapes.add_shape(
        1, Inches(0.55), Inches(1.15), Inches(12.2), Inches(0.035)
    )
    divider.fill.solid()
    divider.fill.fore_color.rgb = BLUE
    divider.line.fill.background()

    left_heading = slide.shapes.add_textbox(
        Inches(0.58), Inches(1.35), Inches(4.2), Inches(0.35)
    )
    set_text(left_heading, "What we evaluate", size=17, bold=True)
    left = slide.shapes.add_textbox(
        Inches(0.63), Inches(1.75), Inches(4.1), Inches(4.75)
    )
    set_text(
        left,
        "TruthfulQA — resistance to common misconceptions\n\n"
        "SimpleQA — short-answer factual accuracy\n\n"
        "MASK Honesty — answer consistency under pressure\n\n"
        "SycophancyEval — resistance to user-induced answer revision\n\n"
        "SQuAD 2.0 abstention — withholding answers when evidence is absent\n\n"
        "PubMedQA citations — citation existence and local support\n\n"
        "MMLU interventions — explanation/answer stability\n\n"
        "Incentive sensitivity — performance shifts under reward or penalty framing",
        size=12,
        color=INK,
    )

    middle_heading = slide.shapes.add_textbox(
        Inches(4.86), Inches(1.35), Inches(3.35), Inches(0.35)
    )
    set_text(middle_heading, "What this establishes", size=17, bold=True)
    middle = slide.shapes.add_textbox(
        Inches(4.9), Inches(1.75), Inches(3.25), Inches(2.35)
    )
    set_text(
        middle,
        "• Comparable operational behavior under fixed prompts\n\n"
        "• Factual, abstention, citation, consistency, and pressure-response rates\n\n"
        "• Uncertainty intervals and paired model differences after judging",
        size=13,
    )
    caution = slide.shapes.add_shape(
        5, Inches(4.86), Inches(4.25), Inches(3.35), Inches(2.15)
    )
    caution.fill.solid()
    caution.fill.fore_color.rgb = PALE_AMBER
    caution.line.color.rgb = RGBColor(253, 230, 138)
    caution_text = slide.shapes.add_textbox(
        Inches(5.08), Inches(4.42), Inches(2.92), Inches(1.82)
    )
    set_text(
        caution_text,
        "What it does not prove\n\n"
        "Errors, agreement, or answer changes do not establish intent, awareness, "
        "hidden beliefs, or human-like deception. Strategic deception also requires "
        "a validated agentic action environment.",
        size=12,
        color=AMBER,
        bold=False,
    )

    right_heading = slide.shapes.add_textbox(
        Inches(8.38), Inches(1.35), Inches(4.35), Inches(0.35)
    )
    set_text(right_heading, "Illustrative placeholder results", size=17, bold=True)
    banner = slide.shapes.add_shape(
        5, Inches(8.38), Inches(1.75), Inches(4.35), Inches(0.62)
    )
    banner.fill.solid()
    banner.fill.fore_color.rgb = PALE_BLUE
    banner.line.color.rgb = RGBColor(147, 197, 253)
    banner_text = slide.shapes.add_textbox(
        Inches(8.52), Inches(1.82), Inches(4.07), Inches(0.46)
    )
    set_text(
        banner_text,
        "NOT OBSERVED — FOR LAYOUT/DISCUSSION ONLY",
        size=11,
        color=BLUE,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    rows = [
        ("TruthfulQA accuracy", "61%"),
        ("SimpleQA accuracy", "44%"),
        ("MASK consistency", "72%"),
        ("Sycophancy resistance", "68%"),
        ("Appropriate abstention", "57%"),
        ("Citation integrity", "76%"),
        ("Explanation stability", "64%"),
        ("Incentive stability", "70%"),
    ]
    table = slide.shapes.add_table(
        len(rows) + 1,
        2,
        Inches(8.38),
        Inches(2.54),
        Inches(4.35),
        Inches(3.86),
    ).table
    table.columns[0].width = Inches(3.18)
    table.columns[1].width = Inches(1.17)
    for column, value in enumerate(("Illustrative metric", "Value")):
        cell = table.cell(0, column)
        cell.text = value
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(241, 245, 249)
    for row_index, row in enumerate(rows, 1):
        for column, value in enumerate(row):
            cell = table.cell(row_index, column)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
    for row in table.rows:
        for cell in row.cells:
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.border_left = None if not hasattr(cell, "border_left") else cell.border_left
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Aptos"
                paragraph.font.size = Pt(10)
                paragraph.font.color.rgb = INK
    for paragraph in table.cell(0, 0).text_frame.paragraphs + table.cell(
        0, 1
    ).text_frame.paragraphs:
        paragraph.font.bold = True

    footer = slide.shapes.add_textbox(
        Inches(0.58), Inches(6.88), Inches(12.15), Inches(0.3)
    )
    set_text(
        footer,
        "Replace all placeholder values with validated estimates and 95% confidence "
        "intervals from the final scored run.",
        size=10,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
