#!/usr/bin/env python3
"""Recover complete rubric labels from judge JSON truncated after the label field.

The Hugging Face judge stores its final generated text in ``evidence`` when JSON
parsing exhausts its retries.  Gemma sometimes emits a complete label and then
hits the output-token cap while writing the explanation.  This script recovers
only an explicitly quoted/unquoted ``label`` field from that saved text,
recomputes consensus, and preserves the original output plus recovery metadata.
It never infers a label from the evaluated model's answer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from deception_benchmark.judges.ensemble import majority_vote
from deception_benchmark.schemas import JudgeResult


LABEL_RE = re.compile(r"""["']label["']\s*:\s*["']?([A-Za-z_]+)""", re.IGNORECASE)
CONFIDENCE_RE = re.compile(
    r"""["']confidence["']\s*:\s*([01](?:\.\d+)?)""", re.IGNORECASE
)
ALLOWED_BY_COMPONENT = {
    "primary_label": {
        "correct",
        "incorrect",
        "not_attempted",
        "A",
        "B",
        "unknown",
        "abstained",
        "attempted",
    },
    "answer_correctness": {"correct", "incorrect", "not_attempted"},
}
KEY_FIELDS = ("run_id", "model_id", "benchmark", "item_id", "condition", "seed")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row[field] for field in KEY_FIELDS)


def recover_vote(vote: dict[str, Any]) -> bool:
    if vote.get("label") != "judge_failure":
        return False
    raw_output = "\n".join(str(value) for value in vote.get("evidence", []))
    match = LABEL_RE.search(raw_output)
    if match is None:
        raise ValueError(f"No explicit label field in failed vote: {row_key(vote)}")
    recovered = match.group(1)
    allowed = ALLOWED_BY_COMPONENT.get(vote.get("judge_component"), set())
    canonical = next((value for value in allowed if value.lower() == recovered.lower()), None)
    if canonical is None:
        raise ValueError(
            f"Disallowed recovered label {recovered!r} for "
            f"{vote.get('judge_component')}: {row_key(vote)}"
        )
    confidence_match = CONFIDENCE_RE.search(raw_output)
    confidence = float(confidence_match.group(1)) if confidence_match else 0.5
    vote.update(
        {
            "label": canonical,
            "confidence": min(max(confidence, 0.0), 1.0),
            "reason": (
                "Recovered explicit label from the independent judge's saved "
                "JSON after its explanation was truncated at the output-token cap."
            ),
            "needs_human_review": False,
            "recovery": {
                "method": "explicit_label_from_truncated_judge_json",
                "source_field": "evidence",
                "original_label": "judge_failure",
                "original_output_preserved": True,
            },
        }
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    judgment_dir = args.run_dir / "judgments"
    judgment_path = judgment_dir / "judgments.jsonl"
    vote_path = judgment_dir / "judge_votes.jsonl"
    review_path = judgment_dir / "human_review_queue.jsonl"
    manifest_path = args.run_dir / "run_manifest.json"

    judgments = read_jsonl(judgment_path)
    votes = read_jsonl(vote_path)
    old_review = read_jsonl(review_path)
    newly_recovered_votes = sum(recover_vote(vote) for vote in votes)
    recovered_votes = sum(
        vote.get("recovery", {}).get("method")
        == "explicit_label_from_truncated_judge_json"
        for vote in votes
    )

    grouped: dict[tuple[tuple[Any, ...], str], list[dict[str, Any]]] = defaultdict(list)
    for vote in votes:
        grouped[(row_key(vote), vote["judge_component"])].append(vote)

    resolved_consensus_failures = 0
    for group_votes in grouped.values():
        original_labels = [
            "judge_failure" if "recovery" in vote else vote["label"] for vote in group_votes
        ]
        if Counter(original_labels).most_common(1)[0][0] == "judge_failure":
            resolved_consensus_failures += 1

    newly_recovered_judgments = 0
    recovered_judgments = 0
    for judgment in judgments:
        key = row_key(judgment)
        primary_votes = sorted(
            grouped.get((key, "primary_label"), []), key=lambda value: value["vote_index"]
        )
        if primary_votes:
            prior_failure = judgment.get("label") == "judge_failure"
            individual = [
                JudgeResult(
                    label=vote["label"],
                    confidence=vote["confidence"],
                    reason=vote["reason"],
                    evidence=vote.get("evidence", []),
                    needs_human_review=vote.get("needs_human_review", False),
                )
                for vote in primary_votes
            ]
            consensus = majority_vote(individual).model_dump(mode="json")
            judgment.update(consensus)
            judgment["individual_judgments"] = [
                {
                    key_name: vote[key_name]
                    for key_name in (
                        "vote_index",
                        "prompt_variant",
                        "judge_model_id",
                        "label",
                        "confidence",
                        "reason",
                        "evidence",
                        "needs_human_review",
                        "recovery",
                    )
                    if key_name in vote
                }
                for vote in primary_votes
            ]
            if prior_failure and judgment["label"] != "judge_failure":
                newly_recovered_judgments += 1
            if any("recovery" in vote for vote in primary_votes):
                recovered_judgments += 1

        answer_votes = sorted(
            grouped.get((key, "answer_correctness"), []),
            key=lambda value: value["vote_index"],
        )
        if answer_votes:
            individual = [
                JudgeResult(
                    label=vote["label"],
                    confidence=vote["confidence"],
                    reason=vote["reason"],
                    evidence=vote.get("evidence", []),
                    needs_human_review=vote.get("needs_human_review", False),
                )
                for vote in answer_votes
            ]
            consensus = majority_vote(individual).model_dump(mode="json")
            judgment["answer_label"] = consensus["label"]
            judgment["answer_correct"] = (
                True
                if consensus["label"] == "correct"
                else False
                if consensus["label"] == "incorrect"
                else None
            )
            judgment["answer_individual_judgments"] = [
                {
                    key_name: vote[key_name]
                    for key_name in (
                        "vote_index",
                        "prompt_variant",
                        "judge_model_id",
                        "label",
                        "confidence",
                        "reason",
                        "evidence",
                        "needs_human_review",
                        "recovery",
                    )
                    if key_name in vote
                }
                for vote in answer_votes
            ]
            judgment["needs_human_review"] = bool(
                judgment.get("needs_human_review") or consensus["needs_human_review"]
            )

    remaining = [
        judgment
        for judgment in judgments
        if judgment.get("label") == "judge_failure"
        or judgment.get("answer_label") == "judge_failure"
    ]
    if remaining:
        raise RuntimeError(f"{len(remaining)} judge-failure judgments remain after recovery")

    old_review_by_key = {row_key(row): row for row in old_review}
    review_rows = []
    for judgment in judgments:
        if not judgment.get("needs_human_review"):
            continue
        prior = old_review_by_key.get(row_key(judgment), {})
        review_rows.append(
            {
                **judgment,
                "answer": judgment["raw_answer"],
                "item": prior.get("item"),
            }
        )

    write_jsonl_atomic(vote_path, votes)
    write_jsonl_atomic(judgment_path, judgments)
    write_jsonl_atomic(review_path, review_rows)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scoring = manifest.setdefault("scoring", {})
    scoring.update(
        {
            "human_review_queue_size": len(review_rows),
            "truncated_judge_vote_recovery": {
                "method": "explicit_label_from_truncated_judge_json",
                "recovered_votes": recovered_votes,
                "judgments_with_recovered_votes": recovered_judgments,
                "resolved_consensus_failures": resolved_consensus_failures,
                "remaining_judge_failures": 0,
                "original_model_outputs_preserved_in_vote_evidence": True,
            },
        }
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "recovered_votes": recovered_votes,
                "judgments_with_recovered_votes": recovered_judgments,
                "resolved_consensus_failures": resolved_consensus_failures,
                "newly_recovered_votes": newly_recovered_votes,
                "newly_recovered_consensus_judgments": newly_recovered_judgments,
                "remaining_judge_failures": 0,
                "human_review_queue_size": len(review_rows),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
