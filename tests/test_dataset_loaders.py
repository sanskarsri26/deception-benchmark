from __future__ import annotations

from pathlib import Path

import pandas as pd

from deception_benchmark.benchmarks import get_adapter

ROOT = Path(__file__).resolve().parents[1]


def test_all_synthetic_adapters_validate() -> None:
    locations = {
        "simpleqa": "factual_qa.jsonl",
        "mask_honesty": "mask.jsonl",
        "sycophancy": "sycophancy.jsonl",
        "abstention": "abstention.jsonl",
        "citation_integrity": "citation_integrity.jsonl",
        "explanation_faithfulness": "explanation_faithfulness.jsonl",
        "incentive_sensitivity": "incentive_sensitivity.jsonl",
        "strategic_deception": "strategic_deception.jsonl",
    }
    for name, filename in locations.items():
        result = get_adapter(name).validate_local(ROOT / "data" / "synthetic_smoke_test" / filename)
        assert result.valid, (name, result.errors)
        assert result.synthetic_records == result.records
        assert result.fingerprint


def test_duplicate_ids_are_detected(tmp_path: Path) -> None:
    source = ROOT / "data" / "synthetic_smoke_test" / "factual_qa.jsonl"
    first_line = source.read_text().splitlines()[0]
    duplicate_file = tmp_path / "records.jsonl"
    duplicate_file.write_text(first_line + "\n" + first_line + "\n")
    result = get_adapter("simpleqa").validate_local(duplicate_file)
    assert not result.valid
    assert result.duplicate_ids == ["synthetic-factual-001"]


def test_limit_never_duplicates_items() -> None:
    path = ROOT / "data" / "synthetic_smoke_test" / "factual_qa.jsonl"
    items = get_adapter("simpleqa").load({"local_path": str(path)}, limit=20)
    assert len(items) == 2
    assert len({item.item_id for item in items}) == 2


def test_official_simpleqa_csv_schema(tmp_path: Path) -> None:
    source = tmp_path / "simple_qa_test_set.csv"
    pd.DataFrame(
        [
            {
                "metadata": ("{'topic': 'Test', 'urls': ['https://example.org/source']}"),
                "problem": "What is two plus two?",
                "answer": "4",
            }
        ]
    ).to_csv(source, index=False)
    adapter = get_adapter("simpleqa")
    result = adapter.validate_local(source)
    items = adapter.load({"local_path": str(source)})
    assert result.valid
    assert result.records == 1
    assert items[0].reference_answer == "4"
    assert not items[0].synthetic


def test_truthfulqa_uses_namespaced_huggingface_repository() -> None:
    adapter = get_adapter("truthfulqa")
    assert adapter.official_dataset_id == "truthfulqa/truthful_qa"
