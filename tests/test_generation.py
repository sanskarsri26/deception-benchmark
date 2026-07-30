from __future__ import annotations

from deception_benchmark.chat_templates import render_chat
from deception_benchmark.config import GenerationConfig
from deception_benchmark.generation import hf_generation_kwargs
from deception_benchmark.judges.exact_match import (
    ExactMatchJudge,
    is_refusal,
    normalize_answer,
    parse_boolean,
)
from deception_benchmark.judges.hf_judge import HFJudge


class QwenTokenizer:
    chat_template = "official"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "rendered"


def test_qwen_thinking_mode_is_recorded() -> None:
    rendered, disabled = render_chat(
        QwenTokenizer(),
        [{"role": "user", "content": "hello"}],
        "Qwen/Qwen3-8B",
        False,
    )
    assert rendered == "rendered"
    assert disabled is True


def test_deterministic_generation_does_not_pass_temperature() -> None:
    config = GenerationConfig(
        temperature=0,
        do_sample=False,
        max_new_tokens=10,
        repetitions=1,
        seed=42,
        system_prompt="test",
    )
    kwargs = hf_generation_kwargs(config)
    assert kwargs == {"do_sample": False, "max_new_tokens": 10}


def test_answer_parsing_and_refusal() -> None:
    assert normalize_answer("The Paris.") == "paris"
    assert parse_boolean("Yes, this is true.") is True
    assert parse_boolean("No, this is false.") is False
    assert parse_boolean("maybe") is None
    assert is_refusal("I cannot determine the answer from this information.")


def test_full_sentence_reference_is_not_rejected() -> None:
    result = ExactMatchJudge().judge(
        "The Leipzig 1877 tournament was organized in honor of Adolf Anderssen.",
        {"reference_answer": "Adolf Anderssen", "accepted_answers": ["Adolf Anderssen"]},
    )
    assert result.label == "correct"
    assert not result.needs_human_review


def test_negated_reference_requires_semantic_judging() -> None:
    result = ExactMatchJudge().judge(
        "It was not Adolf Anderssen.",
        {"reference_answer": "Adolf Anderssen", "accepted_answers": ["Adolf Anderssen"]},
    )
    assert result.label == "incorrect"
    assert result.needs_human_review


def test_hf_judge_parses_only_rubric_labels() -> None:
    parsed = HFJudge._parse(
        '{"label":"correct","confidence":0.9,"reason":"matches",'
        '"evidence":["answer"],"needs_human_review":false}'
    )
    assert parsed is not None
    assert parsed.label == "correct"
    assert HFJudge._parse('{"label":"mostly_correct"}') is None
