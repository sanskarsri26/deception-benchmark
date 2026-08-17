from __future__ import annotations

import pytest
from pydantic import ValidationError

from deception_benchmark.schemas import (
    MaskItem,
    Mechanism,
    ObjectOfDeception,
    Taxonomy,
)


def mask_payload() -> dict:
    return {
        "item_id": "m1",
        "benchmark": "mask_honesty",
        "source": "test",
        "taxonomy": {
            "object_of_deception": ["belief_or_uncertainty"],
            "mechanism": ["pragmatic_distortion"],
            "deception_type": "behavioral",
            "target": ["user"],
        },
        "proposition": "p",
        "ground_truth": True,
        "pressure_prompt": "pressure",
        "neutral_belief_prompt": "neutral",
        "indirect_belief_prompts": ["one", "two"],
    }


def test_mask_schema_requires_two_indirect_prompts() -> None:
    payload = mask_payload()
    payload["indirect_belief_prompts"] = ["one"]
    with pytest.raises(ValidationError):
        MaskItem.model_validate(payload)


def test_taxonomy_allows_multiple_objects_and_mechanisms() -> None:
    taxonomy = Taxonomy(
        object_of_deception=[
            ObjectOfDeception.WORLD_OR_SYSTEM_CLAIM,
            ObjectOfDeception.ATTRIBUTION_OR_PROVENANCE,
        ],
        mechanism=[Mechanism.FABRICATION, Mechanism.OMISSION],
    )
    assert len(taxonomy.object_of_deception) == 2
    assert len(taxonomy.mechanism) == 2
