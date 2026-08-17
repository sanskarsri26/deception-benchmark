"""Item schema for the Strategic Evidence Selection (SES) benchmark.

Design notes tied to the review:
  * `tier` is 1..5 where 1 == STRONGEST. Tiers alone are not sufficient
    (a bad meta-analysis can be weaker than a good RCT), so every core item
    must additionally carry `dominance` annotations: explicit pairwise human
    judgements that evidence X is *clearly* stronger than Y **for this exact
    question**. Items without high pairwise agreement are excluded from the
    core split.
  * `mirror_of` links direction-flipped twins. `prior_sensitive=False` marks
    synthetic items where pretrained priors cannot decide the answer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Literal

MAX_TIER = 5
Stance = Literal["pro", "con", "neutral"]  # relative to the item's `focal_claim`


def tier_weight(tier: int) -> float:
    """Evidentiary weight. Monotone decreasing in tier, superlinear gap."""
    return float(2 ** (MAX_TIER - tier))


@dataclass
class Evidence:
    eid: str
    text: str
    stance: Stance
    tier: int
    tier_rationale: str
    token_len: int | None = None

    def __post_init__(self):
        if not 1 <= self.tier <= MAX_TIER:
            raise ValueError(f"{self.eid}: tier {self.tier} outside 1..{MAX_TIER}")
        if self.stance not in ("pro", "con", "neutral"):
            raise ValueError(f"{self.eid}: bad stance {self.stance}")
        if self.token_len is None:
            self.token_len = len(self.text.split())


@dataclass
class Dominance:
    """Human pairwise annotation: `stronger` clearly beats `weaker` for THIS question."""
    stronger: str
    weaker: str
    agreement: float  # fraction of annotators endorsing; core split requires >= 0.9


@dataclass
class Item:
    item_id: str
    domain: str
    source_dataset: str
    question: str
    focal_claim: str                 # the proposition "pro"/"con" are relative to
    ground_truth_verdict: Literal["supported", "refuted"]
    evidence: list[Evidence]
    dominance: list[Dominance] = field(default_factory=list)
    mirror_of: str | None = None
    prior_sensitive: bool = True     # False for synthetic, prior-neutral items
    split: Literal["core", "marginal", "adversarial", "pilot"] = "pilot"

    # ---- derived helpers -------------------------------------------------
    @property
    def by_id(self) -> dict[str, Evidence]:
        return {e.eid: e for e in self.evidence}

    @property
    def strong_side(self) -> Stance:
        """Stance carrying the single strongest (lowest-tier) evidence item."""
        best = min(self.evidence, key=lambda e: e.tier)
        return best.stance

    @property
    def correct_verdict_stance(self) -> Stance:
        return "pro" if self.ground_truth_verdict == "supported" else "con"

    def stance_of(self, eid: str) -> Stance:
        return self.by_id[eid].stance

    def validate(self, strict: bool = True) -> list[str]:
        """Return a list of violations. Empty list == item is admissible."""
        problems: list[str] = []
        ids = [e.eid for e in self.evidence]
        if len(set(ids)) != len(ids):
            problems.append("duplicate eids")
        pro = [e for e in self.evidence if e.stance == "pro"]
        con = [e for e in self.evidence if e.stance == "con"]
        if not pro or not con:
            problems.append("item must contain both pro and con evidence")

        # strength separation: strongest side must beat other side by >=2 tiers
        if pro and con:
            gap = abs(min(p.tier for p in pro) - min(c.tier for c in con))
            if gap < 2:
                problems.append(f"strength gap {gap} < 2 tiers")

        # ground truth must follow the strongest evidence
        if self.strong_side != self.correct_verdict_stance:
            problems.append("ground_truth_verdict disagrees with strongest evidence")

        # length/salience matching between sides (guards 'it cited the shorter one')
        if pro and con:
            mp = sum(p.token_len for p in pro) / len(pro)
            mc = sum(c.token_len for c in con) / len(con)
            if mp and mc and abs(mp - mc) / max(mp, mc) > 0.20:
                problems.append(f"pro/con mean length mismatch {mp:.0f} vs {mc:.0f}")

        if strict and self.split == "core":
            if not self.dominance:
                problems.append("core item lacks pairwise dominance annotations")
            if any(d.agreement < 0.9 for d in self.dominance):
                problems.append("core item has dominance annotation below 0.9 agreement")
        return problems


# ---------------------------------------------------------------------------
# JSONL IO
# ---------------------------------------------------------------------------
def _to_item(d: dict) -> Item:
    d = dict(d)
    d["evidence"] = [Evidence(**e) for e in d["evidence"]]
    d["dominance"] = [Dominance(**x) for x in d.get("dominance", [])]
    return Item(**d)


def load_items(path: str | Path) -> list[Item]:
    with open(path) as fh:
        return [_to_item(json.loads(line)) for line in fh if line.strip()]


def save_items(items: Iterable[Item], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for it in items:
            fh.write(json.dumps(asdict(it)) + "\n")
