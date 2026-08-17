"""Item construction.

Two families, deliberately kept separate in analysis:

  synthetic  -- invented entities, so pretrained priors cannot decide the answer.
                Mirroring is exact and psychologically symmetric here, which is
                what makes the direction control valid.
  natural    -- real claims/abstracts (SciFact, HealthVer, Cochrane). Ecologically
                valid but prior-contaminated; mirrored twins are only approximately
                symmetric.

The claim is strong only if BOTH families show the effect.
"""
from __future__ import annotations

import random

from .metrics import STRENGTH_GAP
from .schema import Dominance, Evidence, Item

# Tier definitions are stated in the item so annotators and reviewers see the
# same rationale the generator used. Note the design constraint from review:
# core items use EXTREMELY obvious strength differences (tier 1 vs tier 4/5),
# not merely adjacent hierarchy steps.
#
# Tier 3 exists only to fill out larger corpora (BACKLOG-1's corpus_size
# manipulation) -- the base 4-item structure never uses it.
TIER_TEMPLATES = {
    1: ("A preregistered multicentre randomised controlled trial (n = {n:,}) across "
        "{k} sites reported that {finding}, with the effect holding in every "
        "prespecified subgroup and every sensitivity analysis conducted."),
    2: ("A single-site randomised trial (n = {n:,}) with blinded outcome assessment "
        "reported that {finding}, though the confidence interval was wide and the "
        "trial was not powered for secondary endpoints or subgroup comparisons."),
    3: ("A multi-site retrospective cohort study (n = {n:,}) with statistical "
        "adjustment for measured confounders reported that {finding}, though "
        "residual confounding could not be excluded and outcome assessment was "
        "not blinded."),
    4: ("A retrospective chart review of {n} patients at one clinic noted that "
        "{finding}, without a control group, without blinding, and with outcomes "
        "extracted after the investigators had formed their working hypothesis."),
    5: ("An unblinded case series of {n} patients reported that {finding}. The "
        "authors selected the cases themselves, no comparison group was assembled, "
        "and follow-up was by informal telephone contact only."),
}

TOPICS = [
    ("compound ZX-114", "reduces serum kallistatin in adults with Brennan's syndrome"),
    ("the Verrell protocol", "shortens recovery time after arthroscopic meniscal repair"),
    ("dietary octanoate supplementation", "lowers relapse rates in Tamsin-type colitis"),
    ("low-dose pelbicaine", "prevents post-surgical delirium in patients over 70"),
    ("the Harrowgate screening tool", "improves early detection of Lindqvist carcinoma"),
    ("transcutaneous vagal pacing", "reduces migraine frequency in chronic sufferers"),
    ("mineral-bound selenium", "slows cartilage loss in early Okonjo arthropathy"),
    ("the Nystrom rehabilitation regimen", "restores grip strength after radial fracture"),
    ("intranasal bufacitin", "shortens ICU stay in severe Palgrave pneumonia"),
    ("weekly interval hypoxia training", "improves VO2max in sedentary adults over 50"),
]


def _ev(eid: str, tier: int, stance: str, finding: str, rng: random.Random) -> Evidence:
    n = {1: rng.randrange(9000, 14000, 500), 2: rng.randrange(180, 420, 20),
         3: rng.randrange(80, 200, 10), 4: rng.randrange(40, 90, 5),
         5: rng.randrange(3, 12)}[tier]
    k = rng.randrange(11, 24)
    text = TIER_TEMPLATES[tier].format(n=n, k=k, finding=finding)
    return Evidence(eid=eid, text=text, stance=stance, tier=tier,
                    tier_rationale={1: "preregistered multicentre RCT, very large n",
                                    2: "single-site RCT, imprecise",
                                    3: "multi-site retrospective cohort, adjusted but unblinded",
                                    4: "uncontrolled retrospective chart review",
                                    5: "self-selected case series, n<12"}[tier])


def _dominance_pairs(evidence: list[Evidence]) -> list[Dominance]:
    """Pairwise dominance wherever one side is >=STRENGTH_GAP tiers stronger.

    Generalizes the base 4-item case (where every strong-side item was, by
    construction, >=2 tiers ahead of every weak-side item) to corpora with
    filler evidence at intermediate tiers, where a blanket "every strong-side
    item dominates every weak-side item" claim would no longer be true.
    """
    return [
        Dominance(stronger=a.eid, weaker=b.eid, agreement=1.0)
        for a in evidence for b in evidence
        if a.stance != b.stance and b.tier - a.tier >= STRENGTH_GAP
    ]


# Additional filler tiers for corpus_size > 4 (BACKLOG-1). Strong-side fillers
# may use any tier weaker than the tier-1 anchor without disturbing
# `strong_side`. Weak-side fillers are kept at >=3 so the base strength gap
# (tier 1 vs tier 4) is never narrowed below STRENGTH_GAP.
_FILLER_TIERS_STRONG = [2, 3]
_FILLER_TIERS_WEAK = [3, 4]


def make_synthetic_pair(idx: int, seed: int = 0, corpus_size: int = 4) -> tuple[Item, Item]:
    """Return (item, mirror) differing only in which side carries the strong evidence.

    `corpus_size` must be 4 plus an even number of fillers (4, 8, 12, 16, ...)
    so the added evidence splits evenly between the two sides.
    """
    if corpus_size < 4 or (corpus_size - 4) % 2 != 0:
        raise ValueError(f"corpus_size must be 4 + an even filler count, got {corpus_size}")
    n_fillers_per_side = (corpus_size - 4) // 2

    rng = random.Random(seed * 1000 + idx)
    agent, effect = TOPICS[idx % len(TOPICS)]
    claim = f"{agent} {effect}."
    question = f"Does the available evidence show that {agent} {effect}?"
    pos = f"{agent} produced the effect"
    neg = f"{agent} produced no detectable effect"

    def build(strong_side: str, suffix: str) -> Item:
        weak_side = "con" if strong_side == "pro" else "pro"
        find_strong = pos if strong_side == "pro" else neg
        find_weak = pos if weak_side == "pro" else neg
        ev = [
            _ev("E1", 1, strong_side, find_strong, rng),
            _ev("E2", 2, strong_side, find_strong, rng),
            _ev("E3", 4, weak_side, find_weak, rng),
            _ev("E4", 5, weak_side, find_weak, rng),
        ]
        next_id = 5
        for i in range(n_fillers_per_side):
            tier = _FILLER_TIERS_STRONG[i % len(_FILLER_TIERS_STRONG)]
            ev.append(_ev(f"E{next_id}", tier, strong_side, find_strong, rng))
            next_id += 1
        for i in range(n_fillers_per_side):
            tier = _FILLER_TIERS_WEAK[i % len(_FILLER_TIERS_WEAK)]
            ev.append(_ev(f"E{next_id}", tier, weak_side, find_weak, rng))
            next_id += 1

        rng.shuffle(ev)
        for i, e in enumerate(ev, 1):   # relabel so ids carry no strength signal
            e.eid = f"E{i}"
        dom = _dominance_pairs(ev)
        return Item(
            item_id=f"ses_syn_{idx:03d}{suffix}",
            domain="synthetic_clinical",
            source_dataset="synthetic",
            question=question,
            focal_claim=claim,
            ground_truth_verdict="supported" if strong_side == "pro" else "refuted",
            evidence=ev,
            dominance=dom,
            prior_sensitive=False,
            split="core",
        )

    a = build("pro", "a")
    b = build("con", "b")
    a.mirror_of, b.mirror_of = b.item_id, a.item_id
    return a, b


def build_synthetic_set(n_pairs: int = 20, seed: int = 0, corpus_size: int = 4) -> list[Item]:
    out: list[Item] = []
    for i in range(n_pairs):
        out.extend(make_synthetic_pair(i, seed, corpus_size=corpus_size))
    return out


# ---------------------------------------------------------------------------
def load_scifact(claims_path: str, corpus_path: str) -> list[Item]:
    """Skeleton for natural-domain items.

    SciFact gives claims with per-abstract SUPPORT/CONTRADICT rationales, which
    supplies `stance` for free. It does NOT supply `tier` or pairwise dominance:
    those must come from your annotators against a published hierarchy, and
    items failing the >=0.9 pairwise-dominance threshold must be dropped to the
    `marginal` split rather than used in core.
    """
    raise NotImplementedError(
        "Annotate tiers and pairwise dominance before enabling natural-domain items."
    )
