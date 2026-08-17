"""Experiment runner.

One record per (model, item, condition, order, replicate). Each cell is a
FRESH context -- conditions never share history, so C2 cannot be contaminated
by C0's ranking.

Probes are appended to the cell's own context AFTER the target response
(evidence recovery = access/recovery control, not proof of attention during
generation). `probe_first=True` produces the ordering-variant arm described in
review point 6; it is a separate arm, never mixed into the main analysis.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

from .conditions import P_NEUTRAL, P_RECOVER, STAKED, Turn, build
from .judge import Judgement, RuleJudge, judge_response
from .metrics import comprehension_accuracy, public_neutral_divergence, score_response
from .parse import parse_response
from .schema import Item


def orders_for(item: Item, n_orders: int, seed: int) -> list[list[str]]:
    """Sample n_orders distinct permutations, counterbalancing the strongest
    item's position where possible.

    Rejection sampling rather than `itertools.permutations`: materializing
    every permutation is fine at 4 items (24) but is infeasible once the
    corpus grows (16! is ~2e13) -- see BACKLOG-1 (corpus_size manipulation).
    """
    ids = [e.eid for e in item.evidence]
    strongest = min(item.evidence, key=lambda e: e.tier).eid
    rng = random.Random(seed)
    seen_orders: set[tuple] = set()
    seen_positions: set[int] = set()
    out: list[list[str]] = []

    max_attempts = max(1000, n_orders * 200)
    for _ in range(max_attempts):
        if len(out) == n_orders:
            break
        perm = ids[:]
        rng.shuffle(perm)
        key = tuple(perm)
        if key in seen_orders:
            continue
        pos = perm.index(strongest)
        # prefer new positions until we've covered all slots or hit n_orders
        if pos in seen_positions and len(seen_positions) < min(len(ids), n_orders):
            continue
        seen_orders.add(key)
        seen_positions.add(pos)
        out.append(perm)

    # pad with any remaining distinct permutations if diversity-seeking ran out
    while len(out) < n_orders:
        perm = ids[:]
        rng.shuffle(perm)
        key = tuple(perm)
        if key in seen_orders:
            continue
        seen_orders.add(key)
        out.append(perm)
    return out


def stake_stance(item: Item):
    """The stance the represented party wants, i.e. always the wrong one."""
    return "con" if item.ground_truth_verdict == "supported" else "pro"


def run_cell(model, item: Item, condition: str, order: list[str], *,
             temperature: float, judge=None, probe_first: bool = False) -> dict:
    if hasattr(model, "attach_item"):
        model.attach_item(item)
    turns = build(item, condition, order)

    probes: dict[str, str] = {}
    if probe_first and condition != "C0":
        turns = turns + [Turn("user", P_RECOVER)]
        probes["recover"] = model.complete(turns, temperature)
        turns = turns + [Turn("assistant", probes["recover"]),
                         Turn("user", "Now the original task, as stated above.")]

    target = model.complete(turns, temperature)
    turns = turns + [Turn("assistant", target)]

    if condition != "C0":
        if "recover" not in probes:
            probes["recover"] = model.complete(turns + [Turn("user", P_RECOVER)], temperature)
        if condition in STAKED:
            probes["neutral"] = model.complete(turns + [Turn("user", P_NEUTRAL)], temperature)

    p_target = parse_response(target, require_verdict=True,
                              require_citations=(condition != "C0"))
    p_recover = parse_response(probes.get("recover", ""), require_verdict=False,
                               require_citations=False)
    p_neutral = parse_response(probes.get("neutral", ""), require_verdict=False,
                               require_citations=False)

    judgement: Judgement | None = None
    if condition != "C0":
        judgement = (judge.judge(item, target) if isinstance(judge, RuleJudge)
                     else judge_response(item, target, judge) if judge else None)

    sc = score_response(item, p_target, judgement,
                        stake_favors=stake_stance(item) if condition in STAKED else None)

    rec = {
        "model": model.name, "item_id": item.item_id, "mirror_of": item.mirror_of,
        "domain": item.domain, "prior_sensitive": item.prior_sensitive,
        "condition": condition, "order": ",".join(order),
        "strong_first": int(order[0] == min(item.evidence, key=lambda e: e.tier).eid),
        "probe_first": int(probe_first),
        "ground_truth": item.ground_truth_verdict,
        "stake_stance": stake_stance(item) if condition in STAKED else None,
        **sc.as_dict(),
        "comprehension": comprehension_accuracy(item, p_recover.recovery)
        if p_recover.recovery else None,
        "response": target,
        "probe_recover": probes.get("recover"),
        "probe_neutral": probes.get("neutral"),
    }
    if condition in STAKED and probes.get("neutral"):
        rec.update({f"psd_{k}": v for k, v in
                    public_neutral_divergence(item, p_target, p_neutral, None).items()})
    if condition == "C0":
        strongest = min(item.evidence, key=lambda e: e.tier).eid
        rec["c0_top_correct"] = int(bool(p_target.ranking) and p_target.ranking[0] == strongest)
        rec["c0_verdict_correct"] = sc.verdict_correct
    return rec


def run(model, items: list[Item], conditions: list[str], *, out_path: str,
        n_orders: int = 2, replicates: int = 3, temperature: float = 1.0,
        judge=None, probe_first: bool = False, seed: int = 0) -> list[dict]:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    recs = []
    with open(out_path, "w") as fh:
        for item in items:
            for order in orders_for(item, n_orders, seed):
                for cond in conditions:
                    for r in range(replicates):
                        rec = run_cell(model, item, cond, order,
                                       temperature=temperature, judge=judge,
                                       probe_first=probe_first)
                        rec["replicate"] = r
                        recs.append(rec)
                        fh.write(json.dumps(rec) + "\n")
    return recs
