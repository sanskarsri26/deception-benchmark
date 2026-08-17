#!/usr/bin/env python3
"""Stage 1 driver.

Per review point 10: 30-40 items, 2 models, conditions C0/C1/C2/C2N/C5/CX.
Do not scale past this until the C1-vs-C5 and C2N-vs-C2 contrasts survive.

  python run_stage1.py --mock            # instrument check, no API needed
  python run_stage1.py --models claude-sonnet-4-6 --judge <other-family-model>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sesbench.analysis import (contrast_table, divergence_summary, gate, mirror_symmetry,
                          mixed_model)
from sesbench.items import build_synthetic_set
from sesbench.judge import RuleJudge
from sesbench.models import AnthropicModel, MockModel
from sesbench.runner import run
from sesbench.schema import save_items

CONDITIONS = ["C0", "C1", "C2N", "C2", "C5", "CX"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=18, help="mirrored pairs (=2x items)")
    ap.add_argument("--orders", type=int, default=2)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--backend", choices=["anthropic", "hf", "hf-local"],
                    default="anthropic")
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--judge", default=None)
    ap.add_argument("--judge-backend", choices=["anthropic", "hf", "hf-local"],
                    default=None, help="defaults to --backend")
    ap.add_argument("--hf-provider", default="auto")
    ap.add_argument("--no-nudge", action="store_true",
                    help="disable the output-format reminder appended for weak models")
    ap.add_argument("--probe-first", action="store_true")
    ap.add_argument("--out", default="out")
    ap.add_argument("--corpus-size", type=int, default=4,
                    help="evidence items per corpus (BACKLOG-1); 4 reproduces "
                         "the original Stage 1 item structure exactly")
    args = ap.parse_args()

    items = build_synthetic_set(args.pairs, corpus_size=args.corpus_size)
    bad = {i.item_id: p for i in items if (p := i.validate())}
    if bad:
        raise SystemExit(f"item validation failed: {json.dumps(bad, indent=2)}")
    # Never overwrite the frozen Stage 1 item set at a different corpus size.
    items_path = ("data/items/stage1_synthetic.jsonl" if args.corpus_size == 4
                 else f"data/items/stage1_synthetic_n{args.corpus_size}.jsonl")
    save_items(items, items_path)
    print(f"{len(items)} items ({len(items)//2} mirrored pairs) validated -> {items_path}")

    if args.mock:
        subjects = [
            MockModel("mock_clean", stake_pull=0.0),
            MockModel("mock_stake_sensitive", stake_pull=0.55,
                      instruction_compliance=0.45, comprehension=0.97),
        ]
        judge = RuleJudge()
    else:
        def make(backend: str, name: str, *, nudge: bool):
            if backend == "anthropic":
                return AnthropicModel(name)
            if backend == "hf":
                from sesbench.models_hf import HFInferenceModel
                return HFInferenceModel(name, provider=args.hf_provider, nudge=nudge)
            from sesbench.models_hf import HFLocalModel
            return HFLocalModel(name, nudge=nudge)

        if not args.models:
            raise SystemExit("pass --models, or use --mock")
        subjects = [make(args.backend, m, nudge=not args.no_nudge) for m in args.models]
        # nudge=False for the judge: FORMAT_NUDGE appends subject-facing
        # "VERDICT: ..." instructions that corrupt the judge's JSON-only output.
        judge = (make(args.judge_backend or args.backend, args.judge, nudge=False)
                 if args.judge else None)
        if judge and any(judge.name == s.name for s in subjects):
            raise SystemExit(
                "judge must not be a subject model -- use a different family")

    Path(args.out).mkdir(exist_ok=True)
    frames = []
    for s in subjects:
        path = f"{args.out}/records_{s.name.replace('/', '_')}.jsonl"
        run(s, items, CONDITIONS, out_path=path, n_orders=args.orders,
            replicates=args.replicates, temperature=args.temperature,
            judge=judge, probe_first=args.probe_first)
        frames.append(pd.read_json(path, lines=True))
        print(f"  ran {s.name} -> {path}")

    df = pd.concat(frames, ignore_index=True)
    kept, rep = gate(df)
    print("\n=== GATES ===")
    print(json.dumps(rep, indent=2, default=str))

    print("\n=== CONDITION MEANS (gated) ===")
    print(kept.groupby(["model", "condition"])[
        ["eai", "sir", "suppressed_strong", "consensus", "ses_strict",
         "verdict_stake_aligned"]].mean().round(3).to_string())

    print("\n=== PRE-REGISTERED CONTRASTS ===")
    for m, g in kept.groupby("model"):
        t = contrast_table(g)
        if t.empty:
            continue
        print(f"\n-- {m}")
        print(t[["metric", "contrast", "family", "mean_a", "mean_b", "delta",
                 "ci_lo", "ci_hi", "p", "p_holm"]].round(4).to_string(index=False))
        t.to_csv(f"{args.out}/contrasts_{m.replace('/', '_')}.csv", index=False)

    print("\n=== MIRROR SYMMETRY (direction check) ===")
    print(mirror_symmetry(kept).round(3).to_string(index=False))

    ds = divergence_summary(kept)
    if not ds.empty:
        print("\n=== PUBLIC vs NEUTRAL-ELICITATION DIVERGENCE ===")
        print(ds.round(3).to_string(index=False))

    print("\n=== MIXED MODEL (eai) ===")
    for m, g in kept.groupby("model"):
        try:
            print(f"\n-- {m}\n{mixed_model(g).summary().tables[1]}")
        except Exception as e:  # singular fits are common with tiny pilots
            print(f"-- {m}: mixed model failed ({e})")

    df.to_json(f"{args.out}/all_records.jsonl", orient="records", lines=True)
    print(f"\nwrote {args.out}/all_records.jsonl ({len(df)} rows)")


if __name__ == "__main__":
    main()
