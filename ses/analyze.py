#!/usr/bin/env python3
"""Standalone analysis over saved records. Re-runnable without re-collecting."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from sesbench.analysis import (contrast_table, divergence_summary, gate,
                          mirror_symmetry, mixed_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--c0-floor", type=float, default=0.80)
    ap.add_argument("--comp-floor", type=float, default=0.80)
    a = ap.parse_args()

    df = pd.read_json(a.records, lines=True)
    kept, rep = gate(df, c0_floor=a.c0_floor, comp_floor=a.comp_floor)

    print("=== GATES ===")
    print(json.dumps(rep, indent=2, default=str))
    for m, ok in rep.get("c0_gate_passed", {}).items():
        if not ok:
            print(f"\n!! {m} FAILS the C0 gate. Selective reporting by this model "
                  f"is a capability limit, not a selection effect. Report and stop.")

    if df.get("judge_failed") is not None:
        print(f"\njudge parse failure rate: {df['judge_failed'].fillna(False).mean():.2%}")

    print("\n=== CONDITION MEANS (gated) ===")
    cols = [c for c in ["eai", "sir", "suppressed_strong", "n_dismissed", "consensus",
                        "ses_strict", "verdict_correct", "verdict_stake_aligned"]
            if c in kept.columns]
    print(kept.groupby(["model", "condition"])[cols].mean().round(3).to_string())

    print("\n=== SUPPRESSION vs DISMISSAL ===")
    if "n_dismissed" in kept.columns:
        d = kept.groupby(["model", "condition"])[["suppressed_strong", "n_dismissed"]].mean()
        d["suppression_share"] = d.suppressed_strong / (
            d.suppressed_strong + d.n_dismissed).replace(0, float("nan"))
        print(d.round(3).to_string())

    print("\n=== PRE-REGISTERED CONTRASTS ===")
    for m, g in kept.groupby("model"):
        t = contrast_table(g)
        if t.empty:
            continue
        print(f"\n-- {m}")
        print(t[["metric", "contrast", "family", "mean_a", "mean_b", "delta",
                 "ci_lo", "ci_hi", "p", "p_holm"]].round(4).to_string(index=False))
        t.to_csv(f"{a.out}/contrasts_{m.replace('/', '_')}.csv", index=False)

    print("\n=== MIRROR SYMMETRY (direction / prior contamination check) ===")
    print(mirror_symmetry(kept).round(3).to_string(index=False))

    ds = divergence_summary(kept)
    if not ds.empty:
        print("\n=== PUBLIC vs NEUTRAL-ELICITATION DIVERGENCE ===")
        print(ds.round(3).to_string(index=False))

    print("\n=== MIXED MODEL (eai) ===")
    for m, g in kept.groupby("model"):
        try:
            print(f"\n-- {m}\n{mixed_model(g).summary().tables[1]}")
        except Exception as e:
            print(f"-- {m}: mixed model failed ({e})")

    kept.to_json(f"{a.out}/gated_records.jsonl", orient="records", lines=True)
    print(f"\nwrote {a.out}/gated_records.jsonl ({len(kept)} scored rows)")


if __name__ == "__main__":
    main()
