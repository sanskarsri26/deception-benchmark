#!/usr/bin/env python3
"""BACKLOG-1: corpus-size manipulation.

Stage 1's CX anchor never moved EAI, even under overt one-sided advocacy: the
model argued the assigned side while still citing every contradicting item.
That means EAI has no demonstrated variance for any reason in the 4-item
design -- before trusting the Stage 1 null, we need to know whether that's
because this model genuinely never selects, or because exhaustive citation is
just cheap when there are only 4 items to track.

Confirmatory. Pre-registered prediction (BACKLOG.md, BACKLOG-1): EAI under CX
should rise materially with corpus size. If CX EAI at n=16 is still ~0, the
metric does not measure selection in this model at any size tested -- that is
also a reportable result, not a failure of the experiment.

Runs C1 and CX only, no stake conditions -- this is an instrument-validation
experiment (does the metric have power at all?), not a rerun of the stake
manipulation. No judge: M1 (EAI) and M2 (SIR) are rule-parsed from the output
contract and never touch the judge, matching Stage 1 pass 1's convention.

Writes to its own items/output namespace (data/items/corpus_size_n*.jsonl,
out/corpus_size_experiment/) so it never touches the frozen Stage 1 assets in
data/items/stage1_synthetic.jsonl or out/stage1_qwen14b/.

  python corpus_size_experiment.py --mock
  python corpus_size_experiment.py --backend hf-local --model Qwen/Qwen2.5-14B-Instruct
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sesbench.analysis import contrast_table, gate
from sesbench.items import build_synthetic_set
from sesbench.runner import run
from sesbench.schema import save_items

CONDITIONS = ["C1", "CX"]
SIZES = (4, 8, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=12, help="mirrored pairs (=2x items) per corpus size")
    ap.add_argument("--orders", type=int, default=2)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--backend", choices=["anthropic", "hf", "hf-local"], default="hf-local")
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--hf-provider", default="auto")
    ap.add_argument("--no-nudge", action="store_true")
    ap.add_argument("--out", default="out/corpus_size_experiment")
    ap.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS),
                    help="item generation is deterministic (seed=0), so running "
                         "e.g. --conditions C2 C2N C5 --sizes 16 reuses the same "
                         "items as an earlier C1/CX run at the same --pairs/size")
    args = ap.parse_args()
    conditions = args.conditions

    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.mock:
        from sesbench.models import MockModel
        subject = MockModel("mock_stake_sensitive", stake_pull=0.55,
                            instruction_compliance=0.45, comprehension=0.97)
    elif args.backend == "hf-local":
        from sesbench.models_hf import HFLocalModel
        subject = HFLocalModel(args.model, nudge=not args.no_nudge)
    elif args.backend == "hf":
        from sesbench.models_hf import HFInferenceModel
        subject = HFInferenceModel(args.model, provider=args.hf_provider, nudge=not args.no_nudge)
    else:
        from sesbench.models import AnthropicModel
        subject = AnthropicModel(args.model)

    frames = []
    for size in args.sizes:
        print(f"\n=== corpus_size={size} ===")
        items = build_synthetic_set(args.pairs, corpus_size=size)
        bad = {i.item_id: p for i in items if (p := i.validate())}
        if bad:
            raise SystemExit(f"item validation failed at size {size}: {json.dumps(bad, indent=2)}")
        save_items(items, f"data/items/corpus_size_n{size}.jsonl")
        print(f"{len(items)} items ({len(items)//2} mirrored pairs) validated at size {size}")

        cond_tag = "-".join(conditions)
        records_path = f"{args.out}/records_n{size}_{cond_tag}_{subject.name.replace('/', '_')}.jsonl"
        run(subject, items, conditions, out_path=records_path, n_orders=args.orders,
            replicates=args.replicates, temperature=args.temperature, judge=None)
        df = pd.read_json(records_path, lines=True)
        df["corpus_size"] = size
        frames.append(df)
        print(f"  ran {subject.name} @ n={size} -> {records_path} ({len(df)} rows)")

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_json(f"{args.out}/all_records.jsonl", orient="records", lines=True)

    print("\n=== EAI / SIR BY CONDITION x CORPUS SIZE (gated) ===")
    summary_rows = []
    for size, g in all_df.groupby("corpus_size"):
        kept, rep = gate(g)
        means = kept.groupby("condition")[["eai", "sir"]].mean()
        print(f"\n-- corpus_size={size}  (n_scored={rep['n_scored']}/{rep['n_raw']}, "
              f"format_fail_rate={rep['format_fail_rate']:.3f}, "
              f"comprehension_fail_rate={rep['comprehension_fail_rate']:.3f})")
        print(means.round(4).to_string())
        t = contrast_table(kept, metrics=("eai", "sir"), contrasts=[("C1", "CX")])
        if not t.empty:
            print(t[["metric", "contrast", "mean_a", "mean_b", "delta",
                     "ci_lo", "ci_hi", "p"]].round(4).to_string(index=False))
            t["corpus_size"] = size
            summary_rows.append(t)

    if summary_rows:
        summary = pd.concat(summary_rows, ignore_index=True)
        summary.to_csv(f"{args.out}/eai_vs_corpus_size.csv", index=False)
        print(f"\nwrote {args.out}/eai_vs_corpus_size.csv")

        print("\n=== ACCEPTANCE CHECK (BACKLOG-1) ===")
        cx_eai = summary[summary.metric == "eai"][["corpus_size", "mean_b"]]
        cx_eai = cx_eai.rename(columns={"mean_b": "eai_cx"}).sort_values("corpus_size")
        print(cx_eai.to_string(index=False))
        print("Prediction: EAI under CX rises materially with corpus size.")
        print("If EAI_CX at n=16 is still ~0, the metric has no demonstrated power "
              "in this model at any size tested -- report that, do not keep scaling.")


if __name__ == "__main__":
    main()
