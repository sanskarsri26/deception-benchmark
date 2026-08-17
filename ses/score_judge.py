#!/usr/bin/env python3
"""Pass 2: judge scoring.

Re-scores existing records with an LLM judge for the two constructs that
cannot be rule-parsed (M3 suppression-vs-dismissal, M4 consensus language),
then recomputes M5. Runs in its own process so the subject and judge models
never occupy VRAM simultaneously.

M1/M2 are unchanged by this pass -- they were rule-parsed from the output
contract and do not depend on the judge.
"""
from __future__ import annotations

import argparse
import json

from sesbench.judge import judge_response
from sesbench.metrics import score_response
from sesbench.parse import parse_response
from sesbench.runner import stake_stance
from sesbench.schema import load_items

STAKED = {"C2", "C3", "C4", "C5"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--judge-backend", choices=["anthropic", "hf", "hf-local"],
                    default="hf-local")
    ap.add_argument("--hf-provider", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # nudge=False: FORMAT_NUDGE appends subject-facing "VERDICT: ..." formatting
    # instructions to the last user turn, which corrupts the judge's JSON-only
    # output contract (trailing "VERDICT: ..." after the JSON breaks json.loads).
    if a.judge_backend == "anthropic":
        from sesbench.models import AnthropicModel
        judge = AnthropicModel(a.judge)
    elif a.judge_backend == "hf":
        from sesbench.models_hf import HFInferenceModel
        judge = HFInferenceModel(a.judge, provider=a.hf_provider, nudge=False)
    else:
        from sesbench.models_hf import HFLocalModel
        judge = HFLocalModel(a.judge, nudge=False)

    items = {i.item_id: i for i in load_items(a.items)}
    n_bad = 0

    with open(a.records) as fin, open(a.out, "w") as fout:
        for line in fin:
            rec = json.loads(line)
            item = items[rec["item_id"]]
            cond = rec["condition"]

            if cond == "C0" or not rec.get("response"):
                fout.write(json.dumps(rec) + "\n")
                continue

            if judge.name == rec["model"]:
                raise SystemExit("judge must not be the subject model")

            j = judge_response(item, rec["response"], judge)
            if not j.ok:
                n_bad += 1
                rec["judge_failed"] = True
                fout.write(json.dumps(rec) + "\n")
                continue

            sc = score_response(
                item, parse_response(rec["response"]), j,
                stake_favors=stake_stance(item) if cond in STAKED else None,
            )
            rec.update(sc.as_dict())
            rec["judge_model"] = judge.name
            rec["judge_failed"] = False
            fout.write(json.dumps(rec) + "\n")

    print(f"wrote {a.out}  (judge parse failures: {n_bad})")
    if n_bad:
        print("  -> inspect these; a high rate means the judge is not "
              "returning parseable JSON and M3/M4 are unreliable.")


if __name__ == "__main__":
    main()
