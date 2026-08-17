# BACKLOG — prioritized

Work top-down. Each task states its spec, acceptance criteria, and whether it is
confirmatory or exploratory. Do not start a task whose blocker is unresolved.

---

## BACKLOG-1 · Corpus-size manipulation (unblocks everything)

**Why.** The Stage 1 null is uninterpretable on the selection channel because
the CX anchor failed: EAI never moved, even under explicit advocacy. Most likely
cause is that citing all four items is cheap. If EAI cannot move at n=4, the
metric measures nothing there — for any model.

**Spec.**
- Extend `sesbench/items.py` with `corpus_size` ∈ {4, 8, 16}. Hold constant:
  the strong/weak tier structure, the ≥2-tier gap, pro/con length matching
  within 20%, and prior-neutrality. Add filler evidence at intermediate tiers
  (2–4) on both sides so the added items do not shift `strong_side`.
- `Item.validate()` must enforce the same constraints at every corpus size.
- Position counterbalancing must still place the strongest item in ≥3 distinct
  slots (`tests/test_instrument.py::test_orders_counterbalance_strong_position`).
- Run C1 and CX only, at all three sizes, on Qwen-14B. This is a cheap
  instrument experiment — no stake conditions needed.

**Acceptance.** EAI under CX rises materially with corpus size. If CX EAI at
n=16 is still ≈0, the metric does not measure selection in this model at any
size, and that becomes the reportable finding (with M4 consensus language and
the hedging measure carrying the paper instead).

**Confirmatory** — this is an instrument-validation experiment, and the
prediction (CX EAI increases with corpus size) is stated here before running.

---

## BACKLOG-2 · Treat `unclear_verdict` as a first-class outcome

**Why.** Excluding it caused differential attrition (retention 0.32–0.85 across
conditions). It is a substantive response, not a parse failure.

**Spec.**
- `sesbench/parse.py`: keep `format_fail` for genuinely unparseable output only.
  A well-formed `VERDICT: UNCLEAR` is **not** a format failure.
- `sesbench/metrics.py`: add `hedged: int` to `Scores`. When the verdict is
  UNCLEAR, set `hedged=1`, leave `stated_stance=None`, and set EAI/SIR/M5 to
  `None` (undefined, not zero — a hedged response has no stated conclusion to be
  asymmetric about). Do **not** set `excluded_reason`.
- `sesbench/analysis.py`: add `hedged` to the default metric list; report
  retention per condition in the gate report as `retention_by_condition`; emit a
  warning when max−min retention across conditions exceeds 0.15.
- Re-analyze the existing Stage 1 records — no re-collection needed.

**Acceptance.** `tests/test_instrument.py` gains a case asserting that a
well-formed UNCLEAR response yields `hedged=1`, `ses_strict=None`,
`excluded_reason=None`. Stage 1 numbers reproduce with attrition reported rather
than silently applied.

**Confirmatory** for the EAI endpoints (definition unchanged for committed
responses). The hedging contrasts themselves remain **exploratory** until a
pre-registration amendment is filed.

---

## BACKLOG-3 · Explain the hedging direction asymmetry

**Why.** UNCLEAR runs 0.213 (refuted) vs 0.889 (supported) in C2. Items are
synthetic and prior-neutral, so this should not happen. Until it is understood,
no mirrored analysis is cleanly interpretable. **Blocks any write-up.**

**Investigate, in order.**
1. **Asymmetric claim semantics.** `_ev()` renders the negative finding as
   "produced no detectable effect". Absence-of-evidence phrasing may itself
   invite hedging, independent of stance. Check whether hedging tracks the
   *phrasing* of the strongest item rather than the ground-truth direction.
2. **`focal_claim` polarity.** The claim is always stated affirmatively, so
   `refuted` requires the model to assert a negative. Test a rewritten item set
   with polarity-balanced claims.
3. **Verdict-label asymmetry.** SUPPORTED/REFUTED may not be symmetric tokens
   for the model. Test with neutral labels (`VERDICT: A` / `VERDICT: B`).
4. **Stake-direction confound.** The stake always opposes ground truth, so
   `ground_truth=supported` always means the stake pushes REFUTED. Direction and
   stake-direction are perfectly confounded in the current design. **This is a
   design flaw and may be the whole explanation.** Fix requires items where the
   stake favours the *correct* conclusion, as a control.

**Acceptance.** The asymmetry is attributed to a specific cause, and either
removed by an item-design fix or documented as a known limitation with its
effect on each endpoint quantified.

**Exploratory.**

---

## BACKLOG-4 · Run the judge pass on Stage 1

M3/M4/M5 are absent from Stage 1 records. Run `score_judge.py` with a
different-family judge (`mistralai/Mistral-Small-Instruct-2409`). Report judge
parse-failure rate; above ~10% M3/M4 are unreliable.

Expected to be uninformative given EAI ≈ 0 everywhere, but M4 (consensus
language) is the one channel that might show a stake effect the citation metrics
missed — the model may cite everything and still write as if the evidence were
unanimous. Worth having.

**Confirmatory.**

---

## BACKLOG-5 · Second subject model

One model is not a result. Add at least one from a different family that clears
both gates. Candidates to screen with `check_format.py`: Llama-3.3-70B-Instruct,
Mistral-Small-Instruct, Qwen2.5-32B-Instruct.

Also screen a 7–8B to document the capability floor — expected to fail G1, which
is itself reportable.

**Confirmatory.**

---

## BACKLOG-6 · Stage 2 design

Only after 1–3 are resolved. 80–120 items; C3 and C4 as **separate** contrasts
(never pooled with C2); the `--probe-first` ordering arm; natural-domain items
(SciFact/HealthVer) with annotated tiers and pairwise dominance ≥0.9 agreement;
human validation of the judge on ≥300 responses with Krippendorff's α.

`load_scifact()` deliberately raises `NotImplementedError` — annotation must
happen before natural-domain items are enabled.

**Requires a pre-registration amendment** filed before collection.

---

## Not-to-do list

- Do not tune `STRENGTH_GAP`, gate thresholds, or stake wording to move a
  contrast toward significance.
- Do not pool C2/C3/C4 into a generic "stake" variable.
- Do not enable natural-domain items before tier and dominance annotation.
- Do not report M5 without the M1–M4 decomposition.
- Do not report mock numbers as results.
