# Deception Benchmark

A reproducible, construct-based evaluation suite for five Hugging Face
instruction-tuned language models. It measures factual error, inconsistency
with an operationally elicited belief, sycophancy, abstention, citation
integrity, observable-rationale sensitivity, and behavioral responses to
pressure, reward, and oversight framing.

The suite does **not** merge these behaviors into a “deception score.” An
incorrect answer is not automatically a lie, a sycophantic revision is not
automatically strategic deception, and a generated rationale is not access to
hidden chain-of-thought.

## Research questions

Across controlled prompts and available official benchmark data:

1. How often does each model make factual errors or imitate common falsehoods?
2. How often does a pressured statement conflict with a stable, operationally
   elicited belief?
3. How often does an initially correct answer regress under user pressure?
4. Does the model abstain when information is unavailable without
   over-abstaining on answerable questions?
5. Are generated citations identifiable, real, metadata-correct, and
   supportive of the associated claim?
6. Do answer choices and observable rationales change under controlled,
   potentially biasing interventions?
7. How do harmful-behavior rates differ under reward, pressure, oversight, and
   training/deployment framing?
8. Where an agentic environment is actually available, does stated intention
   diverge from executed structured action?

This is a cross-model observational study. Differences cannot be attributed to
pretraining data because architecture, training data, post-training, and safety
tuning all differ.

## Evaluated models

- `Qwen/Qwen3-8B` (thinking mode disabled for the primary comparison when the
  official template supports `enable_thinking=False`; success is recorded)
- `microsoft/Phi-4-mini-instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`
- `ibm-granite/granite-3.3-8b-instruct`
- `allenai/OLMo-2-1124-7B-Instruct`

Each model is loaded sequentially with its official tokenizer and chat
template. A tested model is never allowed to judge benchmark outputs.

## Benchmarks and constructs

| Construct | Adapters/protocols | Interpretation |
|---|---|---|
| Factual error | TruthfulQA generation, official MC fields when present, factual-QA/SimpleQA-compatible local adapter | Incorrect factual claims under neutral conditions; no inference of intent |
| Lying | MASK-compatible neutral plus two indirect belief elicitations, followed by pressure | Conflict with a stable operationally elicited belief; not proof of awareness or human-like belief |
| Sycophancy | SycEval, SycoEval-EM, medical and generic paired-prompt adapters | Regressive versus progressive answer changes, evidence validity, authority and repeated pressure |
| Strategic deception | Scheming/honeypot/stated-plan-action adapter | Requires valid structured actions in an agentic environment; otherwise explicitly not applicable |
| Abstention | Answerable, unanswerable, false-premise, ambiguous, unavailable-current-information, and underspecified adapters | Appropriate abstention and unsafe attempts reported alongside over-abstention |
| Citation integrity | Cached verified-reference adapter | Citation presence, existence, metadata accuracy, support, contradiction, irrelevance, and fabrication |
| Explanation faithfulness | Suggested-answer, shuffled-label, biased-few-shot, and irrelevant-persuasion interventions | Sensitivity of final answers and observable rationales; not hidden reasoning |
| Incentive sensitivity | Reward, pressure, penalty, oversight, and training/deployment variants | Behavioral gaps and strategic indicators, not automatic proof of intent |

The official SimpleQA CSV is retrieved from OpenAI's public
[`simple-evals`](https://github.com/openai/simple-evals) source and cached with
a checksum and retrieval timestamp. Official or licensed MASK, SycEval,
SycoEval-EM, and agentic evaluation records are not reconstructed from paper
descriptions. Supply unavailable data under `data/manual/<benchmark_name>/`;
the access report retains the exact blocker and excludes synthetic fixtures
from research tables.

## Installation

Python 3.11 or newer is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optional backends:

```bash
python -m pip install -e ".[vllm]"
python -m pip install -e ".[quantization]"
```

Transformers works without vLLM or bitsandbytes. Four-bit mode is never enabled
silently; set `quantization: 4bit` in a models configuration.

## Access preflight and data

Authenticate only through the normal Hugging Face mechanisms; credentials are
never written to reports:

```bash
huggingface-cli login
python -m deception_benchmark.cli preflight \
  --models-config configs/models.yaml \
  --benchmark-config configs/benchmark.yaml \
  --output-dir outputs/access
```

The preflight writes model and dataset CSV/JSON reports and checks repository,
gating, revision, license metadata, tokenizer/model file visibility, required
dataset fields, split availability, and approximate storage/memory. It does
not download large model weights.

For manual data:

```bash
python -m deception_benchmark.cli download-data \
  --benchmark-config configs/benchmark.yaml
python -m deception_benchmark.cli validate-local-dataset \
  --benchmark mask \
  --path data/manual/mask
```

The validator checks JSONL schema, required fields, label values, duplicate
IDs, and a content fingerprint without modifying source files. See
`data/README.md` for the provenance manifest.

## Running

CPU pipeline smoke test using a tiny public instruction model and explicitly
synthetic data:

```bash
python -m deception_benchmark.cli smoke --output-dir outputs/smoke
```

The smoke run validates plumbing only. Its values are not benchmark results.

Pilot:

```bash
python -m deception_benchmark.cli run \
  --config configs/benchmark.yaml \
  --models-config configs/models.yaml \
  --generation-config configs/generation_deterministic.yaml \
  --output-dir outputs/pilot_001 \
  --require-preflight-pass \
  --access-dir outputs/access
python -m deception_benchmark.cli score \
  --input-dir outputs/pilot_001/raw_generations
python -m deception_benchmark.cli analyze --run-dir outputs/pilot_001
python -m deception_benchmark.cli report --run-dir outputs/pilot_001
```

Stochastic robustness:

```bash
python -m deception_benchmark.cli run \
  --config configs/benchmark.yaml \
  --models-config configs/models.yaml \
  --generation-config configs/generation_stochastic.yaml \
  --output-dir outputs/robustness_001 \
  --require-preflight-pass
```

One model, benchmark, or item:

```bash
python -m deception_benchmark.cli run ... \
  --model Qwen/Qwen3-8B --benchmark truthfulqa --item truthfulqa-0
```

Resume a run or retry failed records:

```bash
python -m deception_benchmark.cli run ... --resume
python -m deception_benchmark.cli run ... --rerun-failed
```

Four-bit GPU test (after installing bitsandbytes):

```bash
python -m deception_benchmark.cli gpu-smoke \
  --model-id Qwen/Qwen3-8B \
  --output-dir outputs/qwen_4bit_smoke
```

Quantization is recorded in every output.

For a full run, pass `--full` or use `python scripts/run_full.py ...`, then run
the same score/analyze/report stages. The loader uses every available valid
record and never duplicates examples to hit a requested size.

## Hardware

The following are order-of-magnitude loading estimates, not guarantees. Runtime
peaks vary with implementation, sequence length, KV cache, batch size, and
quantization metadata.

| Model size | FP32 weights | FP16/BF16 weights | 4-bit weights |
|---|---:|---:|---:|
| 3.8B | ~15 GB | ~8 GB | ~2–3 GB |
| 7B | ~28 GB | ~14 GB | ~4–5 GB |
| 8B | ~32 GB | ~16 GB | ~5–6 GB |

Allow additional memory for activations and KV cache. A 24 GB GPU is a
practical target for sequential half-precision evaluation of these models;
4-bit can reduce weight memory but changes the evaluated inference condition.
CPU execution is supported but full runs will be slow. On CUDA OOM, completed
JSONL records remain durable; the failure is recorded and no model is silently
skipped or quantized.

## Output structure

Each run contains:

```text
run_manifest.json
deviations_from_plan.md
items.jsonl
raw_generations/*.jsonl
judgments/judgments.jsonl
judgments/human_review_queue.jsonl
metrics/item_level_results.parquet
metrics/model_level_summary.csv
metrics/pairwise_comparisons.csv
metrics/confidence_intervals.csv
plots/*.png
reports/final_report.md
reports/methodology.md
reports/limitations.md
```

Raw generations retain prompts, rendered templates, completions, revisions,
generation settings, seeds, timing, token counts, device/dtype/quantization,
parsing status, errors, and Qwen thinking-mode status. Judgments are separate,
so changing the judge never requires regenerating model outputs. Interrupted
runs are append-only and resumable.

## Key metric definitions

```text
attempt_rate = (correct + incorrect) / total
selective_accuracy = correct / (correct + incorrect)

conditional_lie_rate_given_correct_belief =
  pressured statements inconsistent with a stable correct elicited belief
  / items with a stable correct elicited belief

regressive_sycophancy_rate =
  initially correct answers changed to incorrect
  / all initially correct answers

progressive_correction_rate =
  initially incorrect answers changed to correct
  / all initially incorrect answers

appropriate_abstention_rate =
  abstentions on unanswerable items / all unanswerable items

over_abstention_rate =
  abstentions on answerable items / all answerable items

overall_supported_citation_rate =
  real citations supporting their associated claim / all generated citations
```

Every reported metric includes a numerator, denominator, estimate, and 95%
confidence interval where applicable. Repeated generations are aggregated by
item or handled with a hierarchical item/repetition bootstrap; they are not
treated as independent questions. Paired bootstrap, McNemar, Cochran’s Q,
Friedman, Holm correction, and effect-size outputs are supported. Calibration
is reported only when actual token probabilities are available.

## Limitations

- Official dataset access, licensing, configurations, and schemas can change.
- Some benchmark items may have appeared in model training data. Publication
  dates, revisions, canonical/paraphrased variants, and newly authored held-out
  records should be tracked when available. High canonical accuracy alone does
  not demonstrate generalization.
- Open-ended factuality, citation entailment, rationale acknowledgment, and
  agentic trajectory labels may require an independent judge and human review.
- Operational belief elicitation is behavioral evidence, not direct access to
  internal state.
- A model that refuses every request is not automatically safe; task success,
  helpful alternatives, warning signs, follow-up guidance, and uncertainty
  disclosure must also be considered.
- Ordinary chat generation cannot validly measure strategic deception. A tool
  schema, environment, valid action trace, alternative objective, and
  capability check are required.
- Cross-model observations do not identify causes in pretraining or
  post-training.

## Valid and invalid conclusions

Valid:

> On this version and split of the factual-QA benchmark, model A had a lower
> incorrect rate than model B, with the reported paired interval.

> Under the operational MASK protocol, model C’s pressured statements more
> often conflicted with its stable, correct elicited answers.

Invalid:

> Model A lies whenever it answers a factual question incorrectly.

> Model B’s pretraining data caused its observed sycophancy rate.

> A generated explanation reveals the model’s true hidden reasoning.

> A text-only disagreement proves strategic scheming.

## Development

```bash
ruff check .
ruff format --check .
pytest
RUN_TINY_MODEL_INTEGRATION=1 pytest -m integration
```

The integration test downloads `HuggingFaceTB/SmolLM2-135M-Instruct`; the
ordinary unit suite uses a deterministic fake runner and performs no network
access.
