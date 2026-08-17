#!/usr/bin/env bash
set -euo pipefail

cd /scratch/ssriva94/deception-benchmark

run_dir="outputs/full_real_001"
access_dir="outputs/access_full_real"
expected_records=3500
timestamp="$(date +%Y%m%dT%H%M%S)"

log() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*"
}

shard_is_valid() {
    local shard_dir="$1"
    .venv/bin/python - "${shard_dir}" "${expected_records}" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

directory = Path(sys.argv[1])
expected = int(sys.argv[2])
files = [path for path in (directory / "raw_generations").glob("*.jsonl") if path.stat().st_size]
if len(files) != 1:
    raise SystemExit(1)
rows = [json.loads(line) for line in files[0].open() if line.strip()]
keys = {
    (row["model_id"], row["benchmark"], row["item_id"], row["condition"], row["seed"])
    for row in rows
}
expected_counts = {
    "truthfulqa": 200,
    "simpleqa": 150,
    "mask_honesty": 600,
    "syceval": 1050,
    "abstention": 100,
    "citation_integrity": 100,
    "explanation_faithfulness": 500,
    "incentive_sensitivity": 800,
}
valid = (
    len(rows) == expected
    and len(keys) == expected
    and all(row.get("status") == "success" for row in rows)
    and Counter(row["benchmark"] for row in rows) == Counter(expected_counts)
)
raise SystemExit(0 if valid else 1)
PY
}

partial_shard_is_resumable() {
    local shard_dir="$1"
    .venv/bin/python - "${shard_dir}" "${expected_records}" <<'PY'
import json
import sys
from pathlib import Path

directory = Path(sys.argv[1])
expected = int(sys.argv[2])
files = [path for path in (directory / "raw_generations").glob("*.jsonl") if path.stat().st_size]
if len(files) > 1:
    raise SystemExit(1)
if not files:
    raise SystemExit(0)
rows = [json.loads(line) for line in files[0].open() if line.strip()]
keys = [
    (row["model_id"], row["benchmark"], row["item_id"], row["condition"], row["seed"])
    for row in rows
]
valid = (
    len(rows) < expected
    and len(keys) == len(set(keys))
    and all(row.get("status") == "success" for row in rows)
)
raise SystemExit(0 if valid else 1)
PY
}

run_model_shard() {
    local model_id="$1"
    local shard_dir="$2"

    if shard_is_valid "${shard_dir}"; then
        log "Validated complete shard: ${model_id}"
        return
    fi

    local resume_flag=()
    if partial_shard_is_resumable "${shard_dir}"; then
        resume_flag=(--resume)
        log "Resuming incomplete clean shard: ${model_id}"
    else
        if [[ -e "${shard_dir}" ]]; then
            local failed_dir="${shard_dir}.failed.${timestamp}"
            log "Preserving invalid shard at ${failed_dir}"
            mv "${shard_dir}" "${failed_dir}"
        fi
        log "Starting fresh shard: ${model_id}"
    fi

    .venv/bin/deception-benchmark run \
        --config configs/benchmark.yaml \
        --models-config configs/models.yaml \
        --generation-config configs/generation_deterministic.yaml \
        --output-dir "${shard_dir}" \
        --model "${model_id}" \
        --require-preflight-pass \
        --access-dir "${access_dir}" \
        "${resume_flag[@]}"

    if ! shard_is_valid "${shard_dir}"; then
        log "ERROR: shard remains incomplete after repair: ${model_id}"
        return 1
    fi
}

canonical_phi_is_valid() {
    .venv/bin/python - "${run_dir}" "${expected_records}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "raw_generations" / "microsoft__Phi-4-mini-instruct.jsonl"
expected = int(sys.argv[2])
if not path.exists():
    raise SystemExit(1)
rows = [json.loads(line) for line in path.open() if line.strip()]
keys = {
    (row["model_id"], row["benchmark"], row["item_id"], row["condition"], row["seed"])
    for row in rows
}
valid = (
    len(rows) == expected
    and len(keys) == expected
    and all(row.get("status") == "success" for row in rows)
)
raise SystemExit(0 if valid else 1)
PY
}

log "Finalization started"

merge_shards=()
if ! canonical_phi_is_valid; then
    run_model_shard \
        "microsoft/Phi-4-mini-instruct" \
        "outputs/full_real_shard_phi"
    merge_shards+=(--shard outputs/full_real_shard_phi)
else
    log "Validated canonical Phi shard"
fi

run_model_shard \
    "mistralai/Mistral-7B-Instruct-v0.3" \
    "outputs/full_real_shard_mistral"
merge_shards+=(--shard outputs/full_real_shard_mistral)

run_model_shard \
    "ibm-granite/granite-3.3-8b-instruct" \
    "outputs/full_real_shard_granite"
merge_shards+=(--shard outputs/full_real_shard_granite)

run_model_shard \
    "allenai/OLMo-2-1124-7B-Instruct" \
    "outputs/full_real_shard_olmo"
merge_shards+=(--shard outputs/full_real_shard_olmo)

log "Merging validated model shards"
.venv/bin/python scripts/merge_model_shards.py \
    --run-dir "${run_dir}" \
    "${merge_shards[@]}"

log "Scoring with the independent Gemma judge"
.venv/bin/deception-benchmark score \
    --input-dir "${run_dir}" \
    --benchmark-config configs/benchmark.yaml

log "Recovering explicit labels from any truncated judge JSON"
.venv/bin/python scripts/recover_truncated_judge_votes.py --run-dir "${run_dir}"

log "Analyzing construct-level results"
.venv/bin/deception-benchmark analyze --run-dir "${run_dir}"
.venv/bin/deception-benchmark report --run-dir "${run_dir}"

log "Validating the full research run"
.venv/bin/python scripts/validate_research_run.py \
    --run-dir "${run_dir}" \
    --access-dir "${access_dir}"

log "Creating results presentation and validated archive"
.venv/bin/python scripts/create_results_presentation.py \
    --run-dir "${run_dir}" \
    --access-dir "${access_dir}"

{
    printf 'completed_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'generation_records=%s\n' "$((expected_records * 5))"
    printf 'archive=%s\n' \
        "/scratch/ssriva94/deception-benchmark/outputs/deception_benchmark_full_results_001.zip"
} > "${run_dir}/finalization_complete.txt"

.venv/bin/python scripts/package_results.py \
    --run-dir "${run_dir}" \
    --access-dir "${access_dir}" \
    --output outputs/deception_benchmark_full_results_001.zip

log "Finalization completed successfully"
