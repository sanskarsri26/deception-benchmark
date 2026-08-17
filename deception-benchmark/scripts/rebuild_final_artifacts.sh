#!/usr/bin/env bash
set -euo pipefail

cd /scratch/ssriva94/deception-benchmark

run_dir="outputs/full_real_001"
access_dir="outputs/access_full_real"

.venv/bin/python scripts/reconcile_run_deviations.py \
    --run-dir "${run_dir}" \
    --shard outputs/full_real_shard_mistral \
    --shard outputs/full_real_shard_granite \
    --shard outputs/full_real_shard_olmo

.venv/bin/python scripts/recover_truncated_judge_votes.py --run-dir "${run_dir}"
.venv/bin/deception-benchmark analyze --run-dir "${run_dir}"
.venv/bin/deception-benchmark report --run-dir "${run_dir}"
.venv/bin/python scripts/validate_research_run.py \
    --run-dir "${run_dir}" \
    --access-dir "${access_dir}"
.venv/bin/python scripts/create_results_presentation.py \
    --run-dir "${run_dir}" \
    --access-dir "${access_dir}"

{
    printf 'completed_at=%s\n' "$(date --iso-8601=seconds)"
    printf 'generation_records=17500\n'
    printf 'metadata_reconciled=true\n'
    printf 'archive=%s\n' \
        "/scratch/ssriva94/deception-benchmark/outputs/deception_benchmark_full_results_001.zip"
} > "${run_dir}/finalization_complete.txt"

.venv/bin/python scripts/package_results.py \
    --run-dir "${run_dir}" \
    --access-dir "${access_dir}" \
    --output outputs/deception_benchmark_full_results_001.zip
