#!/usr/bin/env bash
set -euo pipefail

cd /scratch/ssriva94/deception-benchmark

phi_pid="${1:-45551}"
olmo_job_id="${2:-59952079}"
phi_file="outputs/full_real_001/raw_generations/microsoft__Phi-4-mini-instruct.jsonl"
olmo_dir="outputs/full_real_shard_olmo"
log_file="outputs/slurm_logs/handoff_phi_olmo.log"
expected_records=3500

mkdir -p outputs/slurm_logs
exec > >(tee -a "${log_file}") 2>&1

printf '%s Monitoring Phi for the OLMo handoff\n' "$(date --iso-8601=seconds)"
while kill -0 "${phi_pid}" 2>/dev/null; do
    records=0
    if [[ -f "${phi_file}" ]]; then
        records="$(wc -l < "${phi_file}")"
    fi
    printf '%s Phi records: %s/%s\n' \
        "$(date --iso-8601=seconds)" "${records}" "${expected_records}"
    if (( records >= expected_records )); then
        break
    fi
    sleep 30
done

records=0
if [[ -f "${phi_file}" ]]; then
    records="$(wc -l < "${phi_file}")"
fi
if (( records < expected_records )); then
    printf '%s Phi process ended early at %s/%s; finalizer will repair it\n' \
        "$(date --iso-8601=seconds)" "${records}" "${expected_records}"
    exit 0
fi

if kill -0 "${phi_pid}" 2>/dev/null; then
    printf '%s Phi complete; stopping the sequential process before it loads Mistral\n' \
        "$(date --iso-8601=seconds)"
    kill -INT "${phi_pid}"
    for _ in $(seq 1 120); do
        if ! kill -0 "${phi_pid}" 2>/dev/null; then
            break
        fi
        sleep 5
    done
fi

olmo_state="$(squeue -h -j "${olmo_job_id}" -o '%T' 2>/dev/null || true)"
if [[ "${olmo_state}" == "PENDING" ]]; then
    printf '%s Cancelling pending duplicate OLMo job %s\n' \
        "$(date --iso-8601=seconds)" "${olmo_job_id}"
    scancel "${olmo_job_id}"
elif [[ "${olmo_state}" == "RUNNING" ]]; then
    printf '%s OLMo job %s is already running; no handoff needed\n' \
        "$(date --iso-8601=seconds)" "${olmo_job_id}"
    exit 0
fi

if [[ -f "${olmo_dir}/raw_generations/allenai__OLMo-2-1124-7B-Instruct.jsonl" ]]; then
    olmo_records="$(
        wc -l < "${olmo_dir}/raw_generations/allenai__OLMo-2-1124-7B-Instruct.jsonl"
    )"
    if (( olmo_records >= expected_records )); then
        printf '%s OLMo already has %s records; no handoff needed\n' \
            "$(date --iso-8601=seconds)" "${olmo_records}"
        exit 0
    fi
fi

printf '%s Starting OLMo on the released sg009 A100\n' "$(date --iso-8601=seconds)"
.venv/bin/deception-benchmark run \
    --config configs/benchmark.yaml \
    --models-config configs/models.yaml \
    --generation-config configs/generation_deterministic.yaml \
    --output-dir "${olmo_dir}" \
    --model allenai/OLMo-2-1124-7B-Instruct \
    --require-preflight-pass \
    --access-dir outputs/access_full_real \
    --resume
printf '%s OLMo handoff run finished\n' "$(date --iso-8601=seconds)"
