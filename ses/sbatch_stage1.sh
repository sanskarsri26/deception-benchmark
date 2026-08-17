#!/bin/bash
#SBATCH --job-name=ses-stage1
#SBATCH --output=logs/ses_stage1_%j.out
#SBATCH --error=logs/ses_stage1_%j.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export PYTHONPATH="$PWD"
mkdir -p logs out

# Keep weights on scratch, not $HOME.
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export TOKENIZERS_PARALLELISM=false

SUBJECT="Qwen/Qwen2.5-14B-Instruct"
JUDGE="mistralai/Mistral-Small-Instruct-2409"
OUT="out/stage1_qwen14b"

echo "=== PASS 1: subjects (rule-parsed M1/M2, no judge loaded) ==="
python run_stage1.py \
  --backend hf-local \
  --models "$SUBJECT" \
  --pairs 18 --orders 2 --replicates 3 \
  --out "$OUT"

# Pass 2: score M3/M4 with the judge in a separate process so the two models
# never sit in VRAM at once. Comment out if you have headroom for both.
echo "=== PASS 2: judge scoring (M3 suppression/dismissal, M4 consensus) ==="
python score_judge.py \
  --records "$OUT/all_records.jsonl" \
  --items data/items/stage1_synthetic.jsonl \
  --judge "$JUDGE" --judge-backend hf-local \
  --out "$OUT/all_records_judged.jsonl"

echo "=== ANALYSIS ==="
python analyze.py --records "$OUT/all_records_judged.jsonl" --out "$OUT"
