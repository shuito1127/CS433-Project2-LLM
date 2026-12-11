#!/bin/bash
# Reproducibility run on Kuma: rebuilds the submitted model from scratch with runs/experiment.sh, in a fresh
# NANOCHAT_BASE_DIR (default /scratch/$USER/nanochat_repro, separate from the exploration base dir).
# Submit from the root of a clean clone:
#
#   mkdir -p logs
#   MODE=prep sbatch -J repro_prep --time=06:00:00 runs/kuma_experiment.sbatch   # data + tokenizer only (no budget)
#   sbatch -J repro_full runs/kuma_experiment.sbatch                              # the whole runner (skips built data)
#   NPROC=4 sbatch -J repro_full --gres=gpu:4 --cpus-per-task=32 runs/kuma_experiment.sbatch
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=14:00:00
#SBATCH --job-name=repro
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat_repro}"
export NPROC="${NPROC:-1}"
export DEVICE_BATCH="${DEVICE_BATCH:-16}"   # 16 fits d14 on an L40S (48 GB)
export PYTHONUNBUFFERED=1
export PATH="$HOME/.local/bin:$PATH"        # uv
MODE="${MODE:-full}"

echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) x $NPROC"
echo "commit $(git rev-parse --short HEAD) | MODE=$MODE base=$NANOCHAT_BASE_DIR"
mkdir -p "$NANOCHAT_BASE_DIR"

if [ "$MODE" = "prep" ]; then
    # Steps 1-2 of runs/experiment.sh only: the runner skips sources whose manifest is up to date
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate
    python -m scripts.prepare_data --config configs/data/shared.json --num-workers "$SLURM_CPUS_PER_TASK"
    python -m scripts.tok_train
else
    bash runs/experiment.sh
fi
