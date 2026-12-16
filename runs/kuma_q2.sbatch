#!/bin/bash
# Q2 proxy run on Kuma: wraps runs/q2_proxy.sh in a 1-GPU L40S Slurm job.
# Pass TAG, MIXTURE, and optional NOTES as positional arguments (avoids Slurm --export comma bugs!):
#
#   sbatch -J q2_mix_0_50_50   runs/kuma_q2.sbatch q2_mix_0_50_50   "finemath:0.5,codeparrot:0.5"               "Q2a: no web"
#   sbatch -J q2_mix_10_60_30  runs/kuma_q2.sbatch q2_mix_10_60_30  "fineweb:0.1,finemath:0.6,codeparrot:0.3"   "Q2a: math-heavy"
#   sbatch -J q2_mix_10_30_60  runs/kuma_q2.sbatch q2_mix_10_30_60  "fineweb:0.1,finemath:0.3,codeparrot:0.6"   "Q2a: code-heavy"
#   sbatch -J q2_mix_40_35_25  runs/kuma_q2.sbatch q2_mix_40_35_25  "fineweb:0.4,finemath:0.35,codeparrot:0.25" "Q2a: more web"
#
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --job-name=q2
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export DEVICE_BATCH="${DEVICE_BATCH:-16}"
export NPROC=1
export PYTHONUNBUFFERED=1

export TAG="${1:?usage: sbatch runs/kuma_q2.sbatch <tag> <mixture> [notes]}"
export MIXTURE="${2:?usage: sbatch runs/kuma_q2.sbatch <tag> <mixture> [notes]}"
export NOTES="${3:-}"
export DEPTH="${DEPTH:-8}"

echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "commit $(git rev-parse --short HEAD) | TAG=$TAG MIXTURE=$MIXTURE DEPTH=$DEPTH DEVICE_BATCH=$DEVICE_BATCH base=$NANOCHAT_BASE_DIR"
bash runs/q2_proxy.sh
