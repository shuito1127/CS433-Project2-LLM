#!/bin/bash
# Q1 proxy run on Kuma: wraps runs/dbp_proxy.sh in a 1-GPU Slurm job. Submit from the repo root:
#
#   mkdir -p logs
#   sbatch -J q1_fineweb_d8 --export=ALL,MIX=fineweb,DEPTH=8 runs/kuma_dbp.sbatch
#   sbatch -J q1_mix_d10 --export=ALL,MIX=mix,DEPTH=10 runs/kuma_dbp.sbatch
#   sbatch -p h100 -J q1_fineweb_d6 --export=ALL,MIX=fineweb,DEPTH=6,DEVICE_BATCH=32 runs/kuma_dbp.sbatch
#
# NANOCHAT_BASE_DIR defaults to /scratch/$USER/nanochat (data/, tokenizer/, task_data/ may be symlinks to a
# teammate's read-only copy; checkpoints are written there).
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --job-name=q1
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export DEVICE_BATCH="${DEVICE_BATCH:-16}"   # 16 fits the L40S (48 GB); 32 is fine on an H100
export NPROC="${NPROC:-1}"                  # multi-GPU: also pass --gres=gpu:N --cpus-per-task=8N to sbatch
export PYTHONUNBUFFERED=1                   # print0 goes to stdout; without this the log stays silent for minutes

echo "job $SLURM_JOB_ID on $(hostname) | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "commit $(git rev-parse --short HEAD) | MIX=$MIX DEPTH=$DEPTH DEVICE_BATCH=$DEVICE_BATCH base=$NANOCHAT_BASE_DIR"
bash runs/dbp_proxy.sh
