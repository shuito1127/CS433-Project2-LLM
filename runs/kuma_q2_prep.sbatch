#!/bin/bash
# Build Q2b (FineWeb filtering) and Q2c (Data repetition) variants on Kuma.
# Optional $1: comma-separated source names for --only (default: build all missing in configs/data/q2_variants.json).
# Raw parquet shards are already on disk in /scratch/$USER/nanochat/raw/ (no downloads needed).
#
# Examples:
#   sbatch -J q2c_prep --time=00:25:00 runs/kuma_q2_prep.sbatch "finemath_4ep,codeparrot_4ep,finemath_16ep,codeparrot_16ep"
#   sbatch -J q2b_stem_prep --time=01:30:00 runs/kuma_q2_prep.sbatch "fineweb_stem"
#
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --job-name=q2_prep
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export PYTHONUNBUFFERED=1

ONLY="${1:-}"
echo "job $SLURM_JOB_ID on $(hostname) | base=$NANOCHAT_BASE_DIR | only=${ONLY:-ALL}"
if [ -n "$ONLY" ]; then
    python -m scripts.prepare_data --config configs/data/q2_variants.json --only "$ONLY" --num-workers 7
else
    python -m scripts.prepare_data --config configs/data/q2_variants.json --num-workers 7
fi

for u in yuhuang shito; do
    setfacl -m "u:${u}:rx" "/scratch/$USER" "$NANOCHAT_BASE_DIR" "$NANOCHAT_BASE_DIR/data"
    for d in fineweb_hq fineweb_stem finemath_4ep codeparrot_4ep finemath_16ep codeparrot_16ep; do
        if [ -d "$NANOCHAT_BASE_DIR/data/$d" ] && [ ! -L "$NANOCHAT_BASE_DIR/data/$d" ]; then
            setfacl -R -m "u:${u}:rX,d:u:${u}:rX" "$NANOCHAT_BASE_DIR/data/$d"
        fi
    done
done
echo "=== Q2b/Q2c prep (${ONLY:-ALL}) complete and readable ==="
