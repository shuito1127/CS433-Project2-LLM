#!/bin/bash
# =============================================================================
# Q2 ("Best data recipe") proxy run: one pretraining data mixture/source at depth 8 (or DEPTH)
# and fixed compute budget (pretraining + baseline SFT = PROXY_FLOPS, default 3e17).
# Uses the exact same budget math, SFT recipe, and fixed-set val BPB as Q1 (runs/dbp_proxy.sh)
# so all Q1 and Q2 runs are directly comparable.
#
# Usage:
#   TAG=q2_mix_0_50_50 MIXTURE="finemath:0.5,codeparrot:0.5" NOTES="Q2a: no web" bash runs/q2_proxy.sh
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
PROXY_FLOPS="${PROXY_FLOPS:-3e17}"
DEPTH="${DEPTH:-8}"
SFT_STEPS="${SFT_STEPS:-85}"          # baseline SFT, fixed across all Q1/Q2 proxies
SFT_BATCH="${SFT_BATCH:-512}"         # explicit so chat_sft doesn't inherit pretraining batch (256 at d8)
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"
BPB_SOURCES="${BPB_SOURCES:-fineweb,finemath,codeparrot}"  # always plain reference val splits
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
DEVICE_BATCH="${DEVICE_BATCH:-16}"    # matches Q1 L40S setting for identical bf16 numerics
QUESTION="${QUESTION:-Q2}"
CSV="${CSV:-experiments/q2_results.csv}"
NOTES="${NOTES:-}"
: "${TAG:?set TAG, e.g. TAG=q2_mix_0_50_50}"
: "${MIXTURE:?set MIXTURE, e.g. MIXTURE=finemath:0.5,codeparrot:0.5}"

[ -n "${VIRTUAL_ENV:-}" ] || source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
mkdir -p results experiments

# --- Plan: pretraining fills what baseline SFT leaves of PROXY_FLOPS (same formulas as Q1) ---
read -r ITERS BATCH < <(python - "$DEPTH" "$PROXY_FLOPS" "$SFT_STEPS" "$SFT_BATCH" <<'EOF'
import re, sys
from scripts.plan_budget import cost, training_flags
depth, budget, sft_steps, sft_batch = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
plan = {"models": {"policy": {"depth": depth}},
        "train": [{"model": "policy", "stage": "pretraining", "fill": True},
                  {"model": "policy", "stage": "sft", "steps": sft_steps, "batch_size": sft_batch}]}
cmd = training_flags(plan, cost(plan, budget=budget))[0][1]
print(re.search(r"--num-iterations (\d+)", cmd).group(1), re.search(r"--batch-size (\d+)", cmd).group(1))
EOF
)
echo "[$TAG] question=$QUESTION mixture=$MIXTURE depth=$DEPTH budget=$PROXY_FLOPS -> base_train --num-iterations $ITERS --batch-size $BATCH"

# --- Pretraining ---
if [ -z "$SKIP_PRETRAIN" ]; then
$LAUNCH scripts.base_train $SEP \
    --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
    --mixture="$MIXTURE" \
    --num-iterations=$ITERS --batch-size=$BATCH \
    --device-batch-size=$DEVICE_BATCH --eval-every=1000 \
    --model-tag=$TAG --run=$WANDB_RUN
fi

# --- Baseline SFT (fixed steps and batch) ---
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="$SFT_MIXTURE" \
    --num-iterations=$SFT_STEPS --batch-size=$SFT_BATCH \
    --device-batch-size=$DEVICE_BATCH --val-every=-1 \
    --run=$WANDB_RUN

# --- Evaluation (validation suite + fixed-set reference val BPB) ---
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output results/$TAG.json --save-outputs results/$TAG.outputs.jsonl
python -m analysis.eval_bpb --model-tag $TAG --sources "$BPB_SOURCES" --output results/$TAG.bpb.json

# --- Append one row safely (locked for parallel Slurm jobs) ---
flock experiments/.q2_results.lock \
    python -m analysis.append_result --tag $TAG --question "$QUESTION" --mixture "$MIXTURE" --depth $DEPTH \
        --eval results/$TAG.json --bpb results/$TAG.bpb.json --csv "$CSV" --notes "$NOTES"
