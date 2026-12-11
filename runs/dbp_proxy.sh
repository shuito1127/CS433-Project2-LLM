#!/bin/bash
# =============================================================================
# "Data beats parameters" proxy run: one pretraining mixture x one depth at a fixed compute budget
# (pretraining + baseline SFT = PROXY_FLOPS, default 3e17), then
#   1. the official evaluation (validation suite, greedy decoding), and
#   2. the fixed-set validation BPB of the base model (analysis/eval_bpb.py), comparable across mixtures,
# and one appended row in experiments/results.csv.
#
#   MIX=fineweb DEPTH=8 bash runs/dbp_proxy.sh
#   MIX=mix     DEPTH=10 bash runs/dbp_proxy.sh                 # mix = 20% FineWeb / 50% FineMath / 30% CodeParrot
#   MIX="fineweb:0.4,finemath:0.4,codeparrot:0.2" NAME=mix442 DEPTH=8 bash runs/dbp_proxy.sh
#   SKIP_PRETRAIN=1 MIX=fineweb DEPTH=8 bash runs/dbp_proxy.sh  # reuse the base checkpoint, redo SFT + eval
#
# Needs the data (prepare_data) and the tokenizer already built in $NANOCHAT_BASE_DIR. Inside an sbatch job:
# activate the venv first (or let this script do it), and set NPROC to the number of GPUs.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
PROXY_FLOPS="${PROXY_FLOPS:-3e17}"
SFT_STEPS="${SFT_STEPS:-85}"          # baseline SFT, fixed for every proxy so that only pretraining changes
SFT_BATCH="${SFT_BATCH:-512}"         # explicit: chat_sft would otherwise inherit the pretraining batch (256 for d6/d8)
PLAN_SFT_STEPS="${PLAN_SFT_STEPS:-$SFT_STEPS}"  # SFT steps reserved in the budget plan (> SFT_STEPS leaves room for a longer SFT later)
QUESTION="${QUESTION:-Q1}"
SFT_MIXTURE="${SFT_MIXTURE:-gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1}"
BPB_SOURCES="${BPB_SOURCES:-fineweb,finemath,codeparrot}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
DEVICE_BATCH="${DEVICE_BATCH:-32}"    # micro-batch per GPU; only changes grad accumulation (16 fits d12 on an L40S)
PRETRAIN_BATCH="${PRETRAIN_BATCH:-}"  # ablation: override plan_budget's pretraining batch, same tokens (steps rescaled)
NOTES="${NOTES:-}"
: "${MIX:?set MIX=fineweb, MIX=mix, or a mixture spec}"
: "${DEPTH:?set DEPTH, e.g. DEPTH=8}"

case "$MIX" in
    fineweb) MIXTURE="fineweb:1.0" ;;
    mix)     MIXTURE="fineweb:0.2,finemath:0.5,codeparrot:0.3" ;;
    *)       MIXTURE="$MIX" ;;
esac
NAME="${NAME:-$MIX}"
TAG="${TAG:-q1_${NAME}_d${DEPTH}}"
SFT_TAG="${SFT_TAG:-$TAG}"            # with SKIP_PRETRAIN: a new SFT tag keeps the earlier SFT checkpoint of $TAG

[ -n "${VIRTUAL_ENV:-}" ] || source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
mkdir -p results experiments

# --- Plan: the pretraining fills what the baseline SFT leaves of PROXY_FLOPS (same formulas as plan_budget) -------
read -r ITERS BATCH < <(python - "$DEPTH" "$PROXY_FLOPS" "$PLAN_SFT_STEPS" "$SFT_BATCH" <<'EOF'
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
if [ -n "$PRETRAIN_BATCH" ] && [ "$PRETRAIN_BATCH" != "$BATCH" ]; then
    ITERS=$(( (ITERS * BATCH + PRETRAIN_BATCH / 2) / PRETRAIN_BATCH ))
    BATCH=$PRETRAIN_BATCH
    NOTES="${NOTES:+$NOTES; }batch=$BATCH (ablation)"
fi
echo "[$TAG] mixture=$MIXTURE depth=$DEPTH budget=$PROXY_FLOPS (SFT reserved: $PLAN_SFT_STEPS x $SFT_BATCH) -> base_train --num-iterations $ITERS --batch-size $BATCH"
if [ -n "${PLAN_ONLY:-}" ]; then exit 0; fi

# --- Pretraining -----------------------------------------------------------------------------------------------
if [ -z "$SKIP_PRETRAIN" ]; then
$LAUNCH scripts.base_train $SEP \
    --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
    --mixture="$MIXTURE" \
    --num-iterations=$ITERS --batch-size=$BATCH \
    --device-batch-size=$DEVICE_BATCH --eval-every=1000 \
    --model-tag=$TAG --run=$WANDB_RUN
fi

# --- Baseline SFT (fixed steps and batch) ------------------------------------------------------------------------
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="$SFT_MIXTURE" \
    --num-iterations=$SFT_STEPS --batch-size=$SFT_BATCH \
    --device-batch-size=$DEVICE_BATCH --val-every=-1 \
    --run=$WANDB_RUN

# --- Evaluation ----------------------------------------------------------------------------------------------------
python -m scripts.evaluate --model sft:$SFT_TAG --output results/$SFT_TAG.json --save-outputs results/$SFT_TAG.outputs.jsonl
[ -f results/$TAG.bpb.json ] || python -m analysis.eval_bpb --model-tag $TAG --sources "$BPB_SOURCES" --output results/$TAG.bpb.json

# --- One row in the shared table -------------------------------------------------------------------------------
python -m analysis.append_result --tag $SFT_TAG --question "$QUESTION" --mixture "$MIXTURE" --depth $DEPTH \
    --eval results/$SFT_TAG.json --bpb results/$TAG.bpb.json --csv experiments/results.csv --notes "$NOTES"
