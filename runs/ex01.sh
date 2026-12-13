#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: the BASELINE, and an example of an EXPERIMENT RUNNER.
#
#   tokenizer (FineWeb)  ->  pretrain d12 on FineWeb (~1.0e18 FLOPs)
#   ->  SFT on GSM8K + MBPP + TinyGSM + a bit of SmolTalk  ->  greedy decoding
#
# Total: 35% of the 3e18 FLOP budget. Measured on 1xA100-80GB: pretraining 99 min, SFT 3 min,
# evaluation 1 min (the official greedy decoding). Validation score: 8.87 (runs differ by a few points).
#
# Your submission needs a runner like this one: cp runs/baseline.sh runs/experiment.sh, then change the data config,
# mixtures and training stages to your recipe. It must rebuild your model from scratch, end to end, without manual steps.
#
#   bash runs/baseline.sh                       # 1 GPU
#   NPROC=4 bash runs/baseline.sh               # 4 GPUs on one node
#   WANDB_RUN=baseline bash runs/baseline.sh    # with wandb logging (run `wandb login` first)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="d12_baseline"
SFT_TAG="${SFT_TAG:?Specify SFT_TAG}"
MIXTURE="${MIXTURE:?Specify MIXTURE}"
SFT_STEPS="${SFT_STEPS:?Specify SFT_STEPS}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi


# -----------------------------------------------------------------------------
# SFT: math (GSM8K train, with calculator tool calls), code (MBPP train, ~20K TinyGSM Python solutions),
# and a bit of general chat
$LAUNCH scripts.chat_sft $SEP \
    --source=base \
    --model-tag=$TAG --model-step=2520 \
    --output-tag=$SFT_TAG \
    --mixture="$MIXTURE" \
    --num-iterations=$SFT_STEPS \
    --batch-size=512 \
    --device-batch-size=16 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN
# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
mkdir -p results
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json --save-outputs results/${SFT_TAG}_outputs.jsonl
