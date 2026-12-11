#!/bin/bash
# =============================================================================
# CS-433 Project 2: experiment runner that rebuilds our submitted model from scratch.
#
#   tokenizer (FineWeb, fixed)  ->  pretrain d14 on FineWeb/FineMath/CodeParrot 10/60/30 (2.88e18 FLOPs)
#   ->  SFT 200 steps on TinyGSM/math/code 35/55/10 (1.19e17 FLOPs)  ->  package
#
# Total: 3.000e18 FLOPs (99.99% of B). Validation score of the submitted run: 27.39 (math 30.69 / code 24.10).
#
#   bash runs/experiment.sh              # 1 GPU
#   NPROC=4 bash runs/experiment.sh      # 4 GPUs on one node (same FLOPs and recipe, ~4x faster)
#
# Pretraining and SFT must use the same NPROC: the optimizer state is sharded per GPU and SFT warm-starts from it.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
DEVICE_BATCH="${DEVICE_BATCH:-16}"     # micro-batch per GPU: only changes gradient accumulation, not the result
TAG="${TAG:-d14_mix106030}"            # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-d14_mix106030_sft}" # tag of the SFT checkpoint (the submitted model)
mkdir -p "$NANOCHAT_BASE_DIR" results

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Step 1: data (standard pipeline: dedup + decontamination + manifests; no budget, C_data = 0)
# Pretraining sources (configs/data/shared.json): fineweb (4 shards, unchanged: the tokenizer is trained on it),
# finemath (20 shards, ~10.5B chars), codeparrot (all 10 shards, ~4.9B chars); fineweb_extra is built but unused.
# The 2.53B pretraining tokens at 10/60/30 take ~1.5B FineMath, ~0.76B CodeParrot and ~0.25B FineWeb tokens:
# FineWeb and CodeParrot stay in their first epoch; FineMath starts a second epoch at step ~4274 (88.6%), so the
# last ~0.17B FineMath tokens (~11%) are repeats.
python -m scripts.prepare_data --config configs/data/shared.json
# SFT sources (configs/data/transfer.json): GSM8K, MBPP, Magicoder (all), TinyGSM (21K), MetaMathQA (50K) and
# SmolTalk (46K, not used by the final recipe); its fineweb entry is the same as above and is skipped as built.
python -m scripts.prepare_data --config configs/data/transfer.json

# Step 2: tokenizer (fixed: BPE, 32K vocab, ~2B characters of fineweb; CPU, free)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Step 3: pretraining (C_pretrain = 2.880e18 FLOPs, 96.0% of B)
# Model size from the Q1 iso-FLOP sweeps (3e17 and 1e18, FineWeb and the 10/60/30 mix): the optimal size grows as
# C^0.56-0.63 and extrapolates to ~180-220M parameters at 2.9e18 -> d14 (164M scaling params, width 896).
# Mixture from the Q2 proxies (d8 @ 3e17): 10% FineWeb / 60% FineMath / 30% CodeParrot was best (10.16).
# Length from plan_budget: d14, with 200 SFT steps x 512 sequences reserved, filling the rest of B:
#   4821 steps x 512 sequences x 1024 tokens = 2.53B tokens (15.4 tokens/param), 1.1395e9 FLOPs/token.
$LAUNCH scripts.base_train $SEP \
    --depth=14 --max-seq-len=1024 --window-pattern=L \
    --mixture="fineweb:0.1,finemath:0.6,codeparrot:0.3" \
    --num-iterations=4821 --batch-size=512 \
    --device-batch-size=$DEVICE_BATCH --eval-every=1000 \
    --model-tag=$TAG --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Step 4: SFT (C_SFT = 1.195e17 FLOPs, 4.0% of B)
# The exact command of the submitted run (Q3 recipe: 35% TinyGSM / 55% math / 10% code, with the 3x "large"
# candidate pool so that all 200 steps stay within one pass over the mixture).
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="tinygsm:10.5,gsm8k:6.068301,metamathqa:6.068301,mbpp:2.188716,magicoder:1.641537" \
    --num-iterations=200 --batch-size=512 \
    --device-batch-size=$DEVICE_BATCH --val-every=-1 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Step 5: RL: not used (C_RL = 0)

# Step 6: evaluation on the validation suite (greedy decoding) + full budget report
python -m scripts.evaluate --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# Step 7: package the submission (then fill in how_used and notes in submission/data_card.json)
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/experiment.sh --out submission/
