#!/bin/bash
# Build shared pretraining datasets (finemath, codeparrot, fineweb_extra) on Kuma and open read ACLs
# for teammates (yuhuang, shito). Builds finemath + codeparrot first so Q1 mix runs can start ASAP.
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch runs/kuma_prepare_data.sbatch
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=prep_data
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
export PYTHONUNBUFFERED=1

CONFIG="${CONFIG:-configs/data/shared.json}"
WORKERS="${WORKERS:-15}"

open_acl() {
    for u in yuhuang shito; do
        setfacl -m "u:${u}:rx" "/scratch/$USER" "$NANOCHAT_BASE_DIR" "$NANOCHAT_BASE_DIR/data"
        for d in finemath codeparrot fineweb_extra; do
            if [ -d "$NANOCHAT_BASE_DIR/data/$d" ] && [ ! -L "$NANOCHAT_BASE_DIR/data/$d" ]; then
                setfacl -R -m "u:${u}:rX,d:u:${u}:rX" "$NANOCHAT_BASE_DIR/data/$d"
            fi
        done
    done
}

echo "job $SLURM_JOB_ID on $(hostname) | base=$NANOCHAT_BASE_DIR | config=$CONFIG | workers=$WORKERS"
mkdir -p "$NANOCHAT_BASE_DIR/data"

echo "=== Stage 1: finemath (20 shards) + codeparrot (10 shards) ==="
python -m scripts.prepare_data --config "$CONFIG" --only finemath,codeparrot --num-workers "$WORKERS"

echo "=== Verifying val/ content_sha256 matches Shu's reference val splits ==="
python - <<'EOF'
import json, os
base = os.environ["NANOCHAT_BASE_DIR"]
for src in ("finemath", "codeparrot"):
    mine = json.load(open(f"{base}/data/{src}/manifest.json"))
    shus = json.load(open(f"/scratch/shito/nanochat/data/{src}/manifest.json"))
    my_val = next(o["content_sha256"] for o in mine["outputs"] if o["file"] == "val/part_00000.parquet")
    shu_val = next(o["content_sha256"] for o in shus["outputs"] if o["file"] == "val/part_00000.parquet")
    status = "MATCH" if my_val == shu_val else "MISMATCH"
    print(f"[{src}] val content_sha256: {status} (mine={my_val[:12]}, shu={shu_val[:12]})")
    assert my_val == shu_val, f"val split mismatch for {src}!"
EOF

open_acl
echo "=== Stage 1 complete and ACLs opened for yuhuang & shito ==="

echo "=== Stage 2: fineweb_extra (8 shards) ==="
python -m scripts.prepare_data --config "$CONFIG" --only fineweb_extra --num-workers "$WORKERS"

open_acl
echo "=== All shared datasets built and readable ==="
