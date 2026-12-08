#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --job-name=baseline
#SBATCH --output=baseline-%j.log

set -e

source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat

bash runs/baseline.sh

 
