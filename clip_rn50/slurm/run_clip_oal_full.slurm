#!/bin/bash
# Full ImageNet-9 OAL run: all 4,050 foregrounds under each of three variants.

#SBATCH --job-name=rn50-in9-oal-full
#SBATCH --partition=htc
#SBATCH --qos=htc
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --output=clip_rn50/logs/rn50-in9-oal-full-%j.out
#SBATCH --error=clip_rn50/logs/rn50-in9-oal-full-%j.err

set -euo pipefail

: "${DATA_ROOT:?Submit with DATA_ROOT=/path/to/bg_challenge}"

REPO_DIR="${REPO_DIR:-/scratch/$USER/cows-at-the-beach}"
cd "$REPO_DIR"
mkdir -p clip_rn50/logs clip_rn50/results/oal_full

module load mamba/latest
source activate clip-in9
export HF_HOME="${HF_HOME:-$REPO_DIR/clip_rn50/cache/huggingface}"

"$HOME/.conda/envs/clip-in9/bin/python" clip_rn50/src/evaluate_clip_oal.py \
  --data-root "$DATA_ROOT" \
  --variants original,mixed_same,mixed_rand \
  --mask-variant fg_mask \
  --output-dir clip_rn50/results/oal_full \
  --full-dataset \
  --model-name RN50-quickgelu \
  --pretrained openai \
  --cam-target predicted \
  --save-examples 3
