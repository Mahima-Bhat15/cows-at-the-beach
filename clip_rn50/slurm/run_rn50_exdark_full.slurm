#!/bin/bash
# RN50 on the team's shared 2,531-image ExDark OAL set and exact 600-image
# deletion set. EXDARK_PROJECT_ROOT must contain Sahana's processed data.

#SBATCH --job-name=rn50-exdark
#SBATCH --partition=htc
#SBATCH --qos=htc
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus=1
#SBATCH --output=clip_rn50/logs/rn50-exdark-%j.out
#SBATCH --error=clip_rn50/logs/rn50-exdark-%j.err

set -euo pipefail

: "${EXDARK_PROJECT_ROOT:?Set this to the processed ExDark project directory}"

REPO_DIR="${REPO_DIR:-/scratch/$USER/cows-at-the-beach}"
RUN_DIR="$REPO_DIR/clip_rn50/results/exdark/attribution/full"
cd "$REPO_DIR"
mkdir -p clip_rn50/logs "$RUN_DIR"

module load mamba/latest
source activate clip-in9
export EXDARK_PROJECT_ROOT
export HF_HOME="${HF_HOME:-$REPO_DIR/clip_rn50/cache/huggingface}"

test -f "$EXDARK_PROJECT_ROOT/data/exdark/processed/metadata/exdark_images.csv"
test -f "$EXDARK_PROJECT_ROOT/data/exdark/processed/masks_clip224/testing_masks.npz"
test -f results/clip_vitb16/exdark_context/context_ablation.csv
test -f llava/exdark_deletion/deletion_long.csv

"$HOME/.conda/envs/clip-in9/bin/python" clip_rn50/src/run_rn50_exdark_attribution.py \
  --output-dir "$RUN_DIR" \
  --manifest results/clip_vitb16/exdark_context/context_ablation.csv \
  --batch-size 16 \
  --prompts single

"$HOME/.conda/envs/clip-in9/bin/python" clip_rn50/src/compute_rn50_exdark_oal.py \
  --run-dir "$RUN_DIR"

"$HOME/.conda/envs/clip-in9/bin/python" clip_rn50/src/deletion_rn50_exdark.py \
  --run-dir "$RUN_DIR" \
  --manifest llava/exdark_deletion/deletion_long.csv \
  --batch-size 32 \
  --prompts single \
  --fill blur

"$HOME/.conda/envs/clip-in9/bin/python" clip_rn50/src/deletion_rn50_exdark.py \
  --run-dir "$RUN_DIR" \
  --manifest llava/exdark_deletion/deletion_long.csv \
  --batch-size 32 \
  --prompts single \
  --fill mean

echo "RN50 ExDark pipeline completed at $(date)"
