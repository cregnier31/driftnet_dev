#!/bin/bash
#SBATCH --partition=training-small
#SBATCH --job-name=e38_gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=e38_gpu_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
RUN="${RUN:-training/runs/e34b_gpu_49270}"
SPLIT="${SPLIT:-val}"
OUT="training/runs/e38_${SPLIT}_${SLURM_JOB_ID}"
python -u training/evaluate_probabilistic.py --run "$RUN" --split "$SPLIT" --device cuda --output "$OUT" "$@"
python -u training/plot_probability_maps.py --run "$OUT"
