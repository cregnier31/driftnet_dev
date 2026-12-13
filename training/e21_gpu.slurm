#!/bin/bash
#SBATCH --partition=training-small
#SBATCH --job-name=e21_gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=e21_gpu_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
hostname
nvidia-smi
python -u - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
m=torch.nn.Conv2d(64,64,3,padding=1).cuda()
x=torch.randn(4,64,32,32,device="cuda")
m(x).square().mean().backward()
torch.cuda.synchronize()
print("CUDA convolution/backward passed",flush=True)
PY
python -u training/benchmark.py \
    --config training/config_e11_driftnet2025.yaml \
    --adt-mode combined --adt-root training/cache_aviso --geo-root training/cache_geostrophic --method paper2025 --width 64 --loss paper2025_normalized --scale 25 \
    --selection objective --days 6 --epochs "${EPOCHS:-100}" \
    --device cuda --batch-size 4 --log-every 20 \
    --seed 42 --lr 0.0005 --scheduler plateau --lr-factor 0.5 \
    --lr-patience 10 --lr-threshold 0.001 --min-lr 0.000001 \
    --output "training/runs/e21_gpu_${SLURM_JOB_ID}" "$@"
