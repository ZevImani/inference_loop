#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-04:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=16G
#SBATCH -o log_loss_volume_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

cd /n/home11/zimani/inference_loop/pz_degeneracy/pz_loss_surface

conda run -n ldm python3 -u compute_loss_volume.py \
    --batch          0   \
    --event          53  \
    --p-min          300 \
    --p-max          450 \
    --step           10  \
    --n-avg          1   \
    --ddim-steps     15  \
    --gen-batch-size 32
