#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-01:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=16G
#SBATCH -o pz_reco_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

cd /n/home11/zimani/inference_loop/paper_plots/try_pz
conda run -n ldm python3 -u test_pz_reco.py
