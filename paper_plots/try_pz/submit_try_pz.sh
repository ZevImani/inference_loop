#!/bin/bash
#SBATCH -c 1                        # Number of cores
#SBATCH -t 0-03:00                  # Runtime D-HH:MM
#SBATCH -p iaifi_gpu                # Partition
#SBATCH --mem=16G                   # Memory
#SBATCH -o try_pz_%j.log           # STDOUT + STDERR log
#SBATCH --gres=gpu:1                # Request 1 GPU
#SBATCH --signal=SIGTERM@60         # Graceful shutdown before timeout

## Run pz gradient inference on datasets A, B, C
## Outputs go to paper_plots/try_pz/results/

conda run -n ldm python3 -u run_pz_inference.py
