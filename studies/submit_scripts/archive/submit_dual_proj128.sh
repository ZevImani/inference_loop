#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-16:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_dual_proj128_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# Dual-projection (xy + xz fit) inference on 128 events from edep_protons64_xy_xz,
# default configs/inference/default.yaml (~8 h: two generator passes per step).
# sbatch studies/submit_scripts/submit_dual_proj128.sh

cd /n/home11/zimani/inference_loop

N_EVENTS=128
RUN_NAME="dual_proj128_default"

conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c dual_proj \
    n_events=$N_EVENTS \
    run_name=$RUN_NAME
