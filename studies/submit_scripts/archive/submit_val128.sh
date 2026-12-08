#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-08:00
#SBATCH -p gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_val128_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# 1-track inference on 128 val-set events (edep_protons64_v2/edep_val).
# sbatch studies/submit_scripts/submit_val128.sh

cd /n/home11/zimani/inference_loop

N_EVENTS=128
RUN_NAME="val128_default"

conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c val \
    n_events=$N_EVENTS \
    run_name=$RUN_NAME
