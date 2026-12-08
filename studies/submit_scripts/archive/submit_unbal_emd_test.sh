#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-06:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_unbal_emd_test_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# Single-track inference test using unbalanced Sinkhorn EMD loss.
# Loss defaults: reg=0.05 (blur), reg_m=0.5 (reach); override with
#   inference.loss.kwargs.reg=... inference.loss.kwargs.reg_m=...
# Outputs land in studies/results/<RUN_NAME>/

cd /n/home11/zimani/inference_loop

N_EVENTS=100
N_ITER=39
RUN_NAME="unbal_emd_test"

conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c val \
    n_events=$N_EVENTS \
    inference.n_iterations=$N_ITER \
    run_name=$RUN_NAME \
    inference.sampling.batch_size=32 \
    inference.loss.name=unbal_emd
