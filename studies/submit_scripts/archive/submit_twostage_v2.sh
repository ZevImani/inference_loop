#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-04:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_twostage_v2_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# Two-stage pz inference (power-law pmag init + balanced→unbalanced EMD).
# Outputs land in studies/results/twostage_v2_pz/

cd /n/home11/zimani/inference_loop

N_EVENTS=100
RUN_NAME="twostage_v2_pz"

START=$(date +%s)

conda run --no-capture-output -n ldm python3 -u studies/run_pz_twostage_v2.py \
    --n_events   $N_EVENTS \
    --run_name   $RUN_NAME \
    --dataset    /n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val

END=$(date +%s)
ELAPSED=$(( END - START ))
printf "\nElapsed time: %dh %02dm %02ds\n" \
    $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))
