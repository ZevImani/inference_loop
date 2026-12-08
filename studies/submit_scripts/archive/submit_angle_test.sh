#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-05:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_angle_test_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# 2-track inference over N events sampled uniformly across the angle range.
# Edit the variables below, then (from anywhere): sbatch studies/submit_scripts/submit_angle_test.sh

cd /n/home11/zimani/inference_loop

N_EVENTS=100
ANGLE_MIN=0
ANGLE_MAX=25
RUN_NAME="angle_test_${ANGLE_MIN}to${ANGLE_MAX}deg"
N_ITER=39
LOSS=emd

conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c angles \
    n_events=$N_EVENTS \
    data.angle_min=$ANGLE_MIN \
    data.angle_max=$ANGLE_MAX \
    run_name=$RUN_NAME \
    inference.n_iterations=$N_ITER \
    inference.loss.name=$LOSS
