#!/bin/bash
#SBATCH -c 1                        # Number of cores
#SBATCH -t 0-08:00                  # Runtime D-HH:MM  (11 losses × 10 events × ~3 min ≈ 6 h)
#SBATCH -p iaifi_gpu                # Partition
#SBATCH --mem=16G                   # Memory (geomloss Sinkhorn is memory-hungry)
#SBATCH -o loss_test_%j.log         # STDOUT + STDERR, %j = job id
#SBATCH --gres=gpu:1                # One GPU
#SBATCH --signal=SIGTERM@60         # Graceful shutdown 60 s before time limit

## Loss-function comparison on the hard 2-track event dataset.
## Results land in inference_loop/loss_testing/results/
##
## Adjust --n_events and --n_iter to taste:
##   10 events / 30 iter  ≈ 6 h  (safe within the 8 h limit)
##   43 events / 30 iter  ≈ 24 h (needs -t 1-02:00 and a longer-running partition)

cd /n/home11/zimani/inference_loop

conda run -n ldm python3 -u loss_testing/test_losses.py \
    --n_events 10   \
    --n_iter   30   \
    --batch_size 16 \
    --event_start 0
