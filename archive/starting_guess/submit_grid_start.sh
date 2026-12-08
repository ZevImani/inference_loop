#!/bin/bash
#SBATCH -c 1                            # Number of cores
#SBATCH -t 0-10:00                      # Runtime D-HH:MM  (10 h covers 3 events × 6×6 grid + 25 random)
#SBATCH -p iaifi_gpu                    # Partition
#SBATCH --mem=12G                       # Memory (LDM ~6 GB VRAM + overhead)
#SBATCH --gres=gpu:1                    # 1 GPU
#SBATCH -o starting_guess/logs/grid_start_%j.log   # stdout + stderr
#SBATCH --signal=SIGTERM@60             # Clean shutdown 60 s before time limit

# Usage:
#   sbatch starting_guess/submit_grid_start.sh                         # defaults
#   sbatch starting_guess/submit_grid_start.sh --n-events 5            # 5 events (~15 h → adjust -t)
#   sbatch starting_guess/submit_grid_start.sh --n-grid 8 --n-random 40
#   sbatch starting_guess/submit_grid_start.sh --event-offset 3        # resume from event 3
#
# Runtime guide (2-track, batch_size=32, 39 iterations):
#   ~1.5 min/run  ×  (N_GRID² × 2 tracks + N_RANDOM) runs/event
#   Default (N_GRID=6, N_RANDOM=25):  97 runs/event × 1.5 min ≈ 2.5 h/event
#   3 events ≈ 7.5 h  →  10 h requested
#   5 events ≈ 12.5 h →  change -t to 0-14:00

set -euo pipefail

mkdir -p starting_guess/logs

echo "===================================================================="
echo "Job ID      : $SLURM_JOB_ID"
echo "Node        : $SLURMD_NODENAME"
echo "Start time  : $(date)"
echo "Working dir : $(pwd)"
echo "Args        : $*"
echo "===================================================================="

# Must run from inference_loop root so relative imports work
cd /n/home11/zimani/inference_loop

conda run -n ldm python3 -u starting_guess/grid_start_search.py "$@"

echo "===================================================================="
echo "Finished    : $(date)"
echo "===================================================================="
