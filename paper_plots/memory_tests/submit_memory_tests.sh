#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-03:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=16G
#SBATCH -o /n/home11/zimani/inference_loop/paper_plots/memory_tests/logs/log_memory_tests_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Memory benchmark (memory_tests.py), then the memory figure.
# Each configuration runs the study code path (run_study.py: load LDM, infer() per event, plots,
# summary) in its own subprocess, recording host RSS (what --mem limits) and GPU memory per phase:
#   baseline, save_plots off / no GIF, batch_size 8 16 64, no renoise, 20 DDIM steps, newton_pz,
#   EMD loss, 2-track, dual projection, mmap checkpoint load, malloc_trim, and a 15-event leak check.
# --mem is generous on purpose so a large configuration is measured rather than killed.
# Expect ~1-1.5 h (14 configs x 3 events x 40 iterations, plus 15 events for the leak check).
# Extra arguments are passed through to memory_tests.py, e.g.
#   sbatch submit_memory_tests.sh --configs baseline no_plots batch_64 --n_events 2 --n_iterations 10
# Writes results/memory_<timestamp>.json and plot_memory_results.png next to this script.
# Compare with what Slurm saw: sacct -j <jobid> --format=JobID,ReqMem,MaxRSS,Elapsed

cd /n/home11/zimani/inference_loop/paper_plots/memory_tests

echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)"
echo "args: $*"

START=$(date +%s)

conda run --no-capture-output -n ldm python3 -u memory_tests.py "$@" || exit 1

END=$(date +%s)
ELAPSED=$(( END - START ))
printf "memory_tests.py done in %dh %02dm %02ds\n\n" \
    $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))

conda run --no-capture-output -n ldm python3 -u plot_memory_results.py
