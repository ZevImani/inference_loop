#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-02:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/paper_plots/timing_tests/logs/log_time_inference_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Inference-step timing benchmark (time_inference.py), then the timing figure.
#   presets : full 40-iteration runs of the study configurations (default, sw, constant / step / lr
#             renoise, scaled DDIM steps, combined) on val events 0 1 2, with the per-stage breakdown
#   sweep   : constant renoise with scale_steps at fracs 0.8 0.5 0.3 0.1, EMD and SW
#   plus a loss-only microbenchmark and the LDM load / initial-image costs
# Expect ~30-40 min (8 presets x 3 events x 40 steps at ~1-3 s/step, plus the sweep).
# Timings depend on the GPU: the log's first line records which one the job landed on.
# Extra arguments are passed through to time_inference.py, e.g.
#   sbatch submit_time_inference.sh --presets default combined --events 0 --n_iterations 10 --skip_sweep
# Writes results/timings_<timestamp>.json and plot_timing_results.png next to this script.

cd /n/home11/zimani/inference_loop/paper_plots/timing_tests

echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "args: $*"

START=$(date +%s)

conda run --no-capture-output -n ldm python3 -u time_inference.py "$@" || exit 1

END=$(date +%s)
ELAPSED=$(( END - START ))
printf "time_inference.py done in %dh %02dm %02ds\n\n" \
    $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))

conda run --no-capture-output -n ldm python3 -u plot_timing_results.py
