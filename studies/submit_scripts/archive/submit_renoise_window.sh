#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-03:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=4G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_renoise_window_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-49%8
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Renoise-window study: vary the start and end of the step renoise schedule
# (formerly submit_val128_renoise_window.sh / submit_kinked64_renoise_window.sh).
#   frac = end + (start - end) * clip(|Δp| / 50 MeV, 0, 1)
# with |Δp| the size of the last optimizer update, so `start` is used while the optimizer
# takes big steps and `end` once its steps shrink. Everything else is the current
# configs/inference/default.yaml (sw loss, min_distance null -> 0.14, scaled DDIM steps, min 2).
#   tasks  0-24 : val128   -> studies/results/val128_renoise_window/<TAG>/
#   tasks 25-49 : kinked64 -> studies/results/kinked64_renoise_window/<TAG>/
# Within each dataset (i = task mod 25):
#   i = 0-23 : start = 1.0, 0.9, ..., 0.3  x  end = 0.1, 0.2, 0.3   (tag sSS_eEE, SS/EE = x10)
#              start=0.3, end=0.3 is a constant 0.3 schedule
#              s10_e01 is the current default
#   i = 24   : norenoise (renoise.frac=0), same loss/threshold, as the reference
# One array task per run, at most 8 on GPUs at once. Expect ~35 min-2 h per val128 run and
# ~25-65 min per kinked64 run (64 top-kink events, which rarely stop early). Per step
# (paper_plots/timing_tests, SW, A100): ~0.95 s with no renoise, ~0.85 s at frac 0.8, ~0.56 s at 0.5,
# ~0.37 s at 0.3, ~0.18 s at 0.1; plus ~11 s/event of plots. Slowest task is val128 norenoise: worst
# case (no early stop) ~60 s/event -> ~2.2 h, hence -t 3h.
# --mem: host RSS peaks at 3.1 GB while loading the LDM, ~2.2 GB during inference
# (paper_plots/memory_tests); GPU ~9.8 GB.
# A finished run is skipped. Plot once all tasks finish (CPU, fine on a login node):
#   python studies/study_scripts/plot_renoise_window.py studies/results/val128_renoise_window
#   python studies/study_scripts/plot_renoise_window.py studies/results/kinked64_renoise_window

cd /n/home11/zimani/inference_loop

SEED=0
STARTS=(1.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3)
ENDS=(0.1 0.2 0.3)
N_PER=$(( ${#STARTS[@]} * ${#ENDS[@]} + 1 ))

if [ $SLURM_ARRAY_TASK_ID -lt $N_PER ]; then
    STUDY=val;    N_EVENTS=128; ROOT=val128_renoise_window
else
    STUDY=kinked; N_EVENTS=64;  ROOT=kinked64_renoise_window
fi

i=$(( SLURM_ARRAY_TASK_ID % N_PER ))
if [ $i -lt $(( ${#STARTS[@]} * ${#ENDS[@]} )) ]; then
    START_FRAC=${STARTS[$(( i / ${#ENDS[@]} ))]}
    END_FRAC=${ENDS[$(( i % ${#ENDS[@]} ))]}
    TAG=$(printf "s%02d_e%02d" $(echo "$START_FRAC * 10 / 1" | bc) $(echo "$END_FRAC * 10 / 1" | bc))
    OVERRIDES="inference.renoise.schedule=step inference.renoise.frac=$START_FRAC inference.renoise.min=$END_FRAC"
else
    TAG=norenoise
    OVERRIDES="inference.renoise.frac=0"
fi
RUN_DIR=studies/results/$ROOT/$TAG

echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

if [ -f $RUN_DIR/summary/eval.npz ]; then
    echo "$ROOT/$TAG already finished, skipping"
    exit 0
fi

echo "========================================"
echo "$ROOT/$TAG  :  $OVERRIDES"
echo "========================================"

T0=$(date +%s)

conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c $STUDY \
    n_events=$N_EVENTS \
    seed=$SEED \
    run_name=$ROOT/$TAG \
    $OVERRIDES

ELAPSED=$(( $(date +%s) - T0 ))
echo "$ELAPSED s  (run_study.py wall time incl. model load, $N_EVENTS events)" > $RUN_DIR/wall_time.txt
printf "%s done in %dh %02dm %02ds  (%.1f s/event incl. model load)\n\n" \
    $ROOT/$TAG \
    $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 )) \
    $(echo "$ELAPSED / $N_EVENTS" | bc -l)

# Re-score final images with Sinkhorn EMD as well as SW (summary/eval.npz)
conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py --eval $RUN_DIR
