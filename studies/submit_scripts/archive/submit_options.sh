#!/bin/bash
#SBATCH -c 1
#SBATCH -t 1-00:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_options_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Study of the new inference options, one change at a time (5 runs, back to back on one GPU
# so the timings are comparable; formerly submit_val128_options.sh / submit_kinked64_options.sh):
#   task 0 : val128   (128 events)                  -> studies/results/val128_options/<TAG>/   ~5-8 h
#   task 1 : kinked64 (64 events, top-64 kink score) -> studies/results/kinked64_options/<TAG>/ ~6-9 h
# Runs:
#   default               EMD, no renoise                        (baseline for sw)
#   sw                    sliced Wasserstein loss, no renoise
#   renoise_const         constant renoise 0.4                   (baseline for the next two)
#   renoise_step          dynamic renoise from the last |Δp|: 0.4 at |Δp| >= step_ref, down to 0.1
#   renoise_const_scaled  constant renoise 0.4 with ~10*0.4 -> 5 DDIM steps (same step spacing)
# Same seed and events for every run. Runs that already have summary/eval.npz are skipped, so
# resubmitting after a timeout picks up where the job stopped (the interrupted run restarts from scratch).
#
# SW runs on a different scale from the Sinkhorn EMD, so its early-stop threshold is 0.20: on past
# val128/kinked64 final images, SW < 0.20 picks out the same fraction of events as EMD < 0.05;
# every run's final image is then re-scored with the same Sinkhorn EMD (summary/eval.npz).
# Per-event infer() time lands in summary/summary.npz (elapsed); the whole run time in wall_time.txt.
#
# Each task ends by writing comparison.txt and plot_options_comparison.png into its root. To redo the
# comparison by hand (login node is fine):
#   conda run -n ldm python studies/study_scripts/compare_options.py studies/results/val128_options
# Follow-up: submit_combined.sh.

cd /n/home11/zimani/inference_loop

SEED=0
case $SLURM_ARRAY_TASK_ID in
    0) STUDY=val;    N_EVENTS=128; ROOT=val128_options ;;
    1) STUDY=kinked; N_EVENTS=64;  ROOT=kinked64_options ;;
esac

TAGS=(default sw renoise_const renoise_step renoise_const_scaled)
OVERRIDES=(
    "inference.renoise.frac=0.0"
    "inference.renoise.frac=0.0 inference.loss.name=sw inference.min_distance=0.20"
    "inference.renoise.frac=0.4 inference.renoise.schedule=constant"
    "inference.renoise.frac=0.4 inference.renoise.schedule=step inference.renoise.min=0.1 inference.renoise.step_ref=50"
    "inference.renoise.frac=0.4 inference.renoise.schedule=constant inference.renoise.scale_steps=true inference.renoise.min_steps=2"
)

echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

for i in "${!TAGS[@]}"; do
    TAG=${TAGS[$i]}
    RUN_DIR=studies/results/$ROOT/$TAG

    if [ -f $RUN_DIR/summary/eval.npz ]; then
        echo "$TAG already finished, skipping"
        continue
    fi

    echo "========================================"
    echo "$TAG  :  ${OVERRIDES[$i]}"
    echo "========================================"

    START=$(date +%s)

    conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c $STUDY \
        n_events=$N_EVENTS \
        seed=$SEED \
        run_name=$ROOT/$TAG \
        ${OVERRIDES[$i]}

    END=$(date +%s)
    ELAPSED=$(( END - START ))
    echo "$ELAPSED s  (run_study.py wall time incl. model load, $N_EVENTS events)" > $RUN_DIR/wall_time.txt
    printf "%s done in %dh %02dm %02ds  (%.1f s/event incl. model load)\n\n" \
        $TAG \
        $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 )) \
        $(echo "$ELAPSED / $N_EVENTS" | bc -l)

    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py --eval $RUN_DIR
done

conda run --no-capture-output -n ldm python3 -u studies/study_scripts/compare_options.py studies/results/$ROOT
