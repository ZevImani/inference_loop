#!/bin/bash
#SBATCH -J pe_vs_photon_256
#SBATCH -c 3
#SBATCH -t 0-05:50
#SBATCH -p iaifi_gpu
#SBATCH --mem=9G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_pe_vs_photon_256_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# γ vs p+e hypothesis test on 256 energy-matched pairs, two seeds (ROADMAP P9): the paper-size version of
# the SW1 arm of submit_pe_vs_photon.sh EVSET=ematched (job 829433: 64 co-linear pairs, one seed, AUC 0.84
# [0.77, 0.91]). Everything that defines the test is as in that job, fixed before any new result:
#   fits      SW1 (shape only), 40 steps, B 32, renoise.min 0.1 (the default then), min_distance 0
#   score     SW1 best of 64 fresh samples at each fit's best momenta; ΔL = L(γ) − L(p+e)
#   matching  deposit within 5%, then the SW1-nearest photon, each used once
# New events: 256 co-linear p+e (< 10°, deposit <= 85 MeV; pe_val_ematched256.npz), none in the earlier sets,
# and 256 newly simulated photons (pe_photon_matches_ematched256.npz). The photon pool is ~9x larger than
# before, so the look-alikes are closer and the AUC isn't expected to equal 0.84: don't pool the two sets.
#
# Step 1, submit_photon_match_pool.sh (CPU), makes the photon file; this script stops if it is missing.
#
# Array task S = seed S, on one A100:
#   pe_sw_pe256_hpe, pe_sw_g256_hpe    p+e hypothesis (two LDMs)     on the p+e events / the photons
#   pe_sw_pe256_hg,  pe_sw_g256_hg     photon hypothesis (one LDM)
# filed under studies/results/pe_vs_photon_ematched256_seed<S>/. Each run is rescored in its own slot right
# after its fit (hypothesis_rescore.py --B 64 --seed 1000+S). Once both tasks end, a short CPU job writes,
# per seed, studies/study_plots/pe_vs_photon/ematched256_seed<S>/ (pe_vs_photon_report.py) and
# dedx_ematched256_seed<S>/ (dedx_benchmark.py: the conventional dE/dx scores on the same events).
#
# Packing: 3 runs at a time. The two p+e fits take a slot each, and the two photon fits, half as long, share
# the third, so all slots end together. (Job 829433 started all 4 at once; its last p+e fit then ran alone
# for 40 min with 4 cores allocated, and the job used 61% of its CPU time.)
# Time, modeled from job 829433 (p+e 46, γ 22 s/event alone; ~2.1x the throughput of one run when 3-4 are packed):
#   fits 256 x 2 x (46 + 22) s / 2.1 = 4.6 h (p+e slots 4.7 h, photon slot 4.5 h); rescores (6 min for p+e,
#   2 min for γ per 128 events alone) ~17 min in a p+e slot; loads and staggering ~5 min -> ~5.05 h.
#   -t 5:50 = 1.15x. ~10 GPU-h for the two seeds.
# Memory: 8.0 GiB MaxRSS with 4 runs in job 829433; one photon run fewer here (~2 GiB) -> ~6-7 GiB; 9G leaves
#   room for the LDM loads (jobs 2296816 and 2296830 were OOM-killed at load with 2 GiB per run).
# GPU memory: 2 x 17.1 + 9.3 GiB + contexts = ~46 GiB (iaifi_gpu has A100-80GB only).
# Disk: PACK_EVENTS=0 (the rescore and the paper figure read events/): 8 runs x ~65 MB = ~0.5 GB of home quota
#   (39 GB free on 2026-12-16).
#
# Submit (both steps; keep to 2-3 GPUs at a time):
#   J=$(sbatch --parsable studies/submit_scripts/submit_photon_match_pool.sh)
#   sbatch --dependency=afterok:$J studies/submit_scripts/submit_pe_vs_photon_256.sh
# One GPU at a time: add --array=0-1%1. One seed: --array=0.
# List the runs without running anything:  DRY_RUN=1 bash studies/submit_scripts/submit_pe_vs_photon_256.sh
# Resubmit the same command after a timeout: finished fits and rescores are skipped.
# Check usage afterwards:  seff <jobid>_0 ; seff <jobid>_1
# Shared queue, resubmission, time guard: see renoise_sweep_lib.sh.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=pe_vs_photon_256
TAG=ematched256
N_EVENTS=256
SEED=${SLURM_ARRAY_TASK_ID:-0}
PACK_EVENTS=0
ROOT=pe_vs_photon_${TAG}_seed$SEED
PE_DATA=datasets/pe_dataset/pe_val_$TAG.npz
G_DATA=datasets/pe_dataset/pe_photon_matches_$TAG.npz

COMMON="inference.min_distance=0 inference.renoise.min=0.1 inference.loss.name=sw"
HPE="inference.tracks=[proton,electron] inference.init.method=pe"
HG="inference.particle=photon inference.tracks=[photon]"

# p+e fits first: the two photon fits then share the slot that is left.
STUDY=pe;         DATA=$PE_DATA; add_run $ROOT pe_sw_pe256_hpe "$COMMON $HPE"
STUDY=pe_photons; DATA=$G_DATA;  add_run $ROOT pe_sw_g256_hpe  "$COMMON $HPE"
STUDY=pe;         DATA=$PE_DATA; add_run $ROOT pe_sw_pe256_hg  "$COMMON $HG"
STUDY=pe_photons; DATA=$G_DATA;  add_run $ROOT pe_sw_g256_hg   "$COMMON $HG"

PLOTS=studies/study_plots/pe_vs_photon
for S in 0 1; do
    R=$RESULTS/pe_vs_photon_${TAG}_seed$S
    PLOT_CMDS+=("studies/study_scripts/pe_vs_photon_report.py --label ${TAG}_seed$S --pe $PE_DATA --matches $G_DATA --pe-hpe $R/pe_sw_pe256_hpe --pe-hg $R/pe_sw_pe256_hg --g-hpe $R/pe_sw_g256_hpe --g-hg $R/pe_sw_g256_hg"
                "studies/study_scripts/dedx_benchmark.py --tag $TAG --results $R --runs pe256,g256 --out $PLOTS/dedx_${TAG}_seed$S")
done

if [ -n "$DRY_RUN" ]; then
    for k in "${!TAGS[@]}"; do echo "${ROOTS[$k]}/${TAGS[$k]} | -c ${STUDIES[$k]} | ${DATAS[$k]} | ${OVERRIDES[$k]}"; done
    printf 'report: %s\n' "${PLOT_CMDS[@]}"
    exit 0
fi
for f in $PE_DATA $G_DATA; do
    [ -f $f ] || { echo "missing $f: run submit_photon_match_pool.sh first" >&2; exit 1; }
done

rescore() {   # $1 = run folder
    local R=$1 T0=$(date +%s) RLOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_rescore_seed${SEED}_$(basename $1).log
    [ -f $R/summary/eval.npz ] || return 0
    [ -f $R/rescore.npz ] && [ $R/rescore.npz -nt $R/summary/summary.npz ] && return 0
    if (( END_TIME - T0 < 1500 )); then
        echo "$(date '+%m-%d %H:%M') $(( (END_TIME - T0) / 60 )) min left, not rescoring $R; resubmit"; return 0
    fi
    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/hypothesis_rescore.py \
        --B 64 --seed $(( 1000 + SEED )) $R > $RLOG 2>&1 \
        && echo "$(date '+%m-%d %H:%M') rescored $R in $(( ($(date +%s) - T0) / 60 )) min" \
        || echo "$(date '+%m-%d %H:%M') rescore of $R FAILED, see $RLOG"
}

# Rescore each run in its own slot, so the GPU and the cores stay busy to the end.
eval "_lib_run_one() $(declare -f run_one | sed 1d)"
run_one() { _lib_run_one "$1"; rescore $RESULTS/${ROOTS[$1]}/${TAGS[$1]}; }

run_sweep

# After a resubmission: rescore fits that finished earlier without one.
for T in "${TAGS[@]}"; do rescore $RESULTS/$ROOT/$T; done
