#!/bin/bash
#SBATCH -J heldout_em
#SBATCH -c 4
#SBATCH -t 0-20:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_heldout_em_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Held-out electron and photon fits, 2 seeds, for paper Sec. V C. The framing is decided (Zev, 2026-12-16):
# report that the fit does not refine the vertex guess, and show that it recovers from weak starts. So this
# repeats the configs the draft quotes on unused events. It is not a tuning grid.
#
# Events: val batches 50-51 of electrons64 and photons64 (event_offset=6400, 256 events, 128 per batch).
# Unused by: tuning (first 128-512 events), the vertex guess fits (electron batches 0-39, photon 0-7) and the
# p+e overlays (100-139). One of the 64 SW1-matched photons of the pe_photons study comes from these batches.
#
# Runs, per seed (tags end in -seed<N>; roots heldout_electron256/ and heldout_photon256/):
#   single-suw1_l10-const05-vertex   both       xy, vertex start, constant renoise 0.5 (best electron setting)
#   dual-suw1_l10-const05-vertex     both       the same on xy + xz
#   single-suw1_l10-s10_e01-ang30    both       vertex direction rotated by N(0, 30 deg), renoise step 1.0 -> 0.1
#   single-suw1_l10-s10_e01-random   both       random start, |p| 20-100 MeV/c
#   single-suw1_l3-s10_e01-ang30     electrons  the weak-start config the draft quotes (20.7 -> 7.9 deg)
# 9 runs x 2 seeds = 18. All: sliced_uw1 with lam explicit, min_distance=0 (replay early stopping offline).
# Override names as in electron_val128_{renoise_unbal,weak_init} and photon_val128_{renoise,init}. The seed
# changes the rotated and random starts and the DDIM noise. Vertex starts are the same for both seeds, except
# the 4-7% of photon events where the vertex guess finds no usable pixels and falls back to a random start.
# Order: all of seed 0 before seed 1, longest first within a seed, so a timeout leaves one full seed.
#
# Pre-step (array task 0, before the fits): 4096 generated images per particle at the true momenta of val
# events 0-4095, for the paper's electron/photon fidelity observables
#   -> studies/study_plots/ldm_check/<particle>_paper4096/ldm_images.npz   (skipped if it exists)
# ~5 min per particle (ESTIMATED from ldm_fidelity.py: 4096 proton images, load 65 s + generation 82 s,
# job 2145433). Capped at 20 min each; a failure is logged and the fits start anyway.
#
# Time: measured s per 128 events at 4 per A100 (wall_time.txt; electrons job 60387155, photons 767283), x2:
#                     electron                      photon
#   const05 single    4624 -> 2.57 h                3112 -> 1.73 h
#   const05 dual      MODELED 2.0x -> 5.14 h        MODELED 2.0x -> 3.46 h
#   s10_e01 random    6001 -> 3.33 h                6323 -> 3.51 h
#   s10_e01 ang30     5638 (l10), 5619 (l3) -> 3.1  5676 (from ang30_pm05) -> 3.15 h
# No dual const05 timing exists. Measured dual/single: photon 1.6x (job 767283), electron 1.9x (SW, s10_e01),
# proton 2.0x (job 892386); the worst is used for both. Sum 58.3 slot-hours on 4 slots; list order with 1-min
# staggered starts, ~2 min re-scoring and the pre-step gives 15.5 h (1.15x = 17.8 h).
# -t is 20.5 h because of the time guard, not the fits: a slot only starts a run with 1.1x the longest
# finished run left, which is 5.65 h once the electron dual is done, and the last run (photon const05,
# 1.7 h) starts at ~13.7 h, so it needs -t >= 19.4 h. At 17.8 h the guard would skip one seed-1 run, or 3 if
# runs are 3% slower. Putting seed 1 shortest first instead needs only -t 17.5 h but takes 17.1 h. 20.5 h covers
# runs up to 6% slower.
# --mem: 4 packed runs peaked at 7.7 GiB (electrons, 60387155), 7.1 GiB (photons, 767283) and 8.4 GiB
# (4 proton duals, 892386) -> 10G. -c 4: one core per run. GPU memory: a dual ~17 GB, a single ~10 GB
# -> at most ~69 GB of 80, even with 4 duals.
# Disk: PACK_EVENTS=0, because the reports need mom_path.npy (the start and the path) and tuning_report.py /
# electron_power_report.py read events/ only, not events.tar.gz. 36 MB per 128 single-view events, 52 MB
# dual (measured) -> ~1.4 GB, plus < 0.15 GB of generated images (home had 38 GB free on 2026-12-16).
#
# GPU budget: 3 at once in total. proton_model_order_final (jobs 2925249, then 2925252) holds 2, so this
# script takes ONE GPU and must not overlap submit_heldout_renoise.sh:
#   sbatch --dependency=afterany:<heldout_renoise job id> studies/submit_scripts/submit_heldout_em.sh
# On 2 GPUs, once the model-order jobs are gone (~8.6 h; the guard needs 12.4 h, hence -t 13h):
#   sbatch --array=0-1 -t 0-13:00 studies/submit_scripts/submit_heldout_em.sh
# (queued ahead of time: add --dependency=afterany:<heldout_renoise job id>:2925252)
# Resubmit: if it times out or the guard skips runs, run the same command again after the job has ended;
# finished runs and dumps are skipped (-t 0-04:30 is enough for up to 4 runs that are not electron duals).
# Don't queue the resubmission in advance: run_sweep exits when another job with this name is queued or running.
#
# Shared queue and time guard: see renoise_sweep_lib.sh. Logs: studies/logs/log_heldout_em_<jobid>_<root>_<TAG>.log,
# and log_heldout_em_<jobid>_ldm_check_<particle>.log for the pre-step.
# Task 0 queues a CPU plot job after every task has ended: tuning_report.py on both roots (init vs final, per run).
# 4608 event folders at 0.04-0.1 s each (plot jobs 60458543, 767340) -> 4-8 min of its fixed 10 min; electrons
# first, so a slow disk only loses the photon report. It cuts all runs to the shortest, so after a timeout ignore
# it until the resubmission has finished. electron_power_report.py has its roots hard-coded and can't read these.
# By hand (CPU node): python studies/study_scripts/tuning_report.py studies/results/heldout_{electron,photon}256

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=heldout_em
N_EVENTS=256
SEED=0            # default; each run sets its own seed=N in its overrides (later key=value wins)
PACK_EVENTS=0
OFFSET=6400
ELEC=heldout_electron256
PHOT=heldout_photon256
ELEC_DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/electrons64/val
PHOT_DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/photons64/val

em_run() {   # $1 = particle (electron | photon), $2 = view (single | dual), $3 = lam, $4 = renoise, $5 = start, $6 = seed
    local ROOT OVR="event_offset=$OFFSET seed=$6 inference.min_distance=0"
    OVR+=" inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=$3"
    case $4 in
        const05) OVR+=" inference.renoise.schedule=constant inference.renoise.frac=0.5" ;;
        s10_e01) OVR+=" inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.1" ;;
    esac
    case $5 in
        vertex) OVR+=" inference.init.method=vertex" ;;
        ang30)  OVR+=" inference.init.method=vertex inference.init.angle_jitter_deg=30" ;;
        random) OVR+=" inference.init.method=random" ;;
    esac
    case $1 in
        electron) ROOT=$ELEC; DATA=$ELEC_DATA ;;
        photon)   ROOT=$PHOT; DATA=$PHOT_DATA ;;
    esac
    if [ $2 = dual ]; then STUDY=${1}_dual; else STUDY=${1}_val; fi
    add_run $ROOT $2-suw1_l$3-$4-$5-seed$6 "$OVR"
}

for S in 0 1; do   # longest first (hours per run in the header)
    em_run electron dual   10 const05 vertex $S
    em_run photon   single 10 s10_e01 random $S
    em_run photon   dual   10 const05 vertex $S
    em_run electron single 10 s10_e01 random $S
    em_run photon   single 10 s10_e01 ang30  $S
    em_run electron single 10 s10_e01 ang30  $S
    em_run electron single 3  s10_e01 ang30  $S
    em_run electron single 10 const05 vertex $S
    em_run photon   single 10 const05 vertex $S
done

PLOT_CMDS+=("studies/study_scripts/tuning_report.py $RESULTS/$ELEC $RESULTS/$PHOT")

# Generated-image dumps for the fidelity observables; never stops the fits
if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then
    for P in electron photon; do
        DUMP=studies/study_plots/ldm_check/${P}_paper4096/ldm_images.npz
        LOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_ldm_check_$P.log
        if [ -f $DUMP ]; then
            echo "$DUMP exists, skipping the $P dump"
            continue
        fi
        echo "$(date '+%m-%d %H:%M') start ldm_check $P  (log $LOG)"
        conda run --no-capture-output -n ldm timeout -k 60 20m python3 -u studies/study_scripts/ldm_check.py \
            --particle $P --n_fidelity 4096 --n_scan 0 --event_offset 0 --save_images --tag paper4096 > $LOG 2>&1 \
            && echo "$(date '+%m-%d %H:%M') end   ldm_check $P" \
            || echo "$(date '+%m-%d %H:%M') ldm_check $P FAILED (see $LOG); continuing with the fits"
    done
fi

run_sweep
