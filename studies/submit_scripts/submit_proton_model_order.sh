#!/bin/bash
#SBATCH -J proton_model_order
#SBATCH -c 2
#SBATCH -t 0-05:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=6G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_proton_model_order_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Proton model-order study, phase 1 (ROADMAP P9, D6): fit events with 1, 2 and 3 true protons with 1 and 2
# proton tracks, rescore every fit with fresh LDM samples, and test whether the loss drop from 1 to 2
# tracks tells 1 proton from 2 or more. Phase 2 adds 3-track hypotheses once Zev decides how to start them
# (random vs nested; the hull guess gives at most 2 tracks). Rerun this script then: finished runs and
# rescores are skipped.
#
# Seed: MO_SEED (default 0) sets the fit seed of every run, the results root, the p2-h2 link and the report
# folder. The lib passes seed=$SEED to run_study.py, and SEED=$MO_SEED here (pp256 seed1's config.yaml
# records seed: 1, so the override reaches the run).
#   MO_SEED=0 (unset): root model_order/, p2-h2 -> pp256/pp-suw1_l3-s10_e04-seed0,
#                      report studies/study_plots/model_order/  (done: jobs 2145497 + 2264439)
#   MO_SEED=1:         root model_order_seed1/, p2-h2 -> pp256/pp-suw1_l3-s10_e04-seed1,
#                      report studies/study_plots/model_order/seed1/
# The rescore noise seed follows it too: hypothesis_rescore.py --seed 1000+MO_SEED (1000, its default, at
# seed 0), so seed 1 redraws the B=64 fresh samples as well as the fit. pp256 has seeds 0 and 1 only, so for
# MO_SEED >= 2 the p2-h2 link dangles and the report is skipped until that pp256 run exists.
#
# Events: datasets/multi_proton/p{1,2,3}_val.npz (build_multi_proton.py, 2026-12-13; held-out val batches
# 140-199, disjoint): p1 256 singles, p2 256 pairs (16 per degree of 3D opening angle below 10°), p3 128
# triplets. Same events at every seed (the loader doesn't use the run seed). Runs <root>/p<k>-h<n> (k true
# protons, n fitted tracks):
#   p1-h1  p1-h2  p2-h1  p3-h1  p3-h2   (fitted here)
#   p2-h2  -> link to pp256/pp-suw1_l3-s10_e04-seed<MO_SEED> from submit_proton_pairs.sh (same events,
#             config, seed)
# New runs: use submit_proton_model_order_final.sh (per-track renoising, the default since 2026-12-16, and
# an SW1-fitted arm). This script sets the shared latent explicitly, so its seeds stay comparable.
# Config: final proton config passed explicitly (suw1 λ3, renoise step 1.0 -> 0.4, shared latent,
# target_threshold 0.05), min_distance=0, hull initial guess (1 or 2 tracks), single view. inference.tracks
# sets n.
#
# Then: hypothesis_rescore.py --B 64 on each run (fresh pure-noise samples at the fit's best step, scored
# with SW, suw1 λ3, suw1 λ10; also at the truth when n = k), then model_order_report.py -> the report
# folder above ({model_order.txt, plot_model_order.png}). Each array task rescores the runs that have
# finished when its fits end; a run is claimed (mkdir) before its rescore, so the two tasks never rescore
# the same run, and the task that finishes the last rescore runs the report (also claimed, so once).
#
# Time. Seed 0, MEASURED (A100-SXM4-80GB): job 2145497 (-c 4, 4 runs on one GPU, -t 8:30) fitted p1-h2
# 6.07 h, p1-h1 4.03 h, p2-h1 4.19 h, p3-h2 4.22 h, then rescored 5 runs in 35 min; job elapsed 6:41:19.
# p3-h1 never started: the slot time guard needs 1.1 x the task's longest finished run left (265 min left
# vs 1.1 x 241). Job 2264439 (-c 1, -t 1:45) then fitted p3-h1 alone in 59 min, rescored it in 2 min and
# ran the report (< 1 min); elapsed 1:03:07.
# Per-event rates from those jobs (event-folder mtimes and summary.npz 'elapsed'):
#   1 track, alone:   26.9 s/event (p3-h1: 3537 s / 128 events; FINDINGS §6's "13.8 s/event" divides by
#                     N_EVENTS=256, but p3 has 128 events)
#   2 tracks, alone:  53.6 s/event (p1-h2 after its three partners ended, 07:48-09:36, job 2145497)
#   2 per GPU:        62.1 s/event for two 2-track runs (pp256 s10_e04, job 2145493) = 1.16 x alone
#   4 per GPU:        57 s/event 1-track, 114.6 s/event 2-track (job 2145497) = 2.1 x alone
# So 4 per GPU buys nothing over 2, and p1-h2 (the longest run) is what sets the wall time.
# Alone: p1-h2 3.81 h, p2-h1 1.99, p1-h1 1.91, p3-h2 1.91, p3-h1 0.96 (10.6 run-hours).
# Layout (MODELLED from those rates): 2 GPUs x 2 slots (--array=0-1, -c 2). The first 4 runs in the list
# start at once; the 5th (p3-h1) starts when the first slot frees, at ~1.91 x 1.16 = 2.2 h, and ends at
# ~3.3 h (the guard needs 1.1 x 2.2 = 2.4 h left; -t 5.5 h leaves 3.3 h). p1-h2 ends by 3.81 x 1.16
# = 4.4 h even if it shares its GPU throughout (~4.3 h typical). Rescores (35 + 2 min sequential at seed
# 0) mostly run in the task that finishes first, while p1-h2 still fits; the last task then rescores
# p1-h2 (7 min) and runs the report. Worst modelled ≈ 4.4 + 0.15 = 4.55 h -> -t 0-05:30 (1.21x).
# If a task times out or one array task starts hours after the other (the first then runs 4 runs, and
# the guard may skip one), resubmit the same command: finished fits and rescores are skipped.
# --mem=6G for 2 runs per job: 4G OOM-killed every run that started while another was fitting (jobs
# 2296816, 2296830, 2026-12-14; FINDINGS §6). Host RSS peaks at 3.1 GiB while a run loads the checkpoint and
# settles at 2.1-2.2 GiB, so one loading + one fitting run is ~5.3 GiB. Sampled MaxRSS (3.2-3.3 GiB, job
# 2145493 at 6G) misses the load peak. One run alone fits in 4G (job 2264439, 1.9 GiB).
# (4 packed runs peaked at 6.6 GiB, job 2145497.) -c 2: one core per packed
# run (job 2145493 used 1.97 of 2 cores). GPU memory: two 2-track runs ≈ 2 x 15.3 GiB on an 80 GB A100.
# Disk: PACK_EVENTS=0 (the rescore reads events/). The seed-0 runs take 278 MB of home quota (du
# 2026-12-13: p1-h1 78, p2-h1 67, p1-h2 65, p3-h1 34, p3-h2 34 MB), so ~280 MB per seed (home had 39 GB
# free on 2026-12-13). Pack once phase 2 / later rescores no longer need events/.
# GPU budget: 2 A100s (plus 1 for the per-track arm of submit_proton_pairs.sh: 3 in total).
#
# Submit seed 1 (2 GPUs; independent of submit_proton_pairs.sh, since pp256 seed1 has finished):
#   sbatch --export=ALL,MO_SEED=1 studies/submit_scripts/submit_proton_model_order.sh
# Seed 0 (done; rerunning it skips every fit and rescore and only redraws the report):
#   sbatch studies/submit_scripts/submit_proton_model_order.sh
# Both seeds use job name proton_model_order, and the lib exits if another job of that name is queued or
# running, so don't queue two seeds at once.
# Check usage afterwards:  seff <jobid>_0 ; seff <jobid>_1
#   sacct -j <jobid> --format=JobID,Elapsed,MaxRSS,TotalCPU,State
# Shared queue, resubmission, time guard: see renoise_sweep_lib.sh.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=proton_model_order
N_EVENTS=256        # p3 has 128; the loader uses all of them
MO_SEED=${MO_SEED:-0}
[[ $MO_SEED =~ ^[0-9]+$ ]] || { echo "MO_SEED must be a non-negative integer, got '$MO_SEED'"; exit 1; }
SEED=$MO_SEED       # the lib passes seed=$SEED to every run
RESCORE_SEED=$(( 1000 + MO_SEED ))   # hypothesis_rescore.py's default is 1000 (seed 0)
if (( MO_SEED == 0 )); then
    ROOT=model_order
    REPORT_DIR=studies/study_plots/model_order          # model_order_report.py's default
    REPORT_ARGS=""                                      # seed 0 runs exactly as before
else
    ROOT=model_order_seed$MO_SEED
    REPORT_DIR=studies/study_plots/model_order/seed$MO_SEED
    REPORT_ARGS="--out_dir $REPORT_DIR"
fi
PACK_EVENTS=0       # hypothesis_rescore.py reads events/
STUDY=multi_proton
MP=datasets/multi_proton

FINAL="inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=3 inference.renoise.schedule=step
       inference.renoise.frac=1.0 inference.renoise.min=0.4 inference.target_threshold=0.05
       inference.min_distance=0 inference.init.method=hull inference.renoise.per_track_latent=false"

hyp() {   # $1 = fitted tracks -> overrides
    case $1 in
        1) echo "inference.tracks=[proton]" ;;
        2) echo "inference.tracks=[proton,proton]" ;;
    esac
}

mo_run() {   # $1 = true protons k, $2 = hypothesis n
    DATA=$MP/p$1_val.npz
    add_run $ROOT p$1-h$2 "$(echo $FINAL) $(hyp $2)"
}

# Longest first.
mo_run 1 2
mo_run 1 1
mo_run 2 1
mo_run 3 2
mo_run 3 1
add_link $ROOT p2-h2 pp256 pp-suw1_l3-s10_e04-seed$MO_SEED

run_sweep   # fits; returns when this task's slots are done

# ── rescore + report ─────────────────────────────────────────────────────────────────────────────────
RLOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_rescore.log
RUNS="p1-h1 p1-h2 p2-h1 p2-h2 p3-h1 p3-h2"
rescored() { [ -f $1/rescore.npz ] && [ $1/rescore.npz -nt $1/summary/summary.npz ]; }

for T in $RUNS; do
    R=$RESULTS/$ROOT/$T
    if [ ! -f $R/summary/eval.npz ] || [ ! -d $R/events ]; then
        echo "$(date '+%m-%d %H:%M') $R not finished (or packed); skipping its rescore here"
        continue
    fi
    rescored $R && continue
    LEFT=$(( END_TIME - $(date +%s) ))
    if (( LEFT < 900 )); then
        echo "$(date '+%m-%d %H:%M') $(( LEFT / 60 )) min left, not starting the rescore of $R; resubmit"
        exit 0
    fi
    # one rescore per run per submission, whichever task gets here first
    mkdir $CLAIM_DIR/rescore__$T 2>/dev/null || { echo "$(date '+%m-%d %H:%M') $R: rescored by the other task"; continue; }
    echo "$(date '+%m-%d %H:%M') rescore $R  (seed $RESCORE_SEED, log $RLOG)"
    T0=$(date +%s)
    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/hypothesis_rescore.py \
        --B 64 --seed $RESCORE_SEED $R >> $RLOG 2>&1 \
        || { echo "rescore of $R FAILED, see $RLOG"; continue; }
    echo "$(date '+%m-%d %H:%M') rescored $R in $(( ($(date +%s) - T0) / 60 )) min"
done

# The report needs all six runs rescored. The task that finishes the last rescore sees them all; the
# claim makes sure only one task runs the report if both get here together.
for T in $RUNS; do
    if ! rescored $RESULTS/$ROOT/$T; then
        echo "report not run by task $SLURM_ARRAY_TASK_ID: $ROOT/$T isn't rescored yet (the other task runs" \
             "the report if it finishes it; otherwise resubmit this script)"
        exit 0
    fi
done
mkdir $CLAIM_DIR/report 2>/dev/null || { echo "report: run by the other task"; exit 0; }
conda run --no-capture-output -n ldm python3 -u studies/study_scripts/model_order_report.py $RESULTS/$ROOT \
    $REPORT_ARGS >> $RLOG 2>&1 \
    && echo "report -> $REPORT_DIR/ (log $RLOG)" \
    || echo "report FAILED, see $RLOG"
