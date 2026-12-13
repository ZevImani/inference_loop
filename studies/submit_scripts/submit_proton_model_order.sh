#!/bin/bash
#SBATCH -J proton_model_order
#SBATCH -c 4
#SBATCH -t 0-08:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_proton_model_order_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Proton model-order study, phase 1 (ROADMAP P9, D6): fit events with 1, 2 and 3 true protons with 1 and 2
# proton tracks, rescore every fit with fresh LDM samples, and test whether the loss drop from 1 to 2
# tracks tells 1 proton from 2 or more. Phase 2 adds 3-track hypotheses once Zev decides how to start them
# (random vs nested; the hull guess gives at most 2 tracks). Rerun this script then: finished runs and
# rescores are skipped.
#
# Events: datasets/multi_proton/p{1,2,3}_val.npz (build_multi_proton.py, 2026-12-13; held-out val batches
# 140-199, disjoint): p1 256 singles, p2 256 pairs (16 per degree of 3D opening angle below 10°), p3 128
# triplets. Runs studies/results/model_order/p<k>-h<n> (k true protons, n fitted tracks):
#   p1-h1  p1-h2  p2-h1  p3-h1  p3-h2   (fitted here)
#   p2-h2  -> link to pp256/pp-suw1_l3-s10_e04-seed0 from submit_proton_pairs.sh (same events, config, seed)
# Config: final proton config passed explicitly (suw1 λ3, renoise step 1.0 -> 0.4, target_threshold 0.05),
# min_distance=0, seed 0, hull initial guess (1 or 2 tracks), single view. inference.tracks sets n.
#
# Then, in this task: hypothesis_rescore.py --B 64 on each run (fresh pure-noise samples at the fit's best
# step, scored with SW, suw1 λ3, suw1 λ10; also at the truth when n = k), then model_order_report.py ->
# studies/study_plots/model_order/{model_order.txt, plot_model_order.png}. If pp256 hasn't finished, the
# p2-h2 rescore and the report are skipped: resubmit this script after submit_proton_pairs.sh ends (the
# fits are skipped, only the missing rescore and the report run, ~20 min).
#
# Time (ESTIMATED from measured single-fit rates; no 2-track timing on current code): single-view proton
# at the final config, 4 per A100: 57 s/event (job 1104297) = 1.88x solo -> ~30 s/event solo; a 2-track
# fit runs two chains, ~60 s/event solo. Per-run slowdown ≈ max(1, 0.47 x runs on the GPU) (header of
# submit_pe_vs_photon.sh). Solo hours: p1-h2 4.3, p1-h1 2.1, p2-h1 2.1, p3-h2 2.1, p3-h1 1.1. Packed 4:
# the three 2.1 h runs end at ~4.0 h, p3-h1 then runs 2-packed (1.1 h), p1-h2 finishes alone at ~6.2 h,
# + starts and loads ~0.2 h. Rescore: ~0.6 s per 64-sample chain per track (FINDINGS §6 timing), fit + init
# (+ truth) for 1024 events + p2-h2 ≈ 45 min + 6 LDM loads ≈ 50 min. Total ≈ 7.3 h -> -t 0-08:30 (1.16x).
# GPU memory: two 2-track (15.3 GiB each) + two single (8.3) ≈ 47 GB on an A100-80GB.
# --mem: 4 packed single-LDM runs peaked 8.6 GiB (job 60387188) -> 10G. -c 4: one core per packed run.
# Disk: PACK_EVENTS=0 (the rescore reads events/): ~0.26 MB/event -> ~270 MB for 1024 events.
#
# Submit (after or alongside submit_proton_pairs.sh):
#   sbatch studies/submit_scripts/submit_proton_model_order.sh
# Shared queue, resubmission, time guard: see renoise_sweep_lib.sh.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=proton_model_order
N_EVENTS=256        # p3 has 128; the loader uses all of them
SEED=0
ROOT=model_order
PACK_EVENTS=0       # hypothesis_rescore.py reads events/
STUDY=multi_proton
MP=datasets/multi_proton

FINAL="inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=3 inference.renoise.schedule=step
       inference.renoise.frac=1.0 inference.renoise.min=0.4 inference.target_threshold=0.05
       inference.min_distance=0 inference.init.method=hull"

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
add_link $ROOT p2-h2 pp256 pp-suw1_l3-s10_e04-seed0

run_sweep   # fits; returns when this task's slots are done

# ── rescore + report ─────────────────────────────────────────────────────────────────────────────────
RLOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_rescore.log
ALL=1
for T in p1-h1 p1-h2 p2-h1 p2-h2 p3-h1 p3-h2; do
    R=$RESULTS/$ROOT/$T
    if [ ! -f $R/summary/eval.npz ] || [ ! -d $R/events ]; then
        echo "$(date '+%m-%d %H:%M') $R not finished (or packed); skipping its rescore"
        ALL=0; continue
    fi
    [ -f $R/rescore.npz ] && [ $R/rescore.npz -nt $R/summary/summary.npz ] && continue
    LEFT=$(( END_TIME - $(date +%s) ))
    if (( LEFT < 900 )); then
        echo "$(date '+%m-%d %H:%M') $(( LEFT / 60 )) min left, not starting the rescore of $R; resubmit"
        exit 0
    fi
    echo "$(date '+%m-%d %H:%M') rescore $R  (log $RLOG)"
    T0=$(date +%s)
    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/hypothesis_rescore.py --B 64 $R >> $RLOG 2>&1 \
        || { echo "rescore of $R FAILED, see $RLOG"; ALL=0; continue; }
    echo "$(date '+%m-%d %H:%M') rescored $R in $(( ($(date +%s) - T0) / 60 )) min"
done
if (( ALL )); then
    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/model_order_report.py $RESULTS/$ROOT >> $RLOG 2>&1 \
        && echo "report -> studies/study_plots/model_order/ (log $RLOG)" || echo "report FAILED, see $RLOG"
else
    echo "report skipped: some runs aren't rescored yet; resubmit this script once they are"
fi
