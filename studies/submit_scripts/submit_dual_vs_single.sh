#!/bin/bash
#SBATCH -J dual_vs_single
#SBATCH -c 4
#SBATCH -t 0-11:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_dual_vs_single_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Proton two-projection vs single-view study, on held-out events (ROADMAP P7; also the P4 held-out
# headline for the lead config). Question: on the same events, how much does adding the xz view
# improve the fit over xy alone, and does it get the sign of pz right?
#
# Events (checked 2026-12-10): edep_protons64_xy_xz batches 0-7 are bit-identical (xy images and
# momenta) to edep_protons64_v2/edep_val, so `val` and `dual_proj` at the same event_offset are the
# same events and pair directly.
#   heldout_val256/     val / dual_proj, event_offset=512, 256 events (unused by every tuning run)
#   heldout_kinked256/  kinked / dual_kinked, event_offset=256, 256 events (kinked512 events 256-511;
#                       the kinked512 renoise sweeps saw these, so say so when quoting them)
#
# Arms (paired: same events, same seed), tags <view>-<loss>-s10_e04-seed<N>, seeds 0 and 1:
#   view  single (xy only) | dual (xy + xz)
#   loss  suw1_l3 (lead config) | sw (shows the energy term's role per view; second P4 headline config)
# 2 views x 2 losses x 2 seeds x 2 event sets = 16 runs.
# Plus (2026-12-10, ROADMAP P3 "L2 in real inference"): single-l2-s10_e04-seed{0,1} on both event sets,
# 4 runs, otherwise identical, so they pair with the single-view suw1/SW runs (pixel L2 vs OT).
# Common config: suw1 λ3 or SW, renoise step 1.0 -> 0.4 (joint-study lead suw1_l3-s10_e04),
# min_distance=0 (replay early stopping offline), target_threshold=$TTHR (default 0.05, the proton default since 2026-12-10; recommended
# 2026-12-10, FINDINGS §7; submit with --export=ALL,TTHR=null to drop the cut). Identical across arms.
#
# Time (measured): single-view suw1_l3-s10_e04 took 4.0-4.1 h per 256 events packed 4 per A100
# (val256_joint / kinked256_joint, job 60387188), about 1.03 GPU-h per run. Dual assumed 1.3x single
# at the same packing (Zev, 2026-12-10; photons, job 767283, measured 1.6x, but no current-code proton
# dual timing exists) -> ~1.34 GPU-h per run. 8 x 1.03 + 8 x 1.34 = 19.0 GPU-h on 2 GPUs.
# Wave 1: the 8 duals, 4 per GPU, ~5.3 h; wave 2: the 8 singles, 4 per GPU, ~4.1 h -> ~9.5 h
# -> -t 11h (1.15x). If it times out, resubmit the same script: finished runs are skipped and the
# time guard keeps a slot from starting a run it cannot finish.
# Order: duals first (suw1, then SW), then singles (suw1, then SW), so the late-starting runs are
# the cheap ones.
# Packing: 4 runs per A100-80GB, one core each (-c 4). GPU memory: 4 single proton fits 40 GB
# (job 60387188), 3 single + 1 dual 47 GB (job 767283) -> a dual ~17 GB, so 4 duals ~68 GB, fits.
# --mem: 4 packed runs peaked at 8.6 GiB MaxRSS (job 60387188) -> 10G. CPU: 3.9 of 4 cores used.
# With 3 GPUs: sbatch --array=0-2 -t 0-08:00 submit_dual_vs_single.sh (~7 h).
# MEASURED 2026-12-10 (job 892386): duals took 8.0-8.2 h each at 4/GPU (2.0x single, not 1.3x), so
# only the 8 duals finished. Remaining 8 singles at 4/GPU, 4.0-4.1 h measured -> resubmit with
#   sbatch --array=0-1 -t 0-04:45 studies/submit_scripts/submit_dual_vs_single.sh
# A full rerun from scratch would need ~8.2 + 4.1 h -> -t 0-14:15.
# 2026-12-10 L2 arm: the 16 runs above are finished (jobs 892386 + 1104297) and skipped, so only the
# 4 L2 runs start: one GPU, packed 4, ~4.1-4.2 h if L2 costs like SW (the DDIM sampler dominates; the
# L2 loss is a per-sample loop over 32 tiny MSEs) -> 1.15x:
#   sbatch --array=0 -t 0-04:50 studies/submit_scripts/submit_dual_vs_single.sh
# Disk: PACK_EVENTS=1 (summary/summary.npz keeps per-event fit and truth momenta for the report),
# a few MB per run.
#
# Shared queue, resubmission, time guard, event packing: see renoise_sweep_lib.sh.
# Per-run logs: studies/logs/log_dual_vs_single_<jobid>_<root>_<TAG>.log
# Report (owed, ROADMAP P7): studies/study_scripts/dual_vs_single_report.py
#   -> studies/study_plots/dual_proton/{dual_vs_single.txt, plot_dual_vs_single.png}
# Until it exists, per-run summaries: python studies/run_study.py --plot_only run_name=heldout_val256/<tag>

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=dual_vs_single
N_EVENTS=256
SEED=0            # default; each run sets its own seed=N in its overrides (later key=value wins)
TTHR=${TTHR:-0.05}
VAL=heldout_val256
KNK=heldout_kinked256
VAL_DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
DUAL_DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz
KNK_DATA=datasets/kinked_tracks/kinked_tracks   # kinked512{,_xz,_mom}.npy: both kinked studies
VAL_OFFSET=512
KNK_OFFSET=256

COMMON="inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.4
        inference.min_distance=0 inference.target_threshold=$TTHR"

loss_ovr() {   # $1 = loss tag -> overrides
    case $1 in
        sw)      echo "inference.loss.name=sw" ;;
        l2)      echo "inference.loss.name=l2" ;;
        suw1_l*) echo "inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=${1#suw1_l}" ;;
    esac
}

vrun() {   # $1 = view (single | dual), $2 = loss tag, $3 = seed; both event sets, val first
    local TAG=$1-$2-s10_e04-seed$3 OVR="seed=$3 $(loss_ovr $2) $(echo $COMMON)"
    if [ $1 = dual ]; then
        STUDY=dual_proj;   DATA=$DUAL_DATA; add_run $VAL $TAG "event_offset=$VAL_OFFSET $OVR"
        STUDY=dual_kinked; DATA=$KNK_DATA;  add_run $KNK $TAG "event_offset=$KNK_OFFSET $OVR"
    else
        STUDY=val;         DATA=$VAL_DATA;  add_run $VAL $TAG "event_offset=$VAL_OFFSET $OVR"
        STUDY=kinked;      DATA=$KNK_DATA;  add_run $KNK $TAG "event_offset=$KNK_OFFSET $OVR"
    fi
}

for V in dual single; do
    for L in suw1_l3 sw; do
        for S in 0 1; do
            vrun $V $L $S
        done
    done
done
# P3 L2 arm (added 2026-12-10): single view only, last in the list, so a resubmission runs just these.
for S in 0 1; do
    vrun single l2 $S
done

run_sweep
