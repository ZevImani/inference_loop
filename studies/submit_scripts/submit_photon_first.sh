#!/bin/bash
#SBATCH -J photon_first
#SBATCH -c 4
#SBATCH -t 0-03:30
#SBATCH -p iaifi_gpu
#SBATCH --mem=10G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_photon_first_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# First photon inference study. Photons start from the electron settings (configs/inference/particles/
# photon.yaml): the photon LDM has the electron architecture and mom_scale, and both are EM showers at
# 10–100 MeV. Each question is varied one at a time on the first 128 photons64 val events, seed 0,
# min_distance=0 (tuning_report.py replays early stopping offline), so every run pairs event by event.
# The bar, as for electrons: beat the vertex start (init.method=vertex: xy 3.4°, 3D 13° folded,
# |p| ±26% median; particles.py).
#
# BEFORE SUBMITTING (all three done: 1 on 2026-12-02, 2 in job 65274381, 3 as photon_val12_first; script
# re-checked against the p+e code on 2026-12-09, and the photon pixel cut 0.005 MeV matches the data):
#   1. Photon LDM training (job 65096616) has finished, and models.photon.ldm_checkpoint in
#      configs/paths.yaml points at the chosen checkpoint, not the moving last.ckpt (the script refuses
#      to start while a submit_ldm_photons.sh job is in the queue).
#   2. studies/study_scripts/ldm_check.py --particle photon (interactive GPU, ~10 min) shows generated
#      photons at the right energy (deposited fraction gen/real ≈ 1) and direction. If the |p| scan's
#      minimum is far from 1 for every loss, |p| can't be recovered and the loss/renoise arms below
#      matter less than the init arms.
#   3. A 4-event smoke test runs end to end:
#        python studies/run_study.py -c photon_val n_events=4 run_name=photon_smoke
#
# Runs (results roots under studies/results/; links reuse a run instead of repeating it):
#   photon_val128_loss/     vertex start, default renoise (step 1.0 -> 0.1): sw, suw1_l3, suw1_l10
#                           (protons prefer λ=3, electrons λ=10; D7 wants one shared λ)
#   photon_val128_renoise/  suw1_l10 with renoise none / const05 (the best electron setting, 2026-11-16)
#                           / s10_e01 (linked from the loss root)
#   photon_val128_init/     suw1_l10 from weaker starts: hull, random, ang30_pm05 (direction rotated by
#                           N(0, 30°) and |p| x exp(N(0, 0.5))); vertex linked from the loss root.
#                           The electron framing was "inference recovers from weak starts".
#   photon_dual128/         suw1_l10 on xy + xz (photon_dual), which also fixes the sign of pz
# Report the ~8% near-empty photons (Σ pixels < 0.1 E: Compton scatter, then conversion outside the crop)
# separately; no image method can recover them.
#
# Time: the electron LDM has the same architecture, so the measured electron wall times (128 events,
# 4 runs per A100, wall_time.txt) are used: dual 3.05 h, none 2.9, random 1.67, sw 1.61, ang30_pm05 1.61,
# hull ~1.57 (as default), suw1 1.54 each, const05 1.28 -> 16.8 slot-hours. 2 GPUs x 4 slots, longest
# first: the dual run sets the wall time (3.05 h) -> -t 3.5 h (1.15x). A run left unfinished is picked up
# by resubmitting this script (finished runs are skipped).
# --mem: 4 packed electron runs peaked at 8.04 GB MaxRSS (job 60387155) -> 10G (1.15x, rounded up).
# -c 4: one core per run; job 60387155 used 3.5-3.8 cores (TotalCPU / Elapsed) of 4.
# GPU memory: 3 single runs + 1 dual ~46 GB -> needs a 40 GB+ card; iaifi_gpu A100s are 80 GB.
# Disk: events/ kept (PACK_EVENTS=0) for the threshold replay: ~37 MB per run, ~0.35 GB in all
# (home had 41 GB free on 2026-12-09).
#
# Shared queue and resubmission: see renoise_sweep_lib.sh. Per-run logs:
#   studies/logs/log_photon_first_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job after every task has ended; by hand (CPU node):
#   python studies/study_scripts/tuning_report.py studies/results/photon_{val128_loss,val128_renoise,val128_init,dual128}
#   python studies/study_scripts/compare_options.py studies/results/photon_val128_loss   (etc.)

cd /n/home11/zimani/inference_loop

if [ -n "$(squeue -u $USER -h -n submit_ldm_photons.sh)" ]; then
    echo "Photon LDM training (submit_ldm_photons.sh) is still queued or running: wait for it, then point" \
         "models.photon.ldm_checkpoint in configs/paths.yaml at the final checkpoint." >&2
    exit 1
fi
if grep -A3 '^  photon:' configs/paths.yaml | grep -q 'ldm_checkpoint:.*last\.ckpt'; then
    echo "WARNING: models.photon.ldm_checkpoint is last.ckpt; prefer a named checkpoint so runs can be traced." >&2
fi

source studies/submit_scripts/renoise_sweep_lib.sh

NAME=photon_first
N_EVENTS=128
SEED=0
PACK_EVENTS=0
DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/photons64/val
LOSS=photon_val128_loss
REN=photon_val128_renoise
INIT=photon_val128_init
DUAL=photon_dual128

loss_ovr() {   # $1 = loss tag -> overrides (no early stopping)
    case $1 in
        sw)       echo "inference.min_distance=0 inference.loss.name=sw" ;;
        suw1_l*)  echo "inference.min_distance=0 inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=${1#suw1_l}" ;;
    esac
}

# Most expensive first, so the long runs start in the first wave.
STUDY=photon_dual
add_run $DUAL suw1_l10           "$(loss_ovr suw1_l10)"
STUDY=photon_val
add_run $REN  suw1_l10-none      "$(loss_ovr suw1_l10) inference.renoise.frac=0"
add_run $INIT suw1_l10-random    "$(loss_ovr suw1_l10) inference.init.method=random"
add_run $LOSS sw                 "$(loss_ovr sw)"
add_run $INIT suw1_l10-ang30_pm05 "$(loss_ovr suw1_l10) inference.init.angle_jitter_deg=30 inference.init.pmag_jitter=0.5"
add_run $INIT suw1_l10-hull      "$(loss_ovr suw1_l10) inference.init.method=hull"
add_run $LOSS suw1_l3            "$(loss_ovr suw1_l3)"
add_run $LOSS suw1_l10           "$(loss_ovr suw1_l10)"
add_run $REN  suw1_l10-const05   "$(loss_ovr suw1_l10) inference.renoise.schedule=constant inference.renoise.frac=0.5"
add_link $REN  suw1_l10-s10_e01 $LOSS suw1_l10
add_link $INIT suw1_l10-vertex  $LOSS suw1_l10

PLOT_CMDS+=("studies/study_scripts/tuning_report.py $RESULTS/$LOSS $RESULTS/$REN $RESULTS/$INIT $RESULTS/$DUAL"
            "studies/study_scripts/compare_options.py $RESULTS/$LOSS"
            "studies/study_scripts/compare_options.py $RESULTS/$REN"
            "studies/study_scripts/compare_options.py $RESULTS/$INIT")
run_sweep
