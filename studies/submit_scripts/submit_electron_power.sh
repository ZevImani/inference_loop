#!/bin/bash
#SBATCH -J electron_power
#SBATCH -c 4
#SBATCH -t 0-05:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_electron_power_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Electron study: what the fit adds over the vertex guess. The vertex init is already excellent
# (folded 3D 7.8°, |Δp|/|p| 0.38, |p| bias +4%) because every electron starts at the known pixel
# corner, and every fit so far ends worse than it started (electron_val128_unbal_lam, default renoise):
#   sw        |p| runs to ke_max (41% at the bound, bias +35%)
#   suw1_l3   angle kept (8.5°), |p| still biased +27%
#   suw1_l10  |p| unbiased (-0.4%), angle 11.5°        -> a |p| vs angle trade-off in λ
# Two questions, each paired event by event against those runs (seed 0, first 128 events, min_distance=0):
#
# A. electron_val128_renoise_unbal/  Does renoising let the unbalanced loss beat the init?
#    suw1_l{3,10} x renoise {none, const05, s10_e05, s10_e03}: 8 runs. The default renoise (s10_e01) is
#    linked from electron_val128_unbal_lam (suw1_l3/l10, plus sw as the SW reference).
#    The SW renoise sweep (electron_val128_renoise) predates the 2026-11-09 loss/optimizer changes, and no
#    setting there stopped the |p| runaway, so SW isn't crossed with renoise here.
#
# B. electron_val128_weak_init/  Does inference recover from a realistic, worse start? A real detector
#    doesn't give the vertex exactly, and overlapping tracks spoil the centroid. Each perturbation is drawn
#    once per event from the run seed, so every loss sees the same perturbed starts:
#      ang30       direction rotated by N(0, 30°) about a random axis (median |rotation| ~20°)
#      pm05        |p| x exp(N(0, 0.5))   (1σ: x0.61 .. x1.65)
#      ang30_pm05  both
#      random      random direction, |p| 20-100 MeV/c (init.random_*)
#    x loss {sw, suw1_l3, suw1_l10}, default renoise: 12 runs. The unperturbed start (<loss>-vertex) is
#    linked from electron_val128_unbal_lam.
#    Expected: direction errors are pulled back by any loss; |p| errors only by the unbalanced losses,
#    since SW1 normalises the total energy away. That gap is the case for a mass-aware loss.
#
# The λ trade-off itself (part C) needs no new runs: electron_power_report.py plots angle vs |p| error for
# every λ in electron_val128_unbal_lam, including λ 2/4/5 from submit_unbalanced_lambda2.sh (job 60384557),
# with the A and B points on the same axes.
#
# Waiting on lambda2 isn't needed: λ=3 and λ=10 are the two ends of the trade-off, and lambda2 only fills
# in between at the default renoise. If λ=4 or 5 turns out to get both the angle and |p|, add it with
# sbatch --export=ALL,ELEC_LAMS=5 submit_electron_power.sh once this job has ended (finished runs are
# skipped; a second submission exits while the first is still queued or running).
#
# Time (s/event packed 4 per A100, 40 steps, electron_val128_* wall_time.txt): none 83, const05 55,
# s10_e05 62, s10_e03 55, default 44, random init 50 -> 128 events: 3.0 / 2.0 / 2.2 / 2.0 / 1.6 / 1.8 h.
# 20 runs, ~38 slot-hours; 3 GPUs x 4 slots, longest first -> ~3.8 h incl. loads -> -t 5h (1.2x).
# With only 2 GPUs: sbatch --array=0-1 -t 0-06:30 submit_electron_power.sh.
# --mem: 4 packed runs peaked at 9.25 GiB (job 59356039) -> 12G.
# Disk: events/ kept (PACK_EVENTS=0) for the reports, ~37 MB per run, ~0.8 GB.
# GPU budget: lambda2 (2 GPUs) is queued; to stay within 3 GPUs submit with
#   sbatch --dependency=afterany:60384557 submit_electron_power.sh
#
# Shared queue and resubmission: see renoise_sweep_lib.sh. Per-run logs:
# studies/logs/log_electron_power_<jobid>_<root>_<TAG>.log
# Task 0 queues a CPU plot job after every task has ended; by hand (CPU, login node is fine):
#   python studies/study_scripts/electron_power_report.py
#   python studies/study_scripts/tuning_report.py studies/results/electron_val128_{renoise_unbal,weak_init}

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

NAME=electron_power
N_EVENTS=128
SEED=0
PACK_EVENTS=0
ELEC_LAMS=${ELEC_LAMS:-3 10}
STUDY=electron_val; DATA=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/electrons64/val
LAM=electron_val128_unbal_lam        # sw, suw1_l<λ> at the default renoise and vertex init
REN=electron_val128_renoise_unbal
WEAK=electron_val128_weak_init

loss_ovr() {   # $1 = loss tag -> overrides (no early stopping)
    case $1 in
        sw)       echo "inference.min_distance=0 inference.loss.name=sw" ;;
        suw1_l*)  echo "inference.min_distance=0 inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=${1#suw1_l}" ;;
    esac
}

# A: renoise x λ, most expensive renoise first
for R in none s10_e05 const05 s10_e03; do
    case $R in
        none)    ROVR="inference.renoise.frac=0" ;;
        const05) ROVR="inference.renoise.schedule=constant inference.renoise.frac=0.5" ;;
        s10_e*)  ROVR="inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.${R#s10_e0}" ;;
    esac
    for L in $ELEC_LAMS; do add_run $REN suw1_l$L-$R "$(loss_ovr suw1_l$L) $ROVR"; done
done
for L in $ELEC_LAMS; do add_link $REN suw1_l$L-s10_e01 $LAM suw1_l$L; done
add_link $REN sw-s10_e01 $LAM sw

# B: weakened starts x loss (random first: slightly slower), default renoise
for I in random ang30_pm05 ang30 pm05; do
    case $I in
        random)     IOVR="inference.init.method=random" ;;
        ang30)      IOVR="inference.init.angle_jitter_deg=30" ;;
        pm05)       IOVR="inference.init.pmag_jitter=0.5" ;;
        ang30_pm05) IOVR="inference.init.angle_jitter_deg=30 inference.init.pmag_jitter=0.5" ;;
    esac
    for LS in sw $(printf 'suw1_l%s ' $ELEC_LAMS); do add_run $WEAK $LS-$I "$(loss_ovr $LS) $IOVR"; done
done
for LS in sw $(printf 'suw1_l%s ' $ELEC_LAMS); do add_link $WEAK $LS-vertex $LAM $LS; done

PLOT_CMDS+=("studies/study_scripts/electron_power_report.py"
            "studies/study_scripts/tuning_report.py $RESULTS/$REN $RESULTS/$WEAK")
run_sweep
