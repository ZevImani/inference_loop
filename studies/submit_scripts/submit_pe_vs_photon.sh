#!/bin/bash
#SBATCH -J pe_vs_photon
#SBATCH -c 4
#SBATCH -t 0-03:20
#SBATCH -p iaifi_gpu
#SBATCH --mem=14G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_pe_vs_photon_%A_%a.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# γ vs p+e hypothesis test (ROADMAP P8/P9). Question: fitting the same image once as a proton + electron
# from a common vertex and once as a single photon, does the loss difference ΔL = L(γ) − L(p+e) (from
# fresh LDM samples at each hypothesis's best momenta) tell a co-linear p+e overlay from a photon that
# looks like it? Also gives the p+e fit accuracy on the p+e events (P8).
#
# Grid: 2 loss arms x 2 event sets x 2 hypotheses = 8 fits, all seed 0, inference.min_distance=0
# (sweep convention; tuning_report.py can replay thresholds), event_offset 0 (the loaders take the first N):
#   arm      sw       inference.loss.name=sw (the default; explicit so a default change can't move it)
#            suw1l10  inference.loss.name=suw1 inference.loss.kwargs.lam=10
#   events   pe128    -c pe          n_events=128  datasets/pe_dataset/pe_val.npz (all 128 overlays: 64 at
#                                                  3D angle 0–10°, 64 at 10–90°; val batches 100–139, held out)
#            g64      -c pe_photons  n_events=64   datasets/pe_dataset/pe_photon_matches.npz (all 64 SW1-matched
#                                                  photons, match_photons.py)
#   hyp      hpe      inference.tracks=[proton,electron] inference.init.method=pe
#            hg       inference.particle=photon inference.tracks=[photon]
# Runs are filed as studies/results/pe_vs_photon/pe_<arm>_<events>_<hyp>/ (the sweep library files every
# run as <root>/<tag>), e.g. pe_vs_photon/pe_sw_pe128_hpe, pe_vs_photon/pe_suw1l10_g64_hg.
#
# Layout: one array task (one A100) per loss arm. Its 4 fits run packed on the GPU (shared claim queue of
# renoise_sweep_lib.sh, 4 slots = -c 4), and once all 4 have finished the same task runs, on the same GPU,
#   1. hypothesis_rescore.py --B 64 on each of the arm's 4 roots (one process per root, so a timed-out
#      rescore resumes per root), log studies/logs/log_pe_vs_photon_<jobid>_rescore_<arm>.log;
#   2. pe_vs_photon_report.py --label <arm> -> studies/study_plots/pe_vs_photon/<arm>/ (CPU, seconds).
# The rescore needs the GPU, so it can't go in the library's CPU plot job; running it at the end of the
# arm's own task saves a second GPU queue wait.
#
# Time (modelled from measured rates; per task = per arm):
#   Solo rates, interactive job 27803 (A100 MIG 3g.20gb, batch 32, 40 steps, default renoise, 2026-12-08):
#   p+e 46 s/event (sw), 48 (suw1 λ10); γ 22 s/event. A MIG 3g slice runs one fit about as fast as a full
#   A100 does (electron solo on a full A100 ≈ 43.3 / 1.88 ≈ 23 s/event, same architecture as the photon LDM).
#   Packing: per-run slowdown ≈ max(1, 0.47 x runs on the GPU): electron_val128_unbal_lam wall_time.txt,
#   4 runs/GPU 5540 s = 43.3 s/event (1.88x), 3 runs/GPU 4180 s = 32.7 s/event (1.42x, job 60384557).
#   A p+e fit runs its two LDMs one after the other in one process, so it loads the GPU like one single
#   fit, only for twice as long (assumed; not measured packed).
#   Solo per run: pe128_hpe 1.64 h (sw) / 1.71 h (suw1), pe128_hg 0.78 h, g64_hpe 0.82 / 0.85 h, g64_hg 0.39 h.
#   Packed 4 -> 3 -> 2 -> 1 as runs finish: g64_hg ends at 0.74 h, pe128_hg 1.29 h, g64_hpe ~1.33 h,
#   pe128_hpe 2.14 h (sw) / 2.21 h (suw1), + ~3 min start stagger and LDM loads.
#   Rescore (modelled, unmeasured): ~0.6 s per no-grad B=64 10-step chain per track (2/3 of a 0.95 s
#   no-renoise grad step at batch 32, FINDINGS §6 2026-10-22); 3 momentum sets (fit, init, truth when the
#   hypothesis matches) -> 128x3.6 + 128x1.2 + 64x2.4 + 64x1.8 s ≈ 15 min, + 6 LDM loads x 50 s ≈ 20 min.
#   Task total ≈ 2.65 h -> -t 3h20 (1.26x). A rescore root only starts with > 15 min left; otherwise the
#   task stops and a resubmission does just the rescore + report.
#   With 1 GPU: sbatch --array=0-1%1 submit_pe_vs_photon.sh (the arms run one after the other, ~5.3 h).
# Memory: p+e process MaxRSS 3.6 GiB (job 27803 step 0: p+e loads, two LDMs, and the rescore); single-LDM
#   runs ≤ 2.3 GiB each when packed (4 runs 9.25 GiB, job 59356039; 6.6–7.7 GiB, job 60387155).
#   2 x 3.6 + 2 x 2.3 = 11.8 GiB -> --mem=14G (1.19x). The two p+e runs are listed apart, so their
#   60 s-staggered starts don't load four LDMs at once.
# GPU memory: 2 p+e x 17.1 GiB reserved + 2 γ x 9.3 (job 27803) + 4 CUDA contexts ≈ 55 GiB; iaifi_gpu
#   nodes are all A100-SXM4-80GB (sinfo, 2026-12-08). Won't fit a 40 GB card.
# CPU: -c 4, one core per packed run (4-run packed jobs used 3.5–3.8 cores: 59356039, 60387155). The job
#   average will be lower (~50–60%): pe128_hpe runs alone for its last ~50 min, then the rescore runs alone.
# Disk: events/ kept (PACK_EVENTS=0): hypothesis_rescore.py reads events/event_*/data_files. ~0.3 MB/event
#   (7 files with save_plots=false), 768 events ≈ 0.25 GB. Home had 14 GB free on 2026-12-08 (df -h ~).
# GPU budget: 2 GPUs (array 0-1). Nothing else of ours was queued on 2026-12-08.
#
# Resubmit (same command): finished fits (summary/eval.npz) are skipped, a root whose rescore.npz is newer
# than its summary.npz isn't rescored again, and the report is always redrawn. A second submission exits
# while the first is still queued or running. One arm only: sbatch --array=0 --export=ALL,ARMS=suw1l10 ...
# Energy-matched event set (EVSET=ematched): the same grid on pe_val_ematched.npz (p+e deposit <= 85 MeV,
#   build_pe_dataset.py --max-edep-sum 85 --tag ematched) and pe_photon_matches_ematched.npz (photons with
#   the same deposit to ±5%, then SW1-nearest; match_photons.py --tag ematched --edep-tol 0.05). Results root
#   pe_vs_photon_ematched/, reports study_plots/pe_vs_photon/ematched_<arm>/. Give it its own job name so the
#   duplicate check doesn't see the base set:
#     sbatch -J pe_vs_photon_ematched --export=ALL,EVSET=ematched studies/submit_scripts/submit_pe_vs_photon.sh
#   Same 128 + 64 events per arm, so the same time and memory.
# Per-run logs: studies/logs/log_pe_vs_photon_<jobid>_pe_vs_photon_<tag>.log
# By hand (rescore: GPU; report: CPU, seconds), e.g. for the sw arm:
#   R=studies/results/pe_vs_photon
#   python studies/study_scripts/hypothesis_rescore.py --B 64 $R/pe_sw_pe128_hpe $R/pe_sw_pe128_hg $R/pe_sw_g64_hpe $R/pe_sw_g64_hg
#   python studies/study_scripts/pe_vs_photon_report.py --label sw --pe-hpe $R/pe_sw_pe128_hpe \
#       --pe-hg $R/pe_sw_pe128_hg --g-hpe $R/pe_sw_g64_hpe --g-hg $R/pe_sw_g64_hg

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

EVSET=${EVSET:-}       # '' (pe_val.npz) or ematched (pe_val_ematched.npz)
SFX=${EVSET:+_$EVSET}
NAME=pe_vs_photon$SFX  # = the job name (-J pe_vs_photon_ematched for EVSET=ematched)
N_EVENTS=128          # per run: RUN_NEV below
SEED=0
PACK_EVENTS=0         # the rescore reads events/
ROOT=pe_vs_photon$SFX
PE_DATA=datasets/pe_dataset/pe_val$SFX.npz
G_DATA=datasets/pe_dataset/pe_photon_matches$SFX.npz
for f in $PE_DATA $G_DATA; do [ -f $f ] || { echo "missing $f (EVSET=$EVSET)" >&2; exit 1; }; done
if [ "$SLURM_JOB_NAME" != "$NAME" ]; then
    echo "job name '$SLURM_JOB_NAME' != '$NAME': submit with -J $NAME (the duplicate check uses it)" >&2; exit 1
fi
ARMS=(${ARMS:-sw suw1l10})
ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
case $ARM in
    sw|suw1l10) ;;
    "") echo "task $SLURM_ARRAY_TASK_ID: no arm (ARMS=${ARMS[*]}); exiting"; exit 0 ;;
    *)  echo "unknown arm '$ARM' (expected sw or suw1l10)" >&2; exit 1 ;;
esac

arm_ovr() {   # $1 = loss arm -> overrides
    case $1 in
        sw)      echo "inference.loss.name=sw" ;;
        suw1l10) echo "inference.loss.name=suw1 inference.loss.kwargs.lam=10" ;;
    esac
}

hyp_ovr() {   # $1 = hypothesis -> overrides
    case $1 in
        hpe) echo "inference.tracks=[proton,electron] inference.init.method=pe" ;;
        hg)  echo "inference.particle=photon inference.tracks=[photon]" ;;
    esac
}

RUN_NEV=()   # n_events per run, same index as the library's run list
pe_run() {   # $1 = arm, $2 = event set, $3 = hypothesis
    case $2 in
        pe128) STUDY=pe;         DATA=$PE_DATA; local N=128 ;;
        g64)   STUDY=pe_photons; DATA=$G_DATA;  local N=64 ;;
    esac
    # renoise.min=0.1: the default until 2026-12-13 (the proton default is now 0.4); pinned so new runs
    # (e.g. a second seed) pair with the 2026-12-08/10 runs.
    add_run $ROOT pe_$1_$2_$3 "inference.min_distance=0 inference.renoise.min=0.1 $(arm_ovr $1) $(hyp_ovr $3)"
    RUN_NEV[${#TAGS[@]} - 1]=$N
}

# The library passes one n_events to every run; give each run its own (bash locals are visible to the
# functions run_one calls, so run_body and wall_time.txt see the right count).
eval "_lib_run_one() $(declare -f run_one | sed 1d)"
run_one() { local N_EVENTS=${RUN_NEV[$1]}; _lib_run_one "$1"; }

# Longest first, p+e and γ alternating so the two two-LDM loads don't overlap.
pe_run $ARM pe128 hpe
pe_run $ARM pe128 hg
pe_run $ARM g64   hpe
pe_run $ARM g64   hg

run_sweep   # fits; returns when this task's slots are done

# ── rescore + report for this arm ────────────────────────────────────────────────────────────────────
RUNS=($RESULTS/$ROOT/pe_${ARM}_pe128_hpe $RESULTS/$ROOT/pe_${ARM}_pe128_hg
      $RESULTS/$ROOT/pe_${ARM}_g64_hpe   $RESULTS/$ROOT/pe_${ARM}_g64_hg)
RLOG=$LOG_DIR/log_${NAME}_${SLURM_ARRAY_JOB_ID}_rescore_${ARM}.log
for R in "${RUNS[@]}"; do
    if [ ! -f $R/summary/eval.npz ]; then
        echo "$(date '+%m-%d %H:%M') arm $ARM: $R not finished; resubmit this script to finish it, then rescore"
        exit 0
    fi
done
for R in "${RUNS[@]}"; do
    [ -f $R/rescore.npz ] && [ $R/rescore.npz -nt $R/summary/summary.npz ] && continue
    LEFT=$(( END_TIME - $(date +%s) ))
    if (( LEFT < 900 )); then
        echo "$(date '+%m-%d %H:%M') arm $ARM: $(( LEFT / 60 )) min left, not starting the rescore of $R; resubmit"
        exit 0
    fi
    echo "$(date '+%m-%d %H:%M') rescore $R  (log $RLOG)"
    T0=$(date +%s)
    conda run --no-capture-output -n ldm python3 -u studies/study_scripts/hypothesis_rescore.py --B 64 $R >> $RLOG 2>&1 \
        || { echo "rescore of $R FAILED, see $RLOG"; exit 1; }
    echo "$(date '+%m-%d %H:%M') rescored $R in $(( ($(date +%s) - T0) / 60 )) min"
done
LABEL=${EVSET:+${EVSET}_}$ARM
echo "$(date '+%m-%d %H:%M') report -> studies/study_plots/pe_vs_photon/$LABEL/"
conda run --no-capture-output -n ldm python3 -u studies/study_scripts/pe_vs_photon_report.py --label $LABEL \
    --pe $PE_DATA --matches $G_DATA \
    --pe-hpe ${RUNS[0]} --pe-hg ${RUNS[1]} --g-hpe ${RUNS[2]} --g-hg ${RUNS[3]} >> $RLOG 2>&1 \
    && echo "report done (log $RLOG)" || echo "report FAILED, see $RLOG"
