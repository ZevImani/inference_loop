#!/bin/bash
#SBATCH -J photon_match_pool
#SBATCH -p sapphire,shared
#SBATCH -c 16
#SBATCH -t 0-00:30
#SBATCH --mem=15G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_photon_match_pool_%j.log
#SBATCH --signal=B:SIGTERM@60
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Step 1 of the 256-pair γ vs p+e test (ROADMAP P9): simulate a large pool of photons that deposit as much
# energy in the crop as the energy-matched p+e events, then pick the look-alike of each p+e event. CPU only.
# Step 2 is submit_pe_vs_photon_256.sh (GPU fits).
#
#   1. edep-sim: N_CHUNKS x N photons, 55-100 MeV (flat), isotropic, otherwise the photons64 macro
#      (simpledet/test/photons/uniform_photon.mac) with a fixed seed per chunk. New events: the photon LDM
#      and the dE/dx classifiers have not seen them, and neither has any earlier fit.
#      Why 55-100: the p+e events deposit 58.8-84.9 MeV, so with the +-5% match a photon must deposit
#      55.9-89.2 MeV. A photon can't deposit more than its energy, so lower energies can't qualify, and
#      100 MeV is the top of the photon LDM's training range.
#   2. event_saver.py --min-edep/--max-edep: xy and xz images of the photons inside that window only
#      (same crop, threshold and diffusion as photons64).
#   3. match_photons.py: for each p+e event, the SW1-nearest photon among those with the same deposit to 5%,
#      each photon used once -> datasets/pe_dataset/pe_photon_matches_ematched256.npz, and
#      studies/study_plots/pe_vs_photon/{match_photons_ematched256.txt, plot_match_photons_ematched256.png}
#
# Steps 1-2 run as N_CHUNKS single-core processes of equal size, step 3 uses all the cores, so the 16 cores
# stay busy. The ROOT files go to node-local disk and are deleted (the seeds reproduce them).
# Disk: ~20-25k kept photons x 33 KB = ~0.7-0.9 GB in $POOL (lab storage); ~2.7 GB of ROOT files on the node.
#
# Time: login-node test 2026-12-16, 400 photons on one core: sim 5 s, images 39 s incl. start-up (~10/s),
#   26% kept (20% in a first test of 100). 6400 per chunk -> ~12 min, or ~17 min if 16 at once slow down.
#   Matching: ~2k candidates + 512 random photons x 256 p+e events at ~450 SW1/s per core (job 823242)
#   -> 2-4 min. Total ~15-21 min, estimated -> -t 0:30.
# Memory: event_saver.py 0.79 GiB per process (job 61370845) x 16 = 12.6 GiB -> 15G.
#
# Submit:  sbatch studies/submit_scripts/submit_photon_match_pool.sh
# Resubmit the same command to finish a job that died: finished chunks are skipped, the matching is redone.
# Small test without Slurm or matching:
#   POOL=<dir> N_CHUNKS=1 N=40 SKIP_MATCH=1 bash studies/submit_scripts/submit_photon_match_pool.sh

cd /n/home11/zimani/inference_loop

N_CHUNKS=${N_CHUNKS:-16}
N=${N:-6400}                    # simulated photons per chunk
EMIN=55; EMAX=100               # MeV, photon energy
DEP_MIN=55.8; DEP_MAX=89.2      # MeV deposited in the crop
SEED_BASE=202612160
TAG=ematched256
POOL=${POOL:-/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/photon_match_pool}
PE=datasets/pe_dataset/pe_val_$TAG.npz

SIF=/n/holystore01/LABS/iaifi_lab/Users/zimani/simpledet_petastorm.sif
EDEP=/n/home11/zimani/edep-sim/nutufts_edep_sim
MACRO=$EDEP/simpledet/test/photons/uniform_photon.mac

[ -f $PE ] || { echo "missing $PE (build_pe_dataset.py --tag $TAG)" >&2; exit 1; }
(( N <= 12800 )) || { echo "N > 12800 would overlap the next chunk's batch numbers" >&2; exit 1; }
mkdir -p $POOL || exit 1
LOCAL=$(mktemp -d -p /scratch photon_pool_XXXXXX 2>/dev/null || mktemp -d -p /tmp photon_pool_XXXXXX) || exit 1
trap 'rm -rf "$LOCAL"' EXIT
trap 'echo "stopped before the end; resubmit to finish"; kill $(jobs -p) 2>/dev/null; exit 1' TERM

chunk() {   # $1 = chunk index: simulate, make images, mark as done
    local i=$1 SEED=$(( SEED_BASE + $1 )) T0=$SECONDS T1
    local MAC=$LOCAL/chunk_$i.mac ROOTFILE=$LOCAL/chunk_$i.root LOG=$LOCAL/chunk_$i.log
    sed -e "s#^/edep/random/timeRandomSeed#/edep/random/randomSeed $SEED#" \
        -e "s#^/gps/ene/min .*#/gps/ene/min $EMIN MeV#" \
        -e "s#^/gps/ene/max .*#/gps/ene/max $EMAX MeV#" $MACRO > $MAC
    if ! { grep -q "^/edep/random/randomSeed $SEED$" $MAC && grep -q "^/gps/ene/min $EMIN MeV$" $MAC \
           && grep -q "^/gps/ene/max $EMAX MeV$" $MAC; }; then
        echo "chunk $i: macro edits failed"; return 1
    fi
    local RUN=(singularity exec --cleanenv -B /n/home11/zimani -B /n/holystore01/LABS/iaifi_lab/Users/zimani
               -B $LOCAL $SIF bash -c)
    local SETUP="set -o pipefail; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
                 cd $EDEP && source setenv_py3_container.sh > /dev/null; cd simpledet/test"
    "${RUN[@]}" "$SETUP
        edep-sim -g ../../shower_classifier_clue/larblock.gdml -o $ROOTFILE -e $N $MAC" > $LOG 2>&1 \
        || { echo "chunk $i: edep-sim FAILED"; tail -n 5 $LOG; return 1; }
    T1=$SECONDS
    "${RUN[@]}" "$SETUP
        python3 event_saver.py -i $ROOTFILE --pdgcode 22 --crop 64 -b 128 -s 0 -n $N --first-batch $(( i * 100 )) \
            --min-edep $DEP_MIN --max-edep $DEP_MAX -f $LOCAL/images_$i" > $LOG 2>&1 \
        && grep -q '^DONE' $LOG || { echo "chunk $i: event_saver.py FAILED"; tail -n 5 $LOG; return 1; }
    cp $LOCAL/images_$i/*.npy $POOL/ || { echo "chunk $i: copy FAILED"; return 1; }
    rm -rf $ROOTFILE $LOCAL/images_$i
    touch $POOL/chunk_$i.done
    echo "chunk $i: $(grep 'Edep window' $LOG); sim $(( T1 - T0 )) s, images $(( SECONDS - T1 )) s"
}

echo "$(date '+%m-%d %H:%M') host $(hostname): $N_CHUNKS chunks x $N photons, local disk $LOCAL, pool $POOL"
PIDS=()
for (( i = 0; i < N_CHUNKS; i++ )); do
    [ -f $POOL/chunk_$i.done ] && { echo "chunk $i: already done"; continue; }
    chunk $i &
    PIDS+=($!)
done
FAIL=0
for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
(( FAIL )) && { echo "some chunks failed; no matching. Resubmit to redo them"; exit 1; }
echo "$(date '+%m-%d %H:%M') pool done after $(( SECONDS / 60 )) min"
[ -n "$SKIP_MATCH" ] && exit 0

source ~/miniconda3/etc/profile.d/conda.sh && conda activate ldm
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
T0=$SECONDS
python -u studies/study_scripts/match_photons.py --tag $TAG --edep-tol 0.05 --photons $POOL || { echo "matching FAILED"; exit 1; }
echo "$(date '+%m-%d %H:%M') matched in $(( SECONDS - T0 )) s; total $(( SECONDS / 60 )) min"
