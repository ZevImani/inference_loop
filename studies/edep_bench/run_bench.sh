#!/bin/bash
# Fixed-momentum edep-sim benchmark: simulate and image K events at each momentum of one macro made by
# make_macros.py, with the same edep-sim settings and event_saver.py crop/threshold as photons64/electrons64.
#
#   bash studies/edep_bench/run_bench.sh <particle> <which> <K> <n_momenta> [macro_dir] [out_dir]
#   e.g. srun --jobid=<ID> --overlap -n1 bash studies/edep_bench/run_bench.sh photon truth 32 128
#
# Output: <out_dir>/<particle>_<which>/batch_{,xz_,mom_,proc_}N.npy (batch size K, so one batch per
# momentum unless the saver drops an event; map images to momenta by batch_mom, not by position),
# plus <particle>_<which>.root and logs. Throughput (2026-12-09): sim ~280 events/s, saver ~6 events/s.
set -euo pipefail
P=$1; WHICH=$2; K=$3; N=$4
HERE=/n/home11/zimani/inference_loop/studies/edep_bench
MACROS=${5:-$HERE/macros}
OUT=${6:-/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_bench}
mkdir -p "$OUT/${P}_${WHICH}"
PDG=11; [ "$P" = photon ] && PDG=22
ROOT=$OUT/${P}_${WHICH}.root
start=$SECONDS
"$HERE/in_container.sh" "edep-sim -g ../../shower_classifier_clue/larblock.gdml -o $ROOT -e 0 $MACROS/${P}_${WHICH}.mac > $OUT/${P}_${WHICH}.sim.log 2>&1"
echo "$P $WHICH: sim done in $((SECONDS-start)) s ($(grep -c '/run/beamOn' $MACROS/${P}_${WHICH}.mac) momenta x $K)"
"$HERE/in_container.sh" "python3 event_saver.py -i $ROOT --pdgcode $PDG --crop 64 -b $K -n $((K*N)) -f $OUT/${P}_${WHICH} > $OUT/${P}_${WHICH}.saver.log 2>&1"
echo "$P $WHICH: saver done, $(ls $OUT/${P}_${WHICH}/batch_mom_*.npy | wc -l) batches, $(grep -c 'Bad events' $OUT/${P}_${WHICH}.saver.log || true) bad-event lines; total $((SECONDS-start)) s"
