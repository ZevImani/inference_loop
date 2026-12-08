#!/bin/bash
#SBATCH -J renoise_mps_benchmark
#SBATCH -c 6
#SBATCH -t 0-01:20
#SBATCH -p iaifi_gpu
#SBATCH --mem=18G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_renoise_mps_benchmark_%j.log
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# How many runs to pack on one A100, and whether CUDA MPS helps, before the renoise studies
# (~275 GPU-h at today's packing, on a 2-3 GPU budget). 4 single-projection runs keep the GPU ~95%
# busy by nvidia-smi but use 40 of its 80 GB; 2 dual runs, 35 GB. Without MPS the processes take turns on the GPU, so "95%
# busy" means some kernel is always running, not that the SMs are full -- each step's kernels are small
# (batch 32 of 16x16 latents). MPS lets kernels from different processes run at the same time.
#
# Phases: K copies of the default config (seeds 0..K-1) on the same first events, one core each.
#   single_k4       val        4 runs           <- current packing, baseline for single
#   single_k6       val        6 runs
#   dual_k2         dual_proj  2 runs           <- current packing, baseline for dual
#   single_k4_mps   val        4 runs, MPS
#   single_k6_mps   val        6 runs, MPS
#   dual_k4_mps     dual_proj  4 runs, MPS
# Throughput = optimizer steps per second summed over the K runs, counted only while all K are
# inferring (from each event's end time and elapsed), so the staggered starts and the tail don't bias
# it. The table goes to this log and to studies/results/renoise_mps_benchmark_<jobid>/benchmark.txt.
# Then set the sweeps from the winner, e.g. MPS with 6 single runs per GPU:
#   sbatch -c 6 --mem=14G --export=ALL,USE_MPS=1 studies/submit_scripts/submit_kinked512_renoise_sweep.sh
#
# Time: 20 val events ~6-9 min per single phase, 16 dual events ~7-14 min per dual phase (doubled dual
# early-stop cut: ~20 steps per event), plus ~1-2.5 min
# of staggered loads each -> ~65 min if MPS gains nothing -> -t 1h20.
# --mem: ~2.0 GiB per single run (4 packed peaked at 7.9 GiB, job 55479972) -> 6 runs ~12 GiB, plus up
# to 2 overlapping 3.1 GB load spikes (starts 30 s apart, loads ~43 s) -> 18G.
# GPU: 6 x ~10 GB single, 4 x ~17.5 GB dual (2 dual peaked at 34.2 GiB, job 56459723) -- both fit 80 GB.

cd /n/home11/zimani/inference_loop
source studies/submit_scripts/renoise_sweep_lib.sh

ROOT=studies/results/renoise_mps_benchmark_$SLURM_JOB_ID
VAL=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
DUAL=/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz
mkdir -p $ROOT
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name,compute_mode --format=csv,noheader)"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -lms 5000 \
    > $ROOT/gpu.csv &
SMI_PID=$!

phase() {   # $1 = phase name, $2 = study, $3 = dataset, $4 = n_events, $5 = K
    local NAME=$1 STUDY=$2 DATA=$3 N=$4 K=$5 k PIDS=()
    echo "$(date +%H:%M:%S) phase $NAME: $K x $STUDY, $N events, MPS=$MPS_ON"
    local T0=$(date +%s)
    for (( k = 0; k < K; k++ )); do
        conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c $STUDY \
            data.path=$DATA n_events=$N seed=$k run_name=$(basename $ROOT)/$NAME/r$k save_plots=false \
            > $ROOT/log_${NAME}_r$k.log 2>&1 &
        PIDS+=($!)
        sleep 30   # stagger LDM loads (host RAM spike)
    done
    if (( MPS_ON )); then   # MPS clients show as type M+C
        nvidia-smi | grep -E "M\+C|mps-server" | head -n $(( K + 1 ))
    fi
    wait ${PIDS[@]}
    echo "$NAME $K $MPS_ON $T0 $(date +%s)" >> $ROOT/phases.txt
    echo "$(date +%H:%M:%S) phase $NAME done in $(( $(date +%s) - T0 )) s"
}

phase single_k4     val       $VAL  20 4
phase single_k6     val       $VAL  20 6
phase dual_k2       dual_proj $DUAL 16 2
start_mps
phase single_k4_mps val       $VAL  20 4
phase single_k6_mps val       $VAL  20 6
phase dual_k4_mps   dual_proj $DUAL 16 4
stop_mps
kill $SMI_PID 2>/dev/null

conda run --no-capture-output -n ldm python3 - $ROOT <<'EOF' | tee $ROOT/benchmark.txt
import datetime, glob, os, sys
import numpy as np

root = sys.argv[1]
gpu = []
for line in open(os.path.join(root, 'gpu.csv')):
    try:
        ts, util, mem = [x.strip() for x in line.split(',')]
        gpu.append((datetime.datetime.strptime(ts, '%Y/%m/%d %H:%M:%S.%f').timestamp(), float(util), float(mem)))
    except ValueError:
        continue
gpu = np.array(gpu).reshape(-1, 3)

base = {}
print(f"{'phase':15s} {'K':>2s} {'MPS':>3s} {'steps/s':>8s} {'s/step/run':>10s} {'vs base':>7s} "
      f"{'window':>7s} {'util%':>6s} {'peak GiB':>8s}")
for name, k, mps, t0, t1 in (l.split() for l in open(os.path.join(root, 'phases.txt'))):
    k, t0, t1 = int(k), float(t0), float(t1)
    runs = []
    for run in sorted(glob.glob(os.path.join(root, name, 'r*'))):
        try:
            z = np.load(os.path.join(run, 'summary', 'summary.npz'))
        except FileNotFoundError:
            continue
        ends = np.array([os.path.getmtime(os.path.join(run, 'events', f'event_{i:03d}', 'data_files', 'final_img.npy'))
                         for i in range(len(z['elapsed']))])
        runs.append((ends - z['elapsed'], ends, z['n_steps'].astype(float)))
    if len(runs) < k:
        print(f"{name:15s} {k:2d} {mps:>3s}   only {len(runs)} of {k} runs finished, see {root}/log_{name}_r*.log")
        continue
    w0 = max(s[0] for s, e, n in runs)    # every run is inferring
    w1 = min(e[-1] for s, e, n in runs)   # until the first one finishes
    if w1 - w0 < 60:
        print(f"{name:15s} {k:2d} {mps:>3s}   runs overlapped for only {w1 - w0:.0f} s, no estimate")
        continue
    steps = sum((n * np.clip((np.minimum(e, w1) - np.maximum(s, w0)) / (e - s), 0, 1)).sum() for s, e, n in runs)
    thr = steps / (w1 - w0)
    g = gpu[(gpu[:, 0] >= w0) & (gpu[:, 0] <= w1)]
    peak = gpu[(gpu[:, 0] >= t0) & (gpu[:, 0] <= t1), 2].max(initial=0) / 1024
    key = name.split('_')[0]
    base.setdefault(key, thr)
    print(f"{name:15s} {k:2d} {mps:>3s} {thr:8.2f} {k / thr:10.2f} {thr / base[key]:6.2f}x "
          f"{(w1 - w0) / 60:5.1f}m {g[:, 1].mean():6.0f} {peak:8.1f}")
EOF
