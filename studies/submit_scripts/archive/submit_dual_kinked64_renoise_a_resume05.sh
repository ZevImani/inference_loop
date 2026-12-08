#!/bin/bash
#SBATCH -c 1
#SBATCH -t 0-02:00
#SBATCH -p iaifi_gpu
#SBATCH --mem=12G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_dual_kinked64_renoise_a_resume05_%j.log
#SBATCH --gres=gpu:1
#SBATCH --signal=SIGTERM@60

# Finish const_05 of submit_dual_kinked64_renoise.sh task 0 (then a separate script,
# submit_dual_kinked64_renoise_a.sh; job 50701263 hit the time limit
# after event_056). Runs the remaining events 57..63 into a temporary run dir, moves them
# into const_05/events/event_057..063, then rebuilds const_05/summary/ for all 64 events
# from the per-event files (elapsed for events 0..56 comes from the original log).

cd /n/home11/zimani/inference_loop

TAG=const_05
FRAC=0.5
N_TOTAL=64
OFFSET=57
SEED=0
ORIG_LOG=studies/logs/log_dual_kinked64_renoise_a_50701263.log

RUN_DIR=studies/results/dual_kinked64_renoise/$TAG
PART_NAME=dual_kinked64_renoise/${TAG}_part2
PART_DIR=studies/results/$PART_NAME

echo "========================================"
echo "$TAG (resume, events $OFFSET..$((N_TOTAL - 1)))"
echo "========================================"

START=$(date +%s)

conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c dual_kinked \
    n_events=$((N_TOTAL - OFFSET)) \
    event_offset=$OFFSET \
    seed=$SEED \
    run_name=$PART_NAME \
    inference.renoise.frac=$FRAC inference.renoise.schedule=constant || exit 1

conda run --no-capture-output -n ldm python3 -u - "$RUN_DIR" "$PART_DIR" "$ORIG_LOG" "$TAG" $OFFSET $N_TOTAL <<'EOF' || exit 1
import os, re, shutil, sys
import numpy as np

run_dir, part_dir, orig_log, tag = sys.argv[1:5]
offset, n_total = int(sys.argv[5]), int(sys.argv[6])
events_dir = os.path.join(run_dir, 'events')

# move part-2 events into place: part event_00k -> event_{offset+k}
for k in range(n_total - offset):
    src = os.path.join(part_dir, 'events', f'event_{k:03d}')
    dst = os.path.join(events_dir, f'event_{offset + k:03d}')
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    shutil.move(src, dst)

# per-event elapsed: first `offset` from the original log's const_05 section, rest from part 2
with open(orig_log) as f:
    section = f.read().split(f'\n{tag}  :', 1)[1]
elapsed = [float(t) for t in re.findall(r'^Total time: ([\d.]+)s', section, re.M)][:offset]
assert len(elapsed) == offset, f"found {len(elapsed)} timings in log, expected {offset}"
elapsed += list(np.load(os.path.join(part_dir, 'summary', 'summary.npz'))['elapsed'])

final_emds, final_mom, truth_mom, n_steps = [], [], [], []
for i in range(n_total):
    d = os.path.join(events_dir, f'event_{i:03d}', 'data_files')
    dist = np.load(os.path.join(d, 'dist_path.npy'))
    final_emds.append(dist[-1])
    n_steps.append(len(dist) - 1)
    final_mom.append(np.load(os.path.join(d, 'mom_path.npy'))[-1])
    truth_mom.append(np.load(os.path.join(d, 'truth_mom.npy')))

np.savez(os.path.join(run_dir, 'summary', 'summary.npz'),
         final_emds     = np.array(final_emds, dtype=np.float64),
         final_momentum = np.array(final_mom, dtype=np.float32),
         truth_momentum = np.array(truth_mom, dtype=np.float32),
         n_steps        = np.array(n_steps),
         elapsed        = np.array(elapsed, dtype=np.float64))
shutil.rmtree(part_dir)
print(f"Merged {n_total} events into {run_dir}/summary/summary.npz")
EOF

# summary.npz is complete now; regenerate the ranking + plots from it
conda run --no-capture-output -n ldm python3 -u studies/run_study.py -c dual_kinked \
    --plot_only run_name=dual_kinked64_renoise/$TAG

END=$(date +%s)
ELAPSED=$(( END - START ))
printf "%s done in %dh %02dm %02ds\n\n" \
    $TAG \
    $(( ELAPSED / 3600 )) $(( (ELAPSED % 3600) / 60 )) $(( ELAPSED % 60 ))
