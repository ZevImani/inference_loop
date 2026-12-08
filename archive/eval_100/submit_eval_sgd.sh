#!/bin/bash
#SBATCH -c 1                        # Number of cores (-c)
#SBATCH -t 0-05:00                  # Runtime in D-HH:MM, minimum of 10 minutes
#SBATCH -p iaifi_gpu                # Partition to submit to
#SBATCH --mem=10G                   # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH -o eval_100_%j.log     		# File to which STDOUT (& STDERR) will be written, %j inserts jobid
#SBATCH --gres=gpu:1               	# Request GPUs (number and/or type)
#SBATCH --signal=SIGTERM@60       	# Terminate program @x seconds before time limit

## Evaluate projection-method inference on 100 events
## Changes: separate per-projection EMD losses, best-loss momentum tracking, conditional restart (threshold=1.0)
OUT=proj_results_2loss/eval_proj_100_results.npz

conda run -n ldm python3 -u eval_sgd_100.py -n 100 --out "$OUT"
conda run -n ldm python3 -u plot_eval_100.py --results "$OUT"
