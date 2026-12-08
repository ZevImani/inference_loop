#!/bin/bash
#SBATCH -c 1                        # Number of cores (-c)
#SBATCH -t 0-06:00                  # Runtime in D-HH:MM, minimum of 10 minutes
#SBATCH -p iaifi_gpu                # Partition to submit to
#SBATCH --mem=10G                   # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH -o log_angle_sweep_%j.log    # File to which STDOUT (& STDERR) will be written, %j inserts jobid
#SBATCH --gres=gpu:1              	# Request GPUs (number and/or type)
#SBATCH --signal=SIGTERM@60       	# Terminate program @x seconds before time limit

conda run -n ldm python3 -u rerun_worst.py --n-sample 50 --emd-threshold 0.1