#!/bin/bash
#SBATCH -c 1                	# Number of cores (-c)
#SBATCH -t 0-01:30      	    # Runtime in D-HH:MM, minimum of 10 minutes
#SBATCH -p iaifi_gpu			# Partition to submit to
#SBATCH --mem=6000          	# Memory pool for all cores (see also --mem-per-cpu)
#SBATCH -o zslurm_%j.out  	 	# File to which STDOUT will be written, %j inserts jobid
#SBATCH -e zslurm_%j.err  	 	# File to which STDERR will be written, %j inserts jobid
#SBATCH --gres=gpu:1	 		# Request GPUs (number and/or type)
#SBATCH --signal=SIGTERM@60		# Terminate program @x seconds before time limit

cd /n/home11/zimani/inference_loop/paper_plots/compare_losses/slicedW_vs_emd
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

conda run --no-capture-output -n ldm python3 -u sweeps_nproj.py
conda run --no-capture-output -n ldm python3 -u val_exact.py
