#!/bin/bash
#SBATCH -c 1                	# Number of cores (-c)
#SBATCH -t 0-01:00      	    # Runtime in D-HH:MM; slicedW_vs_emd sweeps + val_exact (job 54912345) took 17 min, plus ~7k unbalanced Sinkhorn calls here
#SBATCH -p iaifi_gpu			# Partition to submit to
#SBATCH --mem=4G          	# 54912345 MaxRSS 1.9 GB; LDM checkpoint load spikes to ~3.1 GB
#SBATCH -o zslurm_%j.out  	 	# File to which STDOUT will be written, %j inserts jobid
#SBATCH -e zslurm_%j.err  	 	# File to which STDERR will be written, %j inserts jobid
#SBATCH --gres=gpu:1	 		# Request GPUs (number and/or type)
#SBATCH --signal=SIGTERM@60		# Terminate program @x seconds before time limit

cd /n/home11/zimani/inference_loop/paper_plots/compare_losses/unbalanced_sliced
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

conda run --no-capture-output -n ldm python3 -u unbalanced_study.py
