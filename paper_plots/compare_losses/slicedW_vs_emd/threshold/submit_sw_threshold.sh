#!/bin/bash
#SBATCH -c 1                	# Number of cores (-c)
#SBATCH -t 0-02:00      	    # Runtime in D-HH:MM, minimum of 10 minutes
#SBATCH -p iaifi_gpu			# Partition to submit to
#SBATCH --mem=4G           	# Memory pool for all cores (see also --mem-per-cpu)
#SBATCH -o zslurm_%j.out  	 	# File to which STDOUT will be written, %j inserts jobid
#SBATCH -e zslurm_%j.err  	 	# File to which STDERR will be written, %j inserts jobid
#SBATCH --gres=gpu:1	 		# Request GPUs (number and/or type)
#SBATCH --signal=SIGTERM@60		# Terminate program @x seconds before time limit
#SBATCH --mail-type=END,FAIL		# Email when the job finishes or fails
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

cd /n/home11/zimani/inference_loop/paper_plots/compare_losses/slicedW_vs_emd/threshold
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

conda run --no-capture-output -n ldm python3 -u sw_threshold.py "$@"
