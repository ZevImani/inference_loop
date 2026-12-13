#!/bin/bash
#SBATCH -J fidelity_baselines
#SBATCH -c 1
#SBATCH -t 0-00:45
#SBATCH -p iaifi_gpu
#SBATCH --mem=8G
#SBATCH -o /n/home11/zimani/inference_loop/studies/logs/log_fidelity_baselines_%j.log
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=Zeviel.Imani@tufts.edu

# Two short paper checks in one GPU job, one after the other (2026-12-13; no inference runs):
#  1. P2 proton LDM fidelity: paper_plots/ldm_fidelity/ldm_fidelity.py at its defaults (4096 val events,
#     one generated image each at the true momentum; observables, kink rates, reco ResNet on generated vs
#     real, ResNet-feature Fréchet distance / MMD / Sinkhorn with a train-vs-val floor, nearest training
#     neighbors over 400 training batches) -> paper_plots/ldm_fidelity/{ldm_fidelity.txt, .npz, plot_*.png}
#  2. P4 baselines: studies/study_scripts/baselines_report.py (reco ResNet on the held-out val/kinked events
#     of the final-config runs, on CPU; hull = the runs' step 0) -> studies/study_plots/baselines/
# Step 2 doesn't need the GPU but takes ~2 min, so it rides along rather than waiting in a second queue.
#
# Sizing (ESTIMATED; neither has run): fidelity ~8-12 min (script docstring: 50-step DDIM at ~20-30
# images/s on an A100 slice for 4096 images, ~1 min LDM load, ~1 min CPU observables, minutes of
# training-set streaming for the neighbors); baselines ~2 min -> -t 0-00:45 (generous because unmeasured;
# record the real times from this job's log in FINDINGS §6). -c 1: one Python process each, no DataLoader
# workers; the fidelity observables run serially (--workers 1, ~4.5 ms/image measured on the login node).
# --mem: LDM load peaks at 3.1 GiB host RSS (FINDINGS §6) + images and a training chunk < 1 GiB -> 8G.
#
# Submit: sbatch studies/submit_scripts/submit_fidelity_baselines.sh
# Redraw later on the login node: python paper_plots/ldm_fidelity/ldm_fidelity.py --replot
#                                 python studies/study_scripts/baselines_report.py --replot

cd /n/home11/zimani/inference_loop
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ldm
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

T0=$(date +%s)
python -u paper_plots/ldm_fidelity/ldm_fidelity.py --workers 1 \
    && echo "fidelity done in $(( ($(date +%s) - T0) / 60 )) min" || echo "fidelity FAILED"

T1=$(date +%s)
python -u studies/study_scripts/baselines_report.py \
    && echo "baselines done in $(( ($(date +%s) - T1) / 60 )) min" || echo "baselines FAILED"
