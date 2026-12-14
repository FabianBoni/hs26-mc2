#!/bin/bash
#SBATCH --job-name=vit-exp3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Missing Python environment path}/bin/activate"
scontrol show job "$SLURM_JOB_ID"
nvidia-smi
srun python -u -m src.experiments.exp3 --device cuda --threads "$SLURM_CPUS_PER_TASK" --output_dir "Results/Experiment 3/run-gpu-$SLURM_JOB_ID"
