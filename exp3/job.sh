#!/bin/bash
#SBATCH --job-name=vit-exp3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=exp3-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Pfad zur Python-Umgebung setzen}/bin/activate"
scontrol show job "$SLURM_JOB_ID"
nvidia-smi
srun python -u benchmark.py --device cuda --threads "$SLURM_CPUS_PER_TASK" --out "results/gpu-$SLURM_JOB_ID"
