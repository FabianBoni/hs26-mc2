#!/bin/bash
#SBATCH --job-name=vit-exp3-cpu
#SBATCH --clusters=calc-cpu
#SBATCH --partition=cpu-daily
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH --time=00:20:00
#SBATCH --output="Results/Experiment 3/slurm-cpu-%j.log"
#SBATCH --error="Results/Experiment 3/slurm-cpu-%j.err"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
bash cluster/exp3.sh cpu
