#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=mc2-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?VENV setzen}/bin/activate"
experiment=${1:?Experiment angeben}
shift
scontrol show job "$SLURM_JOB_ID"
nvidia-smi
lscpu
srun python -u run.py "$experiment" --run --threads "$SLURM_CPUS_PER_TASK" --out "results/$experiment-$SLURM_JOB_ID" "$@"
