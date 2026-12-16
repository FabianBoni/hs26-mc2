#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Missing virtual environment path}/bin/activate"
experiment=${1:?Missing experiment name}
shift
scontrol show job "$SLURM_JOB_ID"
nvidia-smi
lscpu
srun python -u -m src.experiments.run "$experiment" --run --threads "$SLURM_CPUS_PER_TASK" --out "Results/Experiment ${experiment#exp}/run-gpu-$SLURM_JOB_ID" "$@"
