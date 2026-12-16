#!/bin/bash
#SBATCH --job-name=vit-cpu
#SBATCH --clusters=calc-cpu
#SBATCH --partition=cpu-daily
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
set -euo pipefail
case "${1:-}" in
    1|2) experiment=$1 ;;
    *) echo "Usage: sbatch -M calc-cpu cluster/exp12_cpu.sh 1|2" >&2; exit 2 ;;
esac
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Set VENV to the CPU environment}/bin/activate"
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
: "${PLACES365_ROOT:?Set PLACES365_ROOT to the shared Places365 directory}"
srun python -u -m "src.experiments.exp$experiment" \
    --out "Results/Experiment $experiment/run-cpu-$SLURM_JOB_ID"
