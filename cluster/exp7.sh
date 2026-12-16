#!/bin/bash
#SBATCH --job-name=vit-exp7
#SBATCH --partition=performance
#SBATCH --nodelist=calc-g-008
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=00:45:00
#SBATCH --output="Results/Experiment 7/slurm-%j.log"
#SBATCH --error="Results/Experiment 7/slurm-%j.err"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Missing Python environment path}/bin/activate"
export PYTHONNOUSERSITE=1
umask 077
root="Results/Experiment 7/run-gpu-$SLURM_JOB_ID"
mkdir "$root"
cp provenance.txt "$root/"
scontrol -M "$SLURM_CLUSTER_NAME" show job "$SLURM_JOB_ID"
lscpu
nvidia-smi --query-gpu=name,driver_version,uuid,memory.total --format=csv
for stage in validate measure profile; do
    srun python -u -m src.experiments.exp7 "$root" "$stage" 2>"$root/$stage.log"
done
touch "$root/DONE"
