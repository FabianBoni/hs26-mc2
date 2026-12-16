#!/bin/bash
#SBATCH --job-name=vit-exp5
#SBATCH --partition=performance
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output="Results/Experiment 5/slurm-%j.log"
#SBATCH --error="Results/Experiment 5/slurm-%j.err"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Missing Python environment path}/bin/activate"
export PYTHONNOUSERSITE=1
umask 077
root="Results/Experiment 5/run-gpu-$SLURM_JOB_ID"
mkdir "$root"
cp provenance.txt "$root/"
scontrol -M "$SLURM_CLUSTER_NAME" show job "$SLURM_JOB_ID"
lscpu
nvidia-smi --query-gpu=name,driver_version,uuid,memory.total --format=csv
worker() {
    srun --kill-on-bad-exit=0 python -u -m src.experiments.exp5 "$1" "$2" "$root"
}
batches=(4 16 256)
for batch in "${batches[@]}"; do
    worker validate "$batch"
done
for batch in 4096 2048 1024 512; do
    if worker validate "$batch"; then
        batches+=("$batch")
        break
    else
        status=$?
        if [[ $status != 42 ]]; then exit "$status"; fi
    fi
done
printf '%s\n' "${batches[@]}" > "$root/batches.txt"
for batch in "${batches[@]}"; do
    worker measure "$batch"
done
worker trace 4
worker trace "${batches[-1]}"
touch "$root/DONE"
