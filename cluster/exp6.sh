#!/bin/bash
#SBATCH --job-name=vit-exp6
#SBATCH --partition=performance
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=20G
#SBATCH --time=00:45:00
#SBATCH --output="Results/Experiment 6/slurm-%j.log"
#SBATCH --error="Results/Experiment 6/slurm-%j.err"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Missing Python environment path}/bin/activate"
export PYTHONNOUSERSITE=1
umask 077
root="Results/Experiment 6/run-gpu-$SLURM_JOB_ID"
mkdir "$root"
cp provenance.txt "$root/"
scontrol -M "$SLURM_CLUSTER_NAME" show job "$SLURM_JOB_ID"
lscpu
nvidia-smi --query-gpu=name,driver_version,uuid,memory.total --format=csv
gcc --version
g++ --version
export TORCHINDUCTOR_COMPILE_THREADS=4
unset TORCH_LOGS
worker() {
    local stage=$1 batch=$2 mode=$3 path cache
    path="$root/${stage}_${mode}_$batch"
    mkdir "$path"
    cache=$(mktemp -d "${TMPDIR:-/tmp}/mc2-exp6-${SLURM_JOB_ID}-XXXXXX")
    export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton" CUDA_CACHE_PATH="$cache/cuda"
    if [[ "$stage" == profile && "$mode" == compiled ]]; then
        export TORCH_LOGS="graph_breaks,recompiles,graph_code,output_code,fusion,ir_pre_fusion,ir_post_fusion"
    else
        unset TORCH_LOGS
    fi
    echo "Starting $stage $mode $batch"
    srun --kill-on-bad-exit=0 python -u -m src.experiments.exp6 "$stage" "$batch" "$mode" "$path" 2>"$path/diagnostics.log"
}
worker validate 4 compiled
for large in 4096 256 16; do
    if worker validate "$large" compiled; then
        break
    else
        status=$?
        if [[ $status != 42 || $large == 16 ]]; then exit "$status"; fi
    fi
done
printf '%s\n' 4 "$large" > "$root/batches.txt"
for stage in bench profile; do
    for batch in 4 "$large"; do
        worker "$stage" "$batch" eager
        worker "$stage" "$batch" compiled
    done
done
touch "$root/DONE"
