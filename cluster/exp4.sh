#!/bin/bash
#SBATCH --job-name=vit-exp4
#SBATCH --partition=performance
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output="Results/Experiment 4/slurm-%j.log"
#SBATCH --error="Results/Experiment 4/slurm-%j.err"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1
mode=${1:-exp4}
device=cuda
name="run-gpu-$SLURM_JOB_ID"
options=(--steps 5 --warmup 3 --repeats 3)
case "$mode" in
    validate) name="validation-$SLURM_JOB_ID"; options=(--steps 1 --warmup 1 --repeats 3) ;;
    cpu) device=cpu; name="run-cpu-$SLURM_JOB_ID" ;;
    exp4) ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
if [[ "$device" == cpu ]]; then VENV="${VENV:?}-cpu"; fi
source "${VENV:?}/bin/activate"
export PYTHONPATH="$PWD/.overlay/lib/python3.12/site-packages"
scontrol -M "$SLURM_CLUSTER_NAME" show job "$SLURM_JOB_ID"
lscpu
if [[ "$device" == cuda ]]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
srun python -u - "$device" <<'PY'
import sys
import torch
import torchvision
from torch.profiler import ProfilerActivity, supported_activities

print(sys.version, torch.__version__, torchvision.__version__, torch.version.cuda)
print(supported_activities())
if sys.argv[1] == "cuda":
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible CUDA device.")
    if ProfilerActivity.CUDA not in supported_activities():
        raise RuntimeError("CUDA profiling unavailable.")
    print(torch.cuda.get_device_properties(0))
PY
srun python -u -m src.experiments.run exp4 --run --device "$device" \
    --threads "$SLURM_CPUS_PER_TASK" --batches 64 --trace \
    --out "Results/Experiment 4/$name" "${options[@]}"
