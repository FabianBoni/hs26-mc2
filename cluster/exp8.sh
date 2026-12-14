#!/bin/bash
#SBATCH --job-name=vit-exp8
#SBATCH --partition=performance
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --time=00:45:00
#SBATCH --output="Results/Experiment 8/slurm-%j.log"
#SBATCH --error="Results/Experiment 8/slurm-%j.err"
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "${VENV:?Missing Python environment path}/bin/activate"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$HOME/hs26-mc2/exp4-20261214/.overlay/lib/python3.12/site-packages"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PLACES365_ROOT="$PWD/data/places365"
umask 077
root="Results/Experiment 8/run-gpu-$SLURM_JOB_ID"
mkdir "$root"
cp provenance.txt hyp "$root/"
scontrol -M "$SLURM_CLUSTER_NAME" show job "$SLURM_JOB_ID"
lscpu
nvidia-smi --query-gpu=name,driver_version,uuid,memory.total --format=csv
df -h . /tmp /dev/shm
if [[ ! -f "$PLACES365_ROOT/subset.csv" ]]; then
    mkdir -p "$PLACES365_ROOT"
    tar xf data/train.tar -C "$PLACES365_ROOT"
fi
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/vit8-$SLURM_JOB_ID.XXXXXXXX")
trap 'python -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
for stage in validate measure profile; do
    srun python -u -m src.experiments.exp8 "$root" "$stage" "$scratch/places365" 2>"$root/$stage.log"
done
touch "$root/DONE"
