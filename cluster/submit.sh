#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  exp3) script=cluster/exp3.sh ;;
  exp4|exp5) script=cluster/single_gpu.sh ;;
  *) echo "Usage: bash cluster/submit.sh exp3|exp4|exp5 [options]" >&2; exit 2 ;;
esac
folder="Results/Experiment ${1#exp}"
mkdir -p "$folder"
sbatch --output="$folder/slurm-%j.log" "$script" "$@"
