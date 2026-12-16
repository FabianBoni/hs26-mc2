# HPC Mini-Challenge 2 · SmallViT on Places365

I completed the measurements for all eight mandatory experiments. I can regenerate the reports on a CPU without Places365, the private input tensors or access to Calculon. I keep the [assignment](resources/assignment.md) and [background reading](background/background.pdf) for reference.

## Reproduce the reports

I start in the project root with Python 3.11 or later and Graphviz (`dot` on the system path). The checksum command uses only the Python standard library.

```bash
python -m src.utils.verify_reports
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
dot -V
python -m src.utils.verify_reports --execute
```

I tested reporting with Python 3.14.10, PyTorch 2.15.0, torchvision 0.29.2, pandas 3.1.2, NumPy 2.5.5, Matplotlib 3.11.2, nbclient 0.11.0 and Graphviz 16.1.3. I use compatible PyTorch and torchvision builds. I only need CUDA for new GPU measurements.

The command runs each notebook in a fresh kernel with CUDA hidden. It checks the regenerated tables against the archives, verifies the new PNGs and leaves the notebook files unchanged. I write regenerated results to `Results/Experiment N/run-report/`. To inspect interactively, I launch `jupyter lab`, open the notebooks in order and leave `RUN_EXPERIMENTS = False` in 1, 2 and 4. I use a copy if I want to save new cell outputs.

| Notebook | What I measured | Archived inputs under each results directory |
|---|---|---|
| [1 · SmallViT](Experiment%201/experiment_1.ipynb) | Learning on four images, validation and checkpointing | Logs, first-run CSV, checkpoint and figures |
| [2 · CPU profiling](Experiment%202/experiment_2.ipynb) | Step time, variability and operator costs by shape | Medians, repeat windows, CPU traces and DOT graph |
| [3 · CPU and GPU](Experiment%203/experiment_3.ipynb) | Resident training and transfer time | `cpu/` and `comparisons/inputs/` for local 3KewHF and Calculon 408485 / 296455 |
| [4 · Profiling overhead](Experiment%204/experiment_4.ipynb) | Four forward-pass configurations | `cpu_batch4/`, `cpu_batch64/` and `comparisons/inputs/` for 408517 / 296464 |
| [5 · Batch size](Experiment%205/experiment_5.ipynb) | Throughput, latency, utilization and memory | `comparisons/run-gpu-296504/inputs/` |
| [6 · Compilation](Experiment%206/experiment_6.ipynb) | Startup, steady state, fusion and break-even | `comparisons/296510/inputs/` |
| [7 · SDPA](Experiment%207/experiment_7.ipynb) | Attention backends and complete training steps | `comparisons/296519/inputs/` |
| [8 · Data loading](Experiment%208/experiment_8.ipynb) | Workers, transfers, storage and GPU gaps | `comparisons/296520/inputs/` |

I have left the scientific reflection for Experiment 8 and my final reflection open. The three optional notebooks are outlines.

## Evidence and limits

I prefer the original job with its `DONE` marker and otherwise read its compact copy. I store CSVs and small metadata directly and read large traces and compiler logs through gzip. I regenerate kernel tables from trace events. I keep the early CPU baseline separate from the ten-repeat local run in Experiment 3. Experiment 6 reads the Experiment 5 summary from job 296504. Experiment 7 checks the implementation and input hashes, hardware, settings and benchmark windows from job 296510. Neither comparison requires running a preceding notebook.

Each `report.sha256` covers the reporting inputs and reference tables. I also check decompressed bytes against the original measurement hashes or the additional local 3KewHF manifest. With my private runs, logs and tensors present I can add `--raw` to verify the original 323 checks. My [Experiment 8 record](Results/Experiment%208/completion.md) documents the measured source patch and the missing first-step GPU copy events.

I can recover only the logged precision for Experiment 1. I redraw the checkpoint losses and display the original figure for its incomplete accuracy series. The finite-gradient check is an archived, separate run. In Experiment 2 the original windows were unavailable, so I use the separately recorded repeat for variability. In Experiment 4 I display the original local TorchLens text and graph and rebuild the Calculon graphs from layer tables. Rendering can vary with Graphviz and fonts.

## Collect new measurements

I follow the [private input instructions](data/README.md) first. In a separate notebook copy I set `RUN_EXPERIMENTS = True` for training in 1, CPU benchmarking and profiling in 2 or the local batch-4 capture in 4. Historical comparisons still use their saved runs. For new CPU measurements in 3 and 4 I use fresh output paths.

```bash
python -m src.experiments.exp3 --device cpu --threads 4 --repeats 10 --out "Results/Experiment 3/run-cpu-local"
python -m src.experiments.run exp4 --run --device cpu --batches 64 --warmup 3 --steps 5 --repeats 3 --trace --out "Results/Experiment 4/run-cpu-local"
```

### Calculon and Slurm

I submit from a private project directory on the login node. I used Python 3.12.3, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and CUPTI. Experiment 6 also used Triton 3.6.0 and a C++ compiler. I install TorchLens 3.0.3 and pandas for 4 and 8. I check the Python 3.12 overlay paths in [exp4.sh](cluster/exp4.sh) and [exp8.sh](cluster/exp8.sh) and the node constraint in [exp7.sh](cluster/exp7.sh) before reuse.

```bash
export VENV="$HOME/envs/hs26-mc2-exp3"
mkdir -p Results/Experiment\ {3..8}
VENV="${VENV}-cpu" sbatch -M calc-cpu cluster/exp3_cpu.sh
sbatch -M cluster cluster/exp3.sh
sbatch -M calc-cpu cluster/exp4_cpu.sh
sbatch -M cluster cluster/exp4.sh
```

The Experiment 4 CPU script appends `-cpu` itself. For 5–8 I prepare [the private files and provenance](data/README.md) for one job at a time. I use `sbatch -M cluster cluster/exp5.sh` or the corresponding `exp6.sh`, `exp7.sh` or `exp8.sh`. I check `squeue -u "$USER"` and the final `DONE` marker. I keep new job IDs separate from the archived comparisons.
