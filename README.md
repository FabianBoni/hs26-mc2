# HPC Mini-Challenge 2 · SmallViT on Places365

I completed all eight mandatory experiments, evaluated their hypotheses and wrote my final reflection in Experiment 8. I can regenerate the reports on a CPU without Places365, the private input tensors or access to Calculon. I keep the [assignment](resources/assignment.md) and [background reading](background/background.pdf) for reference.

## Reproduce the reports

I use Python 3.11 or later and install Graphviz separately so that `dot` is on the system path. In a fresh checkout I run the following commands from the project root. The checksum command uses only the Python standard library.

```bash
git switch places365-lfs
python -m src.utils.verify_reports
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
dot -V
python -m src.utils.verify_reports --execute
```

I tested reporting with Python 3.14.10, PyTorch 2.15.0, torchvision 0.29.2, pandas 3.1.2, NumPy 2.5.5, Matplotlib 3.11.2, nbclient 0.11.0 and Graphviz 16.1.3. For the CPU graph I used Torchview 0.2.7. I use compatible PyTorch and torchvision builds. I only need CUDA for new GPU measurements.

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

I evaluated all six hypotheses in Experiment 8. The [technical review](Results/Experiment%208/technical_status.md) summarizes the evidence and limitations for each report. I did not undertake the three optional extensions (full training with W&B, mixed precision and distributed training). Their notebooks are outlines.

## Evidence and limits

I prefer the original job with its `DONE` marker and otherwise read its compact copy. I store CSVs and small metadata directly and read large traces and compiler logs through gzip. I regenerate kernel tables from trace events. I keep the early CPU baseline separate from the ten-repeat local run in Experiment 3. Experiment 6 reads the Experiment 5 summary from job 296504. Experiment 7 checks the implementation and input hashes, hardware, settings and benchmark windows from job 296510. Neither comparison requires running a preceding notebook.

Each `report.sha256` covers the reporting inputs and reference tables. I also check decompressed bytes against the original measurement hashes or the additional local 3KewHF manifest. With my private runs, logs and tensors present I can add `--raw` to verify the original 323 checks. My [Experiment 8 record](Results/Experiment%208/completion.md) documents the measured source patch and the missing first-step GPU copy events.

I formulated the working hypotheses for Experiments 1 and 2 retrospectively. In Experiment 1 I can recover only the logged digits for the epoch curves. The original matmul setting was unrecorded. I redraw the checkpoint losses and display the original figure for its incomplete accuracy series. The finite-gradient check is an archived, separate run. In Experiment 2 the original windows were unavailable, so I use the separately recorded repeat for variability. In Experiment 4 I display the original local TorchLens text and graph and rebuild the Calculon graphs from layer tables. Rendering can vary with Graphviz and fonts.

## Collect new measurements

I follow the [private input instructions](data/README.md) first. For 1 and 2 I point `PLACES365_ROOT` at both prepared Places365 splits. I run these commands independently of Jupyter.

```bash
export PLACES365_ROOT="$PWD/data/places365"
python -m src.experiments.exp1
python -m src.experiments.exp2
```

Both CPU scripts use four threads and FP32 with `highest` matmul precision. Each creates a fresh `Results/Experiment N/run-*/` directory with environment details and a final `DONE` marker. I can specify a new directory with `--out`. Existing destinations are rejected.

- [Experiment 1](src/experiments/exp1.py) records the seeded four-image check, two five-epoch histories and a reloaded best checkpoint. I read detached training metrics at epoch boundaries and the sanity check after 101 updates. The original measurements retain their earlier logging protocol.
- [Experiment 2](src/experiments/exp2.py) uses the archived Experiment 1 checkpoint for Torchview. It initializes fresh models for the timing windows and CPU traces. I save the graph, six windows, medians, profiles and shape-aware operator comparison together.

For 3 and 4 I prepare `data/inputs.pt` and choose fresh output paths. For the local batch-4 TorchLens inspection I can also enable `RUN_EXPERIMENTS` in a copy of notebook 4. The reports continue to use the archived comparisons.

```bash
python -m src.experiments.exp3 --device cpu --threads 4 --repeats 10 --out "Results/Experiment 3/run-cpu-local"
python -m src.experiments.run exp4 --run --device cpu --batches 64 --warmup 3 --steps 5 --repeats 3 --trace --out "Results/Experiment 4/run-cpu-local"
```

### Calculon and Slurm

For 1 and 2 I submit [one CPU job per experiment](cluster/exp12_cpu.sh) from the project root. I set the paths to the CPU environment and the shared dataset on Calculon. Experiment 2 also needs `dot` on the compute node.

```bash
export VENV="$HOME/envs/hs26-mc2-exp3-cpu"
export PLACES365_ROOT=/path/to/shared/places365
sbatch -M calc-cpu cluster/exp12_cpu.sh 1
sbatch -M calc-cpu cluster/exp12_cpu.sh 2
```

These commands describe how to repeat the local CPU experiments on Slurm. I collected the original measurements for 1 and 2 locally.

For 3–8 I submit from a private project directory on the login node. I used Python 3.12.3, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and CUPTI. Experiment 6 also used Triton 3.6.0 and a C++ compiler. I install TorchLens 3.0.3 and pandas for 4 and 8. I check the Python 3.12 overlay paths in [exp4.sh](cluster/exp4.sh) and [exp8.sh](cluster/exp8.sh) and the node constraint in [exp7.sh](cluster/exp7.sh) before reuse.

```bash
export VENV="$HOME/envs/hs26-mc2-exp3"
mkdir -p Results/Experiment\ {3..8}
VENV="${VENV}-cpu" sbatch -M calc-cpu cluster/exp3_cpu.sh
sbatch -M cluster cluster/exp3.sh
sbatch -M calc-cpu cluster/exp4_cpu.sh
sbatch -M cluster cluster/exp4.sh
```

The Experiment 4 CPU script appends `-cpu` itself. For 5–8 I prepare [the private files and provenance](data/README.md) for one job at a time. I use `sbatch -M cluster cluster/exp5.sh` or the corresponding `exp6.sh`, `exp7.sh` or `exp8.sh`. I check `squeue -u "$USER"` and the final `DONE` marker. I keep new job IDs separate from the archived comparisons.

## Use of AI-Assisted Tools

During this mini-challenge, I used ChatGPT as a supplementary learning resource. Step-by-step explanations of mathematical operations, tensor transformations, multi-head attention, GPU execution, profiling and performance optimisation helped me connect the theory to my code and reflect on my observations.

I used OpenAI Codex to explain parts of the code and help me find and fix bugs, including logic errors. It also helped me write parts of the experiment scripts, draft notebook sections and check that I could reproduce the reports.
