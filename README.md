# HPC Mini-Challenge 2 · SmallViT on Places365

I want to find out how batch size, hardware, and profiling affect the performance of my Vision Transformer. I keep the measured values and figures in the notebooks so I can review them without running the experiments again. I kept the [original assignment](resources/assignment.md) and [background reading](background/background.pdf) for reference.

## Notebook order and progress

| Notebook | What I investigated or plan to test |
|---|---|
| [1 · SmallViT](Experiment%201/experiment_1.ipynb) | I follow an image through manual multi-head self-attention and check training, validation, and checkpoint loading on the CPU. |
| [2 · CPU profiling](Experiment%202/experiment_2.ipynb) | I compare step time and throughput and trace costly operations back to the Torchview graph. |
| [3 · CPU and GPU](Experiment%203/experiment_3.ipynb) | I ran the CPU and GPU benchmarks on Calculon and saved the measurements, traces, and speedup plots. My interpretation is still open. |
| [4 · Profiling overhead](Experiment%204/experiment_4.ipynb) | I compare four profiling modes on the Calculon CPU and GPU alongside my local CPU measurements. |
| [5 · Batch size](Experiment%205/experiment_5.ipynb) | I measure training steps, throughput, memory and GPU utilization at batch sizes 4, 16, 256 and 4096. |
| [6 · Compilation](Experiment%206/experiment_6.ipynb) | I plan to find out when compilation pays off. |
| [7 · SDPA](Experiment%207/experiment_7.ipynb) | I plan to compare attention backends and their effect on a full training step. |
| [8 · Data loading](Experiment%208/experiment_8.ipynb) | I plan to measure GPU wait time and finish my reflection. |

I also outlined three optional experiments on [full training with W&B](Experiment%20Optional%201/experiment_optional_1.ipynb), [mixed precision](Experiment%20Optional%202/experiment_optional_2.ipynb), and [DDP](Experiment%20Optional%203/experiment_optional_3.ipynb). I have no measurements for these yet.

## Local setup

I start in the project root with Python 3.11 or later, compatible builds of PyTorch and torchvision, and Graphviz with `dot` on the system path. For the archived Experiment 4 run, I used Python 3.14.10, PyTorch 2.15.0+cu132, torchvision 0.29.2, and TorchLens 3.0.3. I only need `wandb` for the optional logging experiment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

I open notebooks 1–8 in order. Each starts with its own kernel in the project environment. Running the first two notebooks repeats training or profiling and requires [Places365-Standard](data/README.md) in `data/places365/` or at `PLACES365_ROOT`. The scripts for Experiments 3–5 can use the existing `data/inputs.pt` file.

I keep the model and shared functions in `src/utils/` and experiment scripts in `src/experiments/`. These commands show the CPU settings for Experiments 3 and 4 and the plan for Experiment 5. Without `--run`, the shared runner only prints the plan.

```bash
python -m src.experiments.exp3 --device cpu --threads 4 --repeats 3 --out "Results/Experiment 3/run-cpu-local"
python -m src.experiments.run exp4 --run --device cpu --batches 64 --warmup 3 --steps 5 --repeats 3 --trace --out "Results/Experiment 4/run-cpu-local"
python -m src.experiments.run exp5
```

## Calculon

I need a CUDA-enabled PyTorch build with profiler support and CUPTI. My scripts in `cluster/` request one GPU, four CPUs for one task, 8 GB of memory, and 20 minutes. I still need to confirm the partition, account, modules, and GPU request syntax. I only submit jobs from the login node. With the cluster environment active, I can use the following commands from the project root.

```bash
export VENV="$VIRTUAL_ENV"
bash cluster/submit.sh exp3
squeue -u "$USER"
```

### Experiment 4 on Calculon

I use the two existing Experiment 3 environments and a separate package directory in the Experiment 4 project root. I check the validation log and CUDA trace before submitting the full jobs. I use the default account, the debug and performance GPU partitions and the cpu-daily CPU partition.

```bash
export VENV="$HOME/envs/hs26-mc2-exp3"
mkdir -p "Results/Experiment 4"
python3 -m venv --without-pip .overlay
echo "$VENV/lib/python3.12/site-packages" > .overlay/lib/python3.12/site-packages/base.pth
"$VENV/bin/python" -m pip --python .overlay/bin/python install torchlens==3.0.3 pandas==3.1.2
sbatch -M cluster --partition=debug cluster/exp4.sh validate
sbatch -M calc-cpu cluster/exp4_cpu.sh
sbatch -M cluster cluster/exp4.sh
```

I copy the run directories back to `Results/Experiment 4/` and select them in the notebook. I render graphs locally from the layer tables with Graphviz. I keep the complete run folders outside Git and the combined measurements in `comparisons/`.

### Experiment 5 on Calculon

I create the private sweep input locally with `python -m src.utils.exp5_inputs data/places.pt`. I use a clean output path so earlier inputs stay intact. I copy this file, the original `data/inputs.pt`, the source files, the Slurm script and my provenance record into the private experiment directory on Calculon. I keep the single-GPU sweep separate from the shared runner's short test on exported batches.

```bash
git rev-parse HEAD > provenance.txt
git status --short >> provenance.txt
sha256sum src/experiments/exp5.py src/utils/{benchmarking,smallvit,paths,gpu_samples,exp5_inputs,data_loading}.py cluster/exp5.sh data/{inputs,places}.pt >> provenance.txt
```

I submit from that directory with the existing Experiment 3 environment.

```bash
export VENV="$HOME/envs/hs26-mc2-exp3"
mkdir -p "Results/Experiment 5"
sbatch -M cluster cluster/exp5.sh
```

I copy the completed run and logs back to `Results/Experiment 5/` and select the job directory in the notebook. I generate tables and plots locally from the saved CSV files and traces.

## Results and compatibility

I store plots, tables, traces, checkpoints, and Slurm logs under `Results/Experiment N/`. I keep the archived CPU runs in `cpu/` for Experiment 3 and `cpu_batch4/` and `cpu_batch64/` for Experiment 4. I use a separate directory for each new run and check for `DONE` before analyzing script output.

For Experiment 3, I compare Calculon jobs `run-cpu-408485/` and `run-gpu-296455/` with matching source hashes and ten repetitions. I set the CPU job to 8,000 MiB for four cores and use its own Python 3.12.3 environment. The GPU job uses 8 GiB. I keep the three-repetition local baseline separate. I exclude new run directories, logs, and the dataset from Git and review the results I include before submission.

I kept the serialized weights and recorded traces intact. I map legacy checkpoint keys in `smallvit.py` and earlier CPU table headers in `results.py`. Historical paths in the run metadata describe the original environment.
