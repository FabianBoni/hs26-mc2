# Experiment 8 · Technical completion record

I completed [job 296520](accounting-296520.psv) in 23 min 43 s on calc-g-004 with one RTX 2080 Ti, 12 logical CPUs on an AMD Threadripper PRO 5955WX and 28 GiB RAM. I used Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8 and TorchLens 3.0.3.

I used manual eager SmallViT in FP32, Adam at 0.001, cross-entropy and batches of 256. I verified 24,576 Places365 training files with 24,571 distinct hashes and 365 labels. I decoded 256 × 256 JPEGs on the CPU, resized them to 64 × 64 and applied ToTensor. I staged 339,207,458 bytes from NFS to local ext4 in 165.85 s before timing. I verified both copies and left caches intact.

I used pinned memory, a prefetch factor of two for positive worker counts and no prefetch for zero. I measured five windows per condition after the first batch and 12 warm-up steps. I used 72 steps per pipeline window and 1,200 steps per resident window. I express CPU usage relative to all 12 allocated CPUs. I report the mean next() wait, the CUDA event interval for both copies and sampled GPU utilization.

| Condition | Images | Images/s | ms/batch | Wait ms | Copy ms | CPU % | GPU % | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| shared_0 | 92160 | 285.898 | 895.424 | 891.658 | 1.010 | 2.104 | 0.130 | 90.764 |
| shared_2 | 92160 | 562.879 | 454.805 | 451.075 | 1.008 | 4.467 | 1.066 | 90.764 |
| shared_4 | 92160 | 1,125.731 | 227.408 | 223.785 | 0.999 | 9.797 | 2.138 | 90.764 |
| shared_8 | 92160 | 2,318.924 | 110.396 | 106.691 | 0.986 | 19.496 | 4.382 | 90.764 |
| scratch_4 | 92160 | 6,107.258 | 41.917 | 37.682 | 1.004 | 35.554 | 10.000 | 90.764 |
| resident | 1536000 | 94,960.011 | 2.696 | — | — | 8.345 | 90.867 | 78.762 |

I captured 25 layers and 23 operations per TorchLens forward at zero and eight workers. I used host-side operation timings and separate native traces for device work. I retained six steps per trace at zero, four and eight workers. The first step at eight workers lacks GPU copy records. I compared steps 2–6 in all three traces and verified ten copy records per interval. I cannot attribute every gap to loading, distinguish cold reads from cache hits or isolate worker startup from queue filling.

I verified all 30 windows, the five sample orders, worker PID counts, the GPU UUID, the transferred artifact hashes and all 16 notebook figures. I evaluated all six hypotheses and completed the interpretation, limitations, conclusion and final reflection in [Experiment 8](../../Experiment%208/experiment_8.ipynb).

I found support for H1 and H4. H2 holds for the combined effect of workers and prefetching. The near-proportional throughput gains from two to eight workers did not support H3. H5 and H6 remain inconclusive because I observed neither a slowdown nor a transition to GPU-bound training. At four workers, local scratch delivered 5.43 times the throughput of shared storage. I account for the 165.85 s staging cost separately.

I implemented the job in `cluster/exp8.sh` and `src/experiments/exp8.py`. I added `exp8_inputs.py`, `exp8_dataset.py`, `exp8_monitor.py`, `exp8_traces.py` and `exp8_report.py` under `src/utils/`. I kept the exact run metadata and a reverse patch for post-run style edits in [the reporting inputs](comparisons/296520/inputs/).

I can regenerate [the notebook figures](../../Experiment%208/experiment_8.ipynb) from the compact inputs without cluster access. I keep raw output, profiler tables and full traces in `run-gpu-296520/` locally. I saved [the full metrics](comparisons/296520/summary.csv), [trace statistics](comparisons/296520/gaps.csv), [paired operations](comparisons/296520/operations.csv) and [the eight-experiment review](technical_status.md).
