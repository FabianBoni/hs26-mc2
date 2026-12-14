import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from src.utils.paths import INPUTS
from src.utils.smallvit import Model, load_weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.threads, args.steps, args.warmup) < 1 or args.repeats < 3:
        parser.error("Expected positive values and at least three repetitions.")
    is_cuda = args.device == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("No GPU is available. CPU fallback is disabled.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if is_cuda else "cpu")
    data = torch.load(INPUTS, map_location="cpu", weights_only=True)
    output_dir = args.out
    output_dir.mkdir(parents=True, exist_ok=False)

    def save(name, payload):
        (output_dir / name).write_text(json.dumps(payload, indent=2, default=str))

    def save_csv(name, rows):
        with (output_dir / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def sync():
        if is_cuda:
            torch.cuda.synchronize(device)

    def cpu_name():
        cpu_info = Path("/proc/cpuinfo")
        return (
            next(
                (
                    line.split(":")[-1].strip()
                    for line in cpu_info.read_text().splitlines()
                    if "model name" in line
                ),
                platform.processor(),
            )
            if cpu_info.exists()
            else platform.processor()
        )

    metadata = dict(
        repeats=args.repeats,
        profile_steps=5,
        torchvision=version("torchvision"),
        implementation="manual_eager",
        phase_clock="cuda_events" if is_cuda else "perf_counter",
        device=str(device),
        cpu=cpu_name(),
        node=platform.node(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        precision=torch.get_float32_matmul_precision(),
        dtype="float32",
        autocast=False,
        seed=data["seed"],
        lr=data["lr"],
        warmup=args.warmup,
        steps=args.steps,
        optimizer="Adam",
        hashes={
            f: hashlib.sha256(path.read_bytes()).hexdigest()
            for f, path in {
                "smallvit.py": Path(__file__).parents[1] / "utils" / "smallvit.py",
                "inputs.pt": INPUTS,
                "benchmark.py": Path(__file__),
            }.items()
        },
        slurm={
            k: os.getenv("SLURM_" + k)
            for k in [
                "JOB_ID",
                "JOB_ACCOUNT",
                "CLUSTER_NAME",
                "JOB_QOS",
                "NTASKS",
                "GPUS_ON_NODE",
                "CPUS_PER_TASK",
                "JOB_GPUS",
                "MEM_PER_NODE",
                "JOB_PARTITION",
                "JOB_NODELIST",
            ]
        },
    )
    if is_cuda:
        properties = torch.cuda.get_device_properties(device)
        metadata.update(
            gpu=properties.name,
            capability=torch.cuda.get_device_capability(device),
            device_count=torch.cuda.device_count(),
            cudnn=torch.backends.cudnn.version(),
            vram_bytes=properties.total_memory,
            visible=os.getenv("CUDA_VISIBLE_DEVICES"),
        )
    save("metadata.json", metadata)
    print(metadata, flush=True)
    runs = []
    summary = []
    for batch_size in (4, 64):
        host_images, host_labels = data["batches"][batch_size]
        assert (
            host_images.shape == (batch_size, 3, 64, 64)
            and host_images.dtype == torch.float32
        )
        assert host_labels.shape == (batch_size,) and host_labels.dtype == torch.long
        x, y = host_images.to(device), host_labels.to(device)
        model = optimizer = None

        def reset():
            nonlocal model, optimizer
            random.seed(data["seed"])
            torch.manual_seed(data["seed"])
            model = Model(**data["kwargs"])
            load_weights(model, data["weights"])
            model = model.float().to(device).train()
            assert all(
                parameter.dtype == torch.float32
                and parameter.device == x.device == y.device == device
                for parameter in model.parameters()
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=data["lr"])

        def step():
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            return loss.detach()

        def measure(kind, operation):
            times = []
            for repetition in range(args.repeats):
                if kind == "step":
                    reset()
                for _ in range(args.warmup):
                    operation()
                sync()
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats(device)
                start_time = time.perf_counter()
                for _ in range(args.steps):
                    last_result = operation()
                sync()
                ms = (time.perf_counter() - start_time) * 1000 / args.steps
                allocated = torch.cuda.max_memory_allocated(device) if is_cuda else None
                reserved = torch.cuda.max_memory_reserved(device) if is_cuda else None
                if kind == "step" and not torch.isfinite(last_result):
                    raise ValueError("The loss is not finite.")
                times.append(ms)
                runs.append(
                    dict(
                        batch=batch_size,
                        kind=kind,
                        rep=repetition + 1,
                        steps=args.steps,
                        images=batch_size * args.steps,
                        ms=ms,
                        images_s=batch_size * 1000 / ms,
                        allocated_peak=allocated,
                        reserved_peak=reserved,
                    )
                )
            rates = [1000 * batch_size / duration for duration in times]
            summary.append(
                dict(
                    batch=batch_size,
                    kind=kind,
                    ms=statistics.mean(times),
                    sd_ms=statistics.stdev(times),
                    images_s=statistics.mean(rates),
                    sd_images_s=statistics.stdev(rates),
                )
            )
            print(summary[-1], flush=True)

        measure("step", step)
        if is_cuda:

            def copy_batch():
                x.copy_(host_images, non_blocking=True)
                y.copy_(host_labels, non_blocking=True)

            measure("H2D", copy_batch)
        save_csv("runs.csv", runs)
        save_csv("summary.csv", summary)
        reset()
        for _ in range(args.warmup):
            step()
        sync()
        activities = [ProfilerActivity.CPU] + (
            [ProfilerActivity.CUDA] if is_cuda else []
        )
        with profile(
            activities=activities, record_shapes=True, profile_memory=True
        ) as profiler:
            for _ in range(5):
                optimizer.zero_grad(set_to_none=True)
                with record_function("Forward + loss"):
                    loss = torch.nn.functional.cross_entropy(model(x), y)
                with record_function("Backward"):
                    loss.backward()
                with record_function("Adam"):
                    optimizer.step()
                profiler.step()
            sync()
        trace = output_dir / f"trace_{batch_size}.json"
        profiler.export_chrome_trace(str(trace))
        save_csv(
            f"operators_{batch_size}.csv",
            [
                dict(
                    op=event.key,
                    shapes=event.input_shapes,
                    calls=event.count,
                    self_cpu_us=event.self_cpu_time_total,
                    cpu_us=event.cpu_time_total,
                    self_device_us=event.self_device_time_total,
                    device_us=event.device_time_total,
                    cpu_bytes=event.cpu_memory_usage,
                    device_bytes=event.device_memory_usage,
                )
                for event in profiler.key_averages(group_by_input_shape=True)
            ],
        )
        if is_cuda:
            kernels = {}
            for event in json.loads(trace.read_text())["traceEvents"]:
                if event.get("cat") == "kernel":
                    kernels.setdefault(event["name"], []).append(event["dur"])
            if not kernels:
                raise RuntimeError(
                    "The trace contains no CUDA kernels. CUPTI may be unavailable."
                )
            save_csv(
                f"kernels_{batch_size}.csv",
                [
                    dict(
                        kernel=k,
                        calls=len(v),
                        total_us=sum(v),
                        mean_us=statistics.mean(v),
                    )
                    for k, v in kernels.items()
                ],
            )

        # I time individual phases in fresh runs so their clocks do not affect throughput.
        phases = []
        for repetition in range(args.repeats):
            reset()
            for _ in range(args.warmup):
                step()
            sync()
            if is_cuda:
                stamps = [
                    torch.cuda.Event(enable_timing=True) for _ in range(4 * args.steps)
                ]
                for stamp in stamps:
                    stamp.record()
                sync()

                def mark(index, stamps=stamps):
                    stamps[index].record()
            else:
                stamps = [0.0] * (4 * args.steps)

                def mark(index, stamps=stamps):
                    stamps[index] = time.perf_counter()

            for index in range(args.steps):
                offset = 4 * index
                optimizer.zero_grad(set_to_none=True)
                mark(offset)
                loss = torch.nn.functional.cross_entropy(model(x), y)
                mark(offset + 1)
                loss.backward()
                mark(offset + 2)
                optimizer.step()
                mark(offset + 3)
            sync()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite phase timing loss.")
            for index in range(args.steps):
                row = dict(batch=batch_size, rep=repetition + 1, step=index + 1)
                for phase, name in enumerate(
                    ("forward_loss_ms", "backward_ms", "optimizer_ms")
                ):
                    start = 4 * index + phase
                    first, last = stamps[start : start + 2]
                    row[name] = (
                        first.elapsed_time(last) if is_cuda else (last - first) * 1000
                    )
                phases.append(row)
            del loss, mark, stamps
        save_csv(f"phases_{batch_size}.csv", phases)
    (output_dir / "DONE").touch()


if __name__ == "__main__":
    main()
