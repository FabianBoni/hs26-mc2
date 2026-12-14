import argparse
import gc
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from src.utils.benchmarking import load, resident, trace, train_step, window, write_csv
from src.utils.gpu_samples import read_samples, sample_stats, start_monitor

MIB = 1024**2
WARMUP = 15
REPEATS = 3
TARGET_SECONDS = 10
TRACE_STEPS = 3


def save(path, values):
    path.write_text(json.dumps(values, indent=2))


def prepare_batch(batch):
    tensors = torch.load("data/places.pt", map_location="cpu", weights_only=True)
    x = tensors["images"][:batch].float().div_(255).cuda()
    y = tensors["labels"][:batch].clone().cuda()
    assert x.shape == (batch, 3, 64, 64) and x.dtype == torch.float32
    assert y.shape == (batch,) and y.dtype == torch.long
    assert x.device == y.device == torch.device("cuda:0")
    return x, y


def warmup(reset, x, y):
    gc.collect()
    torch.cuda.empty_cache()
    model, optimizer = reset()
    for _ in range(WARMUP):
        train_step(model, optimizer, x, y)
    torch.cuda.synchronize()
    return model, optimizer


def measure(reset, x, y, steps, uuid):
    model, optimizer = warmup(reset, x, y)
    monitor = start_monitor(uuid)
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        epoch = time.time()
        start = time.perf_counter()
        for _ in range(steps):
            loss = train_step(model, optimizer, x, y)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        end = time.time()
    finally:
        monitor.terminate()
        output, _ = monitor.communicate(timeout=10)
    samples = read_samples(output, uuid, epoch, end)
    assert math.isfinite(loss.item())
    result = {
        "batch": len(x),
        "uuid": uuid,
        "start_epoch": epoch,
        "end_epoch": end,
        "warmup": WARMUP,
        "steps": steps,
        "images": len(x) * steps,
        "elapsed_s": elapsed,
        "step_ms": 1000 * elapsed / steps,
        "images_s": len(x) * steps / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
        "allocated_mib": torch.cuda.memory_allocated() / MIB,
        "reserved_mib": torch.cuda.memory_reserved() / MIB,
        "total_mib": torch.cuda.get_device_properties(0).total_memory / MIB,
        "final_loss": loss.item(),
        **sample_stats(samples),
    }
    return result, samples


def benchmark(reset, x, y, uuid, out):
    model, optimizer = warmup(reset, x, y)
    start = time.perf_counter()
    for _ in range(30):
        train_step(model, optimizer, x, y)
    torch.cuda.synchronize()
    pilot = time.perf_counter() - start
    del model, optimizer
    steps = math.ceil(30 * TARGET_SECONDS / pilot)
    save(
        out / "pilot.json",
        {"steps": 30, "elapsed_s": pilot, "measured_steps_per_window": steps},
    )
    rows, samples = [], []
    for rep in range(1, REPEATS + 1):
        row, points = measure(reset, x, y, steps, uuid)
        rows.append({"rep": rep, **row})
        samples.extend({"batch": len(x), "rep": rep, **point} for point in points)
        write_csv(out / "measurements.csv", rows)
        write_csv(out / "samples.csv", samples)
        print(len(x), rep, steps, row["elapsed_s"], row["samples"], flush=True)


def capture(reset, x, y, out):
    model, optimizer = warmup(reset, x, y)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
    ) as profiler:
        with record_function("training_window"):
            for _ in range(TRACE_STEPS):
                with record_function("reset_gradients"):
                    optimizer.zero_grad(set_to_none=True)
                with record_function("forward"):
                    logits = model(x)
                with record_function("loss"):
                    loss = torch.nn.functional.cross_entropy(logits, y)
                with record_function("backward"):
                    loss.backward()
                with record_function("update"):
                    optimizer.step()
                del logits, loss
            torch.cuda.synchronize()
    profiler.export_chrome_trace(str(out / "trace.json"))
    write_csv(
        out / "operators.csv",
        [
            {
                "operation": e.key,
                "calls": e.count,
                "shapes": e.input_shapes,
                "self_cpu_us": e.self_cpu_time_total,
                "self_device_us": e.self_device_time_total,
            }
            for e in profiler.key_averages(group_by_input_shape=True)
        ],
    )


def run(args, data, reset, output_dir):
    if not 2 <= len(set(args.batches)) == len(args.batches) <= 4:
        raise ValueError("Expected two to four distinct batch sizes.")
    if set(args.batches) - set(data["batches"]):
        raise ValueError(
            "Batch sizes available in the export: " + str(list(data["batches"]))
        )
    rows, summary = [], []
    for batch_size in sorted(args.batches):
        x, y = resident(data, batch_size, args.device)
        group = []
        for repetition in range(args.repeats):
            model, optimizer = reset()

            def step(model=model, optimizer=optimizer, x=x, y=y):
                return train_step(model, optimizer, x, y)

            for _ in range(args.warmup):
                step()
            result = window(step, args.device, args.steps, batch_size)
            group.append(dict(mode="manual", rep=repetition + 1, **result))
            if (
                args.trace
                and repetition == args.repeats - 1
                and batch_size in (min(args.batches), max(args.batches))
            ):
                trace(step, args.device, output_dir / f"trace_{batch_size}.json")
            del step, model, optimizer
        del x, y
        rows.extend(group)
        batch_summary = dict(batch=batch_size, repeats=args.repeats)
        for key in ("ms", "images_s", "allocated_bytes", "reserved_bytes"):
            values = [row[key] for row in group if row[key] is not None]
            if values:
                batch_summary[key] = statistics.mean(values)
                batch_summary[key + "_sd"] = statistics.stdev(values)
        summary.append(batch_summary)
        write_csv(output_dir / "runs.csv", rows)
        write_csv(output_dir / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "measure", "trace"])
    parser.add_argument("batch", type=int)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    out = args.root / f"batch_{args.batch}"
    out.mkdir(exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU.")
    data, reset = load(Path("data"), "cuda", int(os.environ["SLURM_CPUS_PER_TASK"]))
    props = torch.cuda.get_device_properties(0)
    uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
    if not (args.root / "environment.json").exists():
        save(
            args.root / "environment.json",
            {
                "job": os.environ["SLURM_JOB_ID"],
                "node": platform.node(),
                "cpu": next(
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
                "gpu": props.name,
                "uuid": uuid,
                "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "total_mib": props.total_memory / MIB,
                "cuda": torch.version.cuda,
                "torch": str(torch.__version__),
                "python": platform.python_version(),
                "threads": torch.get_num_threads(),
            },
        )
        save(
            args.root / "configuration.json",
            {
                "requested": [4, 16, 256, 4096],
                "seed": data["seed"],
                "lr": data["lr"],
                "model": "SmallViT manual eager FP32",
                "optimizer": "Adam",
                "loss": "cross_entropy",
                "warmup": WARMUP,
                "repeats": REPEATS,
                "target_seconds": TARGET_SECONDS,
                "trace_steps": TRACE_STEPS,
            },
        )
    assert uuid == json.loads((args.root / "environment.json").read_text())["uuid"]
    if args.stage == "validate":
        info = {
            "batch": args.batch,
            "uuid": uuid,
            "free_mib": torch.cuda.mem_get_info()[0] / MIB,
            "total_mib": props.total_memory / MIB,
        }
        try:
            torch.cuda.reset_peak_memory_stats()
            x, y = prepare_batch(args.batch)
            model, opt = reset()
            loss = train_step(model, opt, x, y)
            torch.cuda.synchronize()
            assert (
                math.isfinite(loss.item())
                and all(s["step"].item() == 1 for s in opt.state.values())
                and opt.state
            )
            info.update(
                status="passed",
                loss=loss.item(),
                peak_mib=torch.cuda.max_memory_allocated() / MIB,
            )
        except torch.cuda.OutOfMemoryError as exc:
            info.update(status="OOM", error=str(exc))
        save(out / "validation.json", info)
        print(info)
        if info["status"] == "OOM":
            raise SystemExit(42)
    else:
        x, y = prepare_batch(args.batch)
        if args.stage == "measure":
            benchmark(reset, x, y, uuid, out)
        else:
            capture(reset, x, y, out)


if __name__ == "__main__":
    main()
