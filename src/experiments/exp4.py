import json
import statistics
import time
from importlib.metadata import version

import torch
import torchlens as tl
from torch.profiler import ProfilerActivity, profile

from src.utils.benchmarking import resident, sync, write_csv

MODES = ("baseline", "basic", "shapes_stacks", "torchlens")


def overhead_pct(seconds, baseline):
    return (seconds - baseline) / baseline * 100


def create_profiler(mode, device):
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    include_details = mode == "shapes_stacks"
    return profile(
        activities=activities,
        record_shapes=include_details,
        with_stack=include_details,
        profile_memory=False,
    )


@torch.no_grad()
def execute_forward(model, x, mode, device, seed):
    if mode == "baseline":
        output = model(x)
        return output
    elif mode in ("basic", "shapes_stacks"):
        with create_profiler(mode, device) as profiler:
            model(x)
        return profiler
    elif mode == "torchlens":
        options = tl.options.CaptureOptions(
            seed=seed, save_grads=False, detach_saved_activations=True
        )
        trace = tl.trace(model, x, capture=options, save="all")
        return trace
    else:
        raise ValueError(f"Unknown mode: {mode}")


def warmup(model, x, mode, device, seed, repetitions):
    for _ in range(repetitions):
        result = execute_forward(model, x, mode, device, seed)
        del result
    sync(device)


def measure(model, x, mode, device, seed, steps):
    is_cuda = device == "cuda"
    sync(device)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    # Synchronize only at the window boundaries to retain asynchronous execution.
    start = time.perf_counter()
    for _ in range(steps):
        result = execute_forward(model, x, mode, device, seed)
        del result
    sync(device)
    elapsed = time.perf_counter() - start
    duration_ms = elapsed / steps * 1000
    throughput = len(x) * steps / elapsed
    if is_cuda:
        peak_allocated = torch.cuda.max_memory_allocated() / 1024**2
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**2
    else:
        peak_allocated = None
        peak_reserved = None
    return {
        "mode": mode,
        "batch_size": len(x),
        "steps": steps,
        "images": len(x) * steps,
        "elapsed_s": elapsed,
        "duration_ms": duration_ms,
        "images_s": throughput,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
    }


def export_torchlens(model, x, device, seed, output_dir):
    trace = execute_forward(model, x, "torchlens", device, seed)
    layers = trace.layers.to_pandas()
    layers = layers[
        [
            "layer_label",
            "func_name",
            "shape",
            "dtype",
            "module",
            "num_params",
            "flops_forward",
            "activation_memory",
        ]
    ].copy()
    layers["memory_kib"] = layers["activation_memory"] / 1024
    layers.to_csv(output_dir / "torchlens_layers.csv", index=False)
    operations = trace.ops.to_pandas()
    operations = operations[
        [
            "layer_label",
            "func_name",
            "module",
            "shape",
            "flops_forward",
            "activation_memory",
            "func_duration",
            "has_saved_activation",
        ]
    ].copy()
    operations["host_duration_ms"] = operations["func_duration"] * 1000
    operations["memory_kib"] = operations["activation_memory"] / 1024
    operations.to_csv(output_dir / "torchlens_operations.csv", index=False)
    from contextlib import chdir

    with chdir(output_dir):
        graph = trace.draw(
            graph="forward",
            show_edge_shapes=True,
            show_module_paths=True,
            show_legend=True,
            renderer="graphviz",
        )
    graph.save(output_dir / "torchlens_graph.svg")
    graph.save(output_dir / "torchlens_graph.pdf")
    (output_dir / "torchlens_summary.txt").write_text(str(trace), encoding="utf-8")
    del trace


def export_profiler(model, x, mode, device, seed, output_dir):
    profiler = execute_forward(model, x, mode, device, seed)
    profiler.export_chrome_trace(str(output_dir / f"trace_{mode}.json"))
    operators = profiler.key_averages(group_by_input_shape=(mode == "shapes_stacks"))
    rows = []
    for event in operators:
        rows.append(
            {
                "operation": event.key,
                "calls": event.count,
                "input_shapes": event.input_shapes,
                "self_cpu_us": event.self_cpu_time_total,
                "cpu_total_us": event.cpu_time_total,
                "self_device_us": event.self_device_time_total,
                "device_total_us": event.device_time_total,
            }
        )
    write_csv(output_dir / f"operators_{mode}.csv", rows)
    del profiler


def summarize(rows):
    summary = []
    baseline_times = [row["duration_ms"] for row in rows if row["mode"] == "baseline"]
    baseline_mean = statistics.mean(baseline_times)
    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        times = [row["duration_ms"] for row in selected]
        rates = [row["images_s"] for row in selected]
        allocated = [
            row["peak_allocated_mib"]
            for row in selected
            if row["peak_allocated_mib"] is not None
        ]
        reserved = [
            row["peak_reserved_mib"]
            for row in selected
            if row["peak_reserved_mib"] is not None
        ]
        mean_time = statistics.mean(times)
        summary.append(
            {
                "mode": mode,
                "batch_size": selected[0]["batch_size"],
                "repetitions": len(selected),
                "steps_per_run": selected[0]["steps"],
                "mean_ms": mean_time,
                "sd_ms": statistics.stdev(times),
                "median_ms": statistics.median(times),
                "mean_images_s": statistics.mean(rates),
                "sd_images_s": statistics.stdev(rates),
                "overhead_pct": overhead_pct(mean_time, baseline_mean),
                "mean_peak_allocated_mib": (
                    statistics.mean(allocated) if allocated else None
                ),
                "mean_peak_reserved_mib": (
                    statistics.mean(reserved) if reserved else None
                ),
            }
        )
    return summary


def run(args, data, reset, output_dir):
    device = args.device
    seed = data["seed"]
    if len(args.batches) != 1:
        raise ValueError(
            "Experiment 4 requires exactly one batch size. Example: --batches 64."
        )
    batch_size = args.batches[0]
    model, optimizer = reset()
    del optimizer
    model.eval()
    x, labels = resident(data, batch_size, device)
    del labels
    config = {
        "experiment": 4,
        "device": device,
        "batch_size": batch_size,
        "seed": seed,
        "torch_version": str(torch.__version__),
        "torchlens_version": version("torchlens"),
        "precision": "FP32",
        "model_mode": "eval",
        "gradients": False,
        "warmup": args.warmup,
        "steps": args.steps,
        "repeats": args.repeats,
        "modes": MODES,
        "torchlens_saved_activations": "all",
        "torchlens_save_grads": False,
        "torchlens_timing": "instrumented host time",
        "timing_source": "time.perf_counter",
        "profiler_lifecycle": "one capture per forward",
        "rendering_included": False,
        "export_included": False,
    }
    (output_dir / "experiment4_config.json").write_text(
        json.dumps(config, indent=4), encoding="utf-8"
    )
    print("\nExperiment 4 – Profiler Overhead")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"TorchLens: {version('torchlens')}")
    rows = []
    for mode in MODES:
        print(f"\nMode: {mode}")
        print("Starting warm-up ...")
        warmup(model, x, mode, device, seed, args.warmup)
        for repetition in range(args.repeats):
            result = measure(model, x, mode, device, seed, args.steps)
            result["repetition"] = repetition + 1
            rows.append(result)
            print(
                f"Run {repetition + 1}/{args.repeats} | "
                f"Time: {result['duration_ms']:.4f} ms | "
                f"Throughput: {result['images_s']:.2f} images/s"
            )
        write_csv(output_dir / "runs.csv", rows)
    summary = summarize(rows)
    write_csv(output_dir / "summary.csv", summary)
    print("\nSummary")
    for result in summary:
        print(
            f"{result['mode']:<20} | "
            f"{result['mean_ms']:>10.4f} ms | "
            f"Overhead: {result['overhead_pct']:>10.2f} %"
        )
    # Rendering and trace export must stay outside the timing window.
    if args.trace:
        print("\nExporting the TorchLens graph ...")
        export_torchlens(model, x, device, seed, output_dir)
        for mode in ("basic", "shapes_stacks"):
            print(f"Exporting profiler trace: {mode}")
            export_profiler(model, x, mode, device, seed, output_dir)
    print("\nExperiment 4 complete.")
