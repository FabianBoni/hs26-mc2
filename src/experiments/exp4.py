import gc
import inspect
import json
import random
import statistics
import time
from importlib.metadata import version
from pathlib import Path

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


def host_memory():
    status = Path("/proc/self/status")
    if not status.exists():
        return {}
    return {
        line.split(":")[0]: int(line.split()[1]) / 1024
        for line in status.read_text().splitlines()
        if line.startswith(("VmRSS:", "VmHWM:"))
    }


def measure(model, x, mode, device, seed, steps):
    is_cuda = device == "cuda"
    rss = host_memory().get("VmRSS")
    sync(device)
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
    # I synchronize at the window boundaries to include all queued work.
    start = time.perf_counter()
    for _ in range(steps):
        result = execute_forward(model, x, mode, device, seed)
        del result
    sync(device)
    elapsed = time.perf_counter() - start
    host = host_memory()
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
        "start_allocated_mib": allocated if is_cuda else None,
        "start_reserved_mib": reserved if is_cuda else None,
        "rss_start_mib": rss,
        "rss_end_mib": host.get("VmRSS"),
        "process_hwm_mib": host.get("VmHWM"),
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
    }


def export_torchlens(model, x, device, seed, output_dir):
    trace = execute_forward(model, x, "torchlens", device, seed)
    for name, records in (("layers", trace.layers), ("operations", trace.ops)):
        frame = records.to_pandas()
        columns = [
            "layer_label",
            "func_name",
            "module",
            "shape",
            "dtype",
            "param_shapes",
            "flops_forward",
            "activation_memory",
        ]
        if name == "operations":
            columns += [
                "label",
                "input_shapes",
                "func_duration",
                "has_saved_activation",
            ]
        else:
            columns += ["num_params"]
        table = frame[columns].copy()
        table["parents"] = [json.dumps(list(r.parents)) for r in records]
        table["saved_device"] = [
            str(r.out.device) if r.has_saved_activation else None for r in records
        ]
        table["memory_kib"] = table.activation_memory / 1024
        if name == "operations":
            table["host_duration_ms"] = table.func_duration * 1000
        else:
            shapes = dict(zip(table.layer_label, table["shape"]))
            table["input_shapes"] = [
                [shapes[parent] for parent in r.parents] for r in records
            ]
        table.to_csv(output_dir / f"torchlens_{name}.csv", index=False)
    info = dict(
        layers=len(trace.layers),
        operations=len(trace.ops),
        batch=len(x),
        saved=sum(bool(r.has_saved_activation) for r in trace.layers),
        trace_api=str(inspect.signature(tl.trace)),
        capture_api=str(inspect.signature(tl.options.CaptureOptions)),
    )
    (output_dir / "capture.json").write_text(json.dumps(info, indent=2))
    (output_dir / "torchlens_summary.txt").write_text(str(trace))


def diagnostics(model, x, device, seed, output_dir):
    for mode in ("baseline", "torchlens"):
        warmup(model, x, mode, device, seed, 3)
        with create_profiler("basic", device) as profiler:
            with torch.profiler.record_function("diagnostic_" + mode):
                for _ in range(3):
                    result = execute_forward(model, x, mode, device, seed)
                    del result
                sync(device)
        profiler.export_chrome_trace(str(output_dir / f"diagnostic_{mode}.json"))
        del profiler


def verify(model, x, device, seed):
    outputs = []

    def check(module, inputs, output):
        assert not module.training and not torch.is_grad_enabled()
        assert output.device == x.device and output.dtype == torch.float32
        outputs.append(output.detach().clone())

    with model.register_forward_hook(check):
        for mode in MODES:
            result = execute_forward(model, x, mode, device, seed)
            del result
            torch.testing.assert_close(outputs[-1], outputs[0])
    if len(outputs) != len(MODES):
        raise RuntimeError("Expected one forward per mode.")
    return [float((v - outputs[0]).abs().max()) for v in outputs]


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
                "elapsed_s": sum(row["elapsed_s"] for row in selected),
                "overhead_ms": mean_time - baseline_mean,
                "slowdown": mean_time / baseline_mean,
                "mean_ms": mean_time,
                **{
                    "mean_" + key: statistics.mean(values)
                    if (values := [r[key] for r in selected if r[key] is not None])
                    else None
                    for key in ("rss_start_mib", "rss_end_mib")
                },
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
    initial_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    original = x.cpu().clone()
    cpuinfo = Path("/proc/cpuinfo")
    config = {
        "cpu_model": next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            None,
        )
        if cpuinfo.exists()
        else None,
        "max_abs_output_error_by_mode": dict(
            zip(MODES, verify(model, x, device, seed))
        ),
        "input_shape": list(x.shape),
        "execution": "eager, manual attention",
        "detach_saved_activations": True,
        "window_policy": "rotate order, reseed, collect garbage, clear CUDA cache, warm up, collect garbage, synchronize, reset peaks, time, synchronize",
        "details": {"record_shapes": True, "with_stack": True},
        "profile_memory": False,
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
    for repetition in range(args.repeats):
        offset = repetition % len(MODES)
        for position, mode in enumerate(MODES[offset:] + MODES[:offset], 1):
            random.seed(seed)
            torch.manual_seed(seed)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            warmup(model, x, mode, device, seed, args.warmup)
            gc.collect()
            result = measure(model, x, mode, device, seed, args.steps)
            result.update(repetition=repetition + 1, position=position)
            rows.append(result)
            print(mode, repetition + 1, result["duration_ms"], "ms")
    torch.testing.assert_close(x.cpu(), original, rtol=0, atol=0)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value.cpu(), initial_weights[key], rtol=0, atol=0)
    summary = summarize(rows)
    baseline = summary[0]["mean_ms"]
    for row in rows:
        t = row["duration_ms"]
        row.update(
            overhead_ms=t - baseline,
            overhead_pct=overhead_pct(t, baseline),
            slowdown=t / baseline,
        )
    for filename, records in (("runs", rows), ("summary", summary)):
        write_csv(
            output_dir / f"{filename}.csv",
            [{k: "N/A" if v is None else v for k, v in row.items()} for row in records],
        )
    if args.trace:
        export_torchlens(model, x, device, seed, output_dir)
        if len(x) != 4:
            inspection = output_dir / "batch4"
            inspection.mkdir()
            export_torchlens(
                model, resident(data, 4, device)[0], device, seed, inspection
            )
        for mode in ("basic", "shapes_stacks"):
            export_profiler(model, x, mode, device, seed, output_dir)
        if device == "cuda":
            diagnostics(model, x, device, seed, output_dir)
    print("Experiment 4 complete.")
