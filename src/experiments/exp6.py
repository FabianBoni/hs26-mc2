import argparse
import gc
import inspect
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
import triton

from src.experiments.exp5 import capture, prepare_batch
from src.utils.benchmarking import load, train_step, write_csv

WARMUP = 15
WINDOWS = 5
STEPS = {4: 1600, 16: 1600, 256: 1000, 4096: 200}
RTOL = 1e-4
ATOL = 1e-5
UPDATE_ATOL = 5e-5
FLOOR = 1e-7


def save(path, values):
    path.write_text(json.dumps(values, indent=2, default=str))


def variant(model, use_compile):
    if use_compile:
        compiled_model = torch.compile(model)
        return compiled_model
    return model


def snapshot(model, network, opt, x, y):
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt.zero_grad(set_to_none=True)
    logits = network(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    values = {"output": logits.detach(), "loss": loss.detach()}
    for n, p in model.named_parameters():
        values[f"gradient/{n}"] = p.grad.detach().clone()
    opt.step()
    for n, p in model.named_parameters():
        values[f"update/{n}"] = p.detach() - initial[n]
    torch.cuda.synchronize()
    return values


def validate(reset, x, y, out):
    eager, opt = reset()
    model, other = reset()
    assert model is not eager
    torch.testing.assert_close(model.state_dict(), eager.state_dict(), rtol=0, atol=0)
    reference = snapshot(eager, eager, opt, x, y)
    network = variant(model, True)
    candidate = snapshot(model, network, other, x, y)
    assert reference.keys() == candidate.keys()
    rows = []
    for name, tensor in reference.items():
        test = candidate[name]
        diff = (test - tensor).abs()
        atol = UPDATE_ATOL if name.startswith("update/") else ATOL
        finite = bool(torch.isfinite(test).all() and torch.isfinite(tensor).all())
        error = ""
        try:
            torch.testing.assert_close(test, tensor, rtol=RTOL, atol=atol)
        except AssertionError as exc:
            error = str(exc)
        rows.append(
            {
                "batch": len(x),
                "tensor": name,
                "finite": finite,
                "max_abs": diff.max().item(),
                "max_rel": (diff / tensor.abs().clamp_min(FLOOR)).max().item(),
                "floor": FLOOR,
                "atol": atol,
                "rtol": RTOL,
                "passed": finite and not error,
                "error": error,
            }
        )
    write_csv(out / "correctness.csv", rows)
    failures = [r["tensor"] for r in rows if not r["passed"]]
    if failures:
        raise ValueError(f"Numerical mismatch in {failures}")


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def cold_start(model, opt, x, y, compiled, out):
    t0 = clock()
    network = variant(model, compiled)
    wrapper = clock() - t0
    start = clock()
    opt.zero_grad(set_to_none=True)
    forward = clock()
    logits = network(x)
    end_forward = clock()
    loss = torch.nn.functional.cross_entropy(logits, y)
    backward = clock()
    loss.backward()
    end_backward = clock()
    opt.step()
    end = clock()
    assert math.isfinite(loss.item())
    del loss, logits
    timings = {
        "wrapper_s": wrapper,
        "first_step_s": end - start,
        "forward_s": end_forward - forward,
        "backward_s": end_backward - backward,
        "reset_s": forward - start,
        "loss_s": backward - end_forward,
        "adam_s": end - end_backward,
    }
    rows = []
    for step in range(2, WARMUP + 1):
        before = clock()
        train_step(network, opt, x, y)
        rows.append({"step": step, "elapsed_s": clock() - before})
    write_csv(out / "warmup.csv", rows)
    timings["remaining_warmup_s"] = sum(r["elapsed_s"] for r in rows)
    timings["startup_s"] = (
        wrapper + timings["first_step_s"] + timings["remaining_warmup_s"]
    )
    save(out / "startup.json", timings)
    return network


def counters():
    from torch._dynamo.utils import counters as counts
    from torch._inductor import metrics

    return {
        "unique_graphs": counts["stats"]["unique_graphs"],
        "graph_breaks": sum(counts["graph_break"].values()),
        "generated_kernels": metrics.generated_kernel_count,
        "pre_fusion_nodes": metrics.ir_nodes_pre_fusion,
    }


def benchmark(reset, x, y, mode, out):
    compiled = mode == "compiled"
    model, opt = reset()
    lr = opt.param_groups[0]["lr"]
    initial = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    seed = torch.initial_seed()
    network = cold_start(model, opt, x, y, compiled, out)
    del opt
    steps = STEPS[len(x)]
    rows = []
    after_startup = counters()
    events = []
    torch._dynamo.on_compile_start(lambda event: events.append(str(event)))
    if compiled and not after_startup["unique_graphs"]:
        raise RuntimeError("No compiled graph recorded.")
    for rep in range(1, WINDOWS + 1):
        torch.manual_seed(seed)
        model.load_state_dict(initial)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        gc.collect()
        torch.cuda.empty_cache()
        for _ in range(WARMUP):
            train_step(network, opt, x, y)
        torch.cuda.synchronize()
        before = counters()
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        for _ in range(steps):
            loss = train_step(network, opt, x, y)
        elapsed = clock() - start
        after = counters()
        if not math.isfinite(loss.item()):
            raise ValueError("Non-finite loss")
        rows.append(
            {
                "batch": len(x),
                "mode": mode,
                "rep": rep,
                "warmup": WARMUP,
                "steps": steps,
                "images": len(x) * steps,
                "elapsed_s": elapsed,
                "step_ms": 1000 * elapsed / steps,
                "images_s": len(x) * steps / elapsed,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "loss": loss.item(),
                "graphs_before": before["unique_graphs"],
                "graphs_after": after["unique_graphs"],
                "kernels_before": before["generated_kernels"],
                "kernels_after": after["generated_kernels"],
            }
        )
        write_csv(out / "measurements.csv", rows)
        print(mode, len(x), rep, elapsed, flush=True)
        del opt, loss
        save(out / "post_startup_compilations.json", events)
        if events or before != after or before != after_startup:
            raise RuntimeError("Compiler counters changed after startup.")


def diagnostics(out):
    from torch._dynamo import utils

    keys, values = utils.compile_times(repr="csv")
    save(out / "compiler_times.json", dict(zip(keys, values)))
    save(
        out / "compiler.json",
        {
            **counters(),
            "counters": {
                k: {str(key): value for key, value in v.items()}
                for k, v in utils.counters.items()
            },
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "bench", "profile"])
    parser.add_argument("batch", type=int, choices=list(STEPS))
    parser.add_argument("mode", choices=["eager", "compiled"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    assert torch.cuda.device_count() == 1
    assert torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()
    data, reset = load(Path("data"), "cuda", 4)
    x, y = prepare_batch(args.batch)
    props = torch.cuda.get_device_properties(0)
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    env = {
        "gpu": props.name,
        "uuid": str(props.uuid),
        "capacity_mib": props.total_memory / 2**20,
        "free_mib": torch.cuda.mem_get_info()[0] / 2**20,
        "cpu": cpu,
        "node": platform.node(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "job": os.environ["SLURM_JOB_ID"],
        "threads": torch.get_num_threads(),
        "compiler": str(inspect.signature(torch.compile)),
        "lr": data["lr"],
        "seed": data["seed"],
        "batch": len(x),
        "mode": args.mode,
        "stage": args.stage,
        "windows": WINDOWS,
        "warmup": WARMUP,
        "steps": STEPS[len(x)],
        "dtype": str(x.dtype),
        "precision": torch.get_float32_matmul_precision(),
        "model": "SmallViT manual attention",
        "optimizer": "Adam",
        "loss": "cross_entropy",
        "settings": {
            k: os.getenv(k)
            for k in (
                "TORCHINDUCTOR_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "CUDA_CACHE_PATH",
                "TORCHINDUCTOR_COMPILE_THREADS",
                "TORCH_LOGS",
                "CUDA_VISIBLE_DEVICES",
                "SLURM_CPUS_PER_TASK",
                "SLURM_MEM_PER_NODE",
            )
        },
    }
    save(out / "environment.json", env)
    print(args.stage, args.mode, len(x), props.name, flush=True)
    try:
        if args.stage == "validate":
            validate(reset, x, y, out)
        elif args.stage == "bench":
            benchmark(reset, x, y, args.mode, out)
        else:
            model, opt = reset()
            network = variant(model, args.mode == "compiled")
            capture(lambda: (network, opt), x, y, out)
        diagnostics(out)
    except torch.cuda.OutOfMemoryError as exc:
        save(
            out / "oom.json",
            {"error": str(exc), "peak_mib": torch.cuda.max_memory_allocated() / 2**20},
        )
        raise SystemExit(42) from exc
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
