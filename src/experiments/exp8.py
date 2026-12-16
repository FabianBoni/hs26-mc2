import hashlib
import json
import os
import platform
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

from src.utils.benchmarking import load, train_step, write_csv
from src.utils.exp8_dataset import SubsetPlaces, stage
from src.utils.exp8_monitor import Monitor, memory
from src.utils.gpu_samples import sample_stats

BATCH = 256
WARM = 12
STEPS = 72
REPEATS = 5
WORKERS = (0, 2, 4, 8)


def loader(dataset, batch, workers, seed, use_pinned_memory=True, prefetch=2):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
        pin_memory=use_pinned_memory,
        prefetch_factor=prefetch if workers else None,
    )


def fetch(iterator):
    start = perf_counter()
    x, y = next(iterator)
    return x, y, perf_counter() - start


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def transfer(x, y):
    return x.to("cuda", non_blocking=True), y.to("cuda", non_blocking=True)


def prepare(dataset, workers, seed, reset):
    model, opt = reset()
    torch.cuda.synchronize()
    start = perf_counter()
    batches = loader(dataset, BATCH, workers, seed)
    created = perf_counter()
    iterator = iter(batches)
    ready = perf_counter()
    x, (y, ids), wait = fetch(iterator)
    arrived = perf_counter()
    assert (
        x.shape == (BATCH, 3, 64, 64)
        and x.dtype == torch.float32
        and y.dtype == torch.long
    )
    assert x.is_pinned() and y.is_pinned() and x.device.type == "cpu"
    before = perf_counter()
    inputs = transfer(x, y)
    loss = train_step(model, opt, *inputs)
    torch.cuda.synchronize()
    end = perf_counter()
    assert torch.isfinite(loss)
    startup = {
        "loader_ms": (created - start) * 1000,
        "iterator_ms": (ready - created) * 1000,
        "first_next_ms": wait * 1000,
        "ready_ms": (arrived - start) * 1000,
        "first_step_ms": (end - before) * 1000,
    }
    return model, opt, iterator, inputs, [ids], startup


def warmup(model, opt, iterator, inputs, order):
    start = perf_counter()
    for _ in range(WARM):
        if iterator is not None:
            x, (y, ids), _ = fetch(iterator)
            order.append(ids)
            inputs = transfer(x, y)
        train_step(model, opt, *inputs)
    torch.cuda.synchronize()
    return perf_counter() - start


def measure(model, opt, iterator, inputs, order, uuid, steps):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3 * steps + 1)]
    for event in events:
        event.record()
    monitor = Monitor(iterator, uuid)
    host = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    monitor.begin()
    torch.cuda.synchronize()
    epoch = time.time()
    start = perf_counter()
    events[0].record()
    for i in range(steps):
        before = perf_counter()
        wait = submit = None
        if iterator is not None:
            x, (y, ids), wait = fetch(iterator)
            order.append(ids)
            events[3 * i + 1].record()
            t = perf_counter()
            inputs = transfer(x, y)
            submit = (perf_counter() - t) * 1000
            events[3 * i + 2].record()
        loss = train_step(model, opt, *inputs)
        events[3 * i + 3].record()
        host.append((wait, submit, (perf_counter() - before) * 1000))
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    stats, cpu, gpu = monitor.finish(epoch, epoch + elapsed)
    assert torch.isfinite(loss) and len(monitor.pids) == 1 + len(
        getattr(iterator, "_workers", [])
    )
    rows = []
    volume = (
        sum(t.numel() * t.element_size() for t in inputs) if iterator is not None else 0
    )
    for i, (wait, submit, host_ms) in enumerate(host):
        previous, left, right, done = events[3 * i : 3 * i + 4]
        device_ms = left.elapsed_time(right) if volume else None
        rows.append(
            {
                "step": i,
                "wait_ms": wait * 1000 if volume else None,
                "submit_ms": submit,
                "device_ms": device_ms,
                "bytes": volume,
                "gb_s": volume / device_ms / 1e6 if device_ms else None,
                "host_ms": host_ms,
                "completion_ms": previous.elapsed_time(done),
                "offset_ms": events[0].elapsed_time(done),
            }
        )
    stats.update(
        {
            "start_unix": epoch,
            "seconds": elapsed,
            "steps": steps,
            "images": steps * BATCH,
            "batch_ms": elapsed * 1000 / steps,
            "images_s": steps * BATCH / elapsed,
            "allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
    )
    stats.update(sample_stats(gpu))
    return stats, rows, cpu, gpu


def validation(out, shared, local, reset, uuid):
    storage = stage(shared, local)
    save(out / "storage.json", storage)
    shutil.copy(shared / "subset.csv", out)
    print(storage)
    assert memory([os.getpid()])["shm_free_mib"] > 512
    dataset = SubsetPlaces(shared)
    hashes = []
    captures = []
    for workers in WORKERS:
        model, opt, it, inputs, _order, _startup = prepare(dataset, workers, 42, reset)
        monitor = Monitor(it, uuid)
        monitor.begin()
        now = time.time()
        while time.time() - now < 2:
            x, (y, _), _ = fetch(it)
            train_step(model, opt, *transfer(x, y))
        torch.cuda.synchronize()
        stats, _cpu, gpu = monitor.finish(now, time.time())
        assert len(monitor.pids) == workers + 1 and stats["pss_mib_end"] < 16000
        print(workers, stats, sample_stats(gpu))
        del it
        hashes.append(
            hashlib.sha256(
                b"".join(t.cpu().numpy().tobytes() for t in inputs)
            ).hexdigest()
        )
        if workers in (0, 8):
            captures.append((workers, inputs[0]))
    assert len(set(hashes)) == 1
    save(out / "first_batches.json", dict(zip(WORKERS, hashes)))
    from src.experiments.exp4 import export_torchlens

    for workers, x in captures:
        folder = out / "torchlens" / str(workers)
        folder.mkdir(parents=True)
        export_torchlens(reset()[0], x, "cuda", 42, folder)
    print("Validation and TorchLens completed")


def benchmark(out, shared, local, reset, uuid):
    datasets = {"shared": SubsetPlaces(shared), "scratch": SubsetPlaces(local)}
    conditions = [("shared", w) for w in WORKERS] + [("scratch", 4)]
    tables = {name: [] for name in ("measurements", "batches", "cpu", "gpu", "startup")}
    for rep in range(REPEATS):
        seed = 42 + rep
        expected = None
        for location, w in conditions[rep:] + conditions[:rep] + [("resident", None)]:
            key = {"repeat": rep, "seed": seed, "storage": location, "workers": w}
            model, opt, it, inputs, order, startup = prepare(
                datasets.get(location, datasets["shared"]), w or 0, seed, reset
            )
            if w is None:
                it = None
            startup["warm_s"] = warmup(model, opt, it, inputs, order)
            stats, batches, cpu, gpu = measure(
                model, opt, it, inputs, order, uuid, STEPS if w is not None else 1200
            )
            del it
            if w is not None:
                indices = torch.cat(order)
                assert indices.unique().numel() == len(indices)
                if expected is None:
                    expected = indices
                    (out / f"order_{rep}.txt").write_text(
                        "\n".join(map(str, indices.tolist()))
                    )
                assert torch.equal(indices, expected)
                assert len({row["pid"] for row in cpu}) == w + 1
            print(key, stats["seconds"], stats["images_s"], stats["samples"])
            for name, records in zip(tables, ([stats], batches, cpu, gpu, [startup])):
                tables[name].extend({**key, **row} for row in records)
        for name, rows in tables.items():
            write_csv(out / f"{name}.csv", rows)


def profile_pipeline(out, dataset, reset):
    from torch.profiler import ProfilerActivity, profile, record_function

    for workers in (0, 4, 8):
        model, opt, it, inputs, order, _ = prepare(dataset, workers, 42, reset)
        warmup(model, opt, it, inputs, order)
        folder = out / "traces" / str(workers)
        folder.mkdir(parents=True)
        with (
            profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof,
            record_function("pipeline"),
        ):
            for _ in range(6):
                with record_function("wait"):
                    x, (y, _), _ = fetch(it)
                with record_function("H2D"):
                    x, y = transfer(x, y)
                with record_function("reset"):
                    opt.zero_grad(set_to_none=True)
                with record_function("forward"):
                    logits = model(x)
                with record_function("loss"):
                    loss = torch.nn.functional.cross_entropy(logits, y)
                with record_function("backward"):
                    loss.backward()
                with record_function("optimizer"):
                    opt.step()
            torch.cuda.synchronize()
        del it
        prof.export_chrome_trace(str(folder / "trace.json"))
        (folder / "operators.txt").write_text(prof.key_averages().table(row_limit=-1))
        print("Captured", workers)


def main(out, mode, local):
    torch.set_num_interop_threads(1)
    data, reset = load(Path("data"), "cuda", 1)
    props = torch.cuda.get_device_properties(0)
    uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
    shared = Path(os.environ["PLACES365_ROOT"])
    assert (
        torch.cuda.device_count() == 1 and int(os.environ["SLURM_CPUS_PER_TASK"]) >= 10
    )
    if mode == "validate":
        save(
            out / "environment.json",
            {
                "job": os.environ["SLURM_JOB_ID"],
                "node": platform.node(),
                "gpu": props.name,
                "uuid": uuid,
                "capacity_mib": props.total_memory / 2**20,
                "python": platform.python_version(),
                "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "cpu": next(
                    line.split(":")[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if "model name" in line
                ),
                "affinity": sorted(os.sched_getaffinity(0)),
                "threads": torch.get_num_threads(),
                "interop": torch.get_num_interop_threads(),
                "versions": {
                    k: version(k)
                    for k in ("torch", "torchvision", "torchlens", "Pillow", "numpy")
                },
                "env": {
                    k: os.getenv(k)
                    for k in (
                        "CUDA_VISIBLE_DEVICES",
                        "SLURM_CPUS_PER_TASK",
                        "SLURM_MEM_PER_NODE",
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS",
                    )
                },
            },
        )
        save(
            out / "configuration.json",
            {
                "batch": BATCH,
                "warmup": WARM,
                "steps": STEPS,
                "repeats": REPEATS,
                "resident_steps": 1200,
                "workers": WORKERS,
                "prefetch": 2,
                "pin_memory": True,
                "persistent": False,
                "drop_last": True,
                "shuffle": True,
                "subset_seed": 42,
                "shuffle_seeds": list(range(42, 47)),
                "model_seed": data["seed"],
                "lr": data["lr"],
                "model": str(reset()[0]),
                "precision": torch.get_float32_matmul_precision(),
                "tf32": torch.backends.cudnn.allow_tf32,
                "optimizer": "Adam",
                "loss": "cross_entropy",
            },
        )
        validation(out, shared, local, reset, uuid)
    elif mode == "measure":
        benchmark(out, shared, local, reset, uuid)
    elif mode == "profile":
        profile_pipeline(out, SubsetPlaces(shared), reset)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
