import csv
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path


def load(folder, device, threads):
    from src.utils.smallvit import Model, load_weights
    import torch

    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. CPU fallback is disabled.")

    data = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)

    def reset():
        random.seed(data["seed"])
        torch.manual_seed(data["seed"])
        model = Model(**data["kwargs"])
        load_weights(model, data["weights"])
        model = model.float().to(device).train()
        return model, torch.optim.Adam(model.parameters(), lr=data["lr"])

    return data, reset


def resident(data, batch, device):
    import torch

    if batch not in data["batches"]:
        raise ValueError(f"No input images are available for batch size {batch}.")
    x, y = data["batches"][batch]
    if (
        x.dtype != torch.float32
        or y.dtype != torch.long
        or len(x) != batch
        or len(y) != batch
    ):
        raise ValueError("Unexpected batch size or data type.")
    return x.to(device), y.to(device)


def train_step(model, optimizer, x, y):
    import torch

    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.detach()


def sync(device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def window(operation, device, steps, batch):

    import torch

    # Include all queued device work within the measurement boundaries.
    sync(device)
    is_cuda = device == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(steps):
        operation()
    sync(device)
    elapsed = time.perf_counter() - start
    return dict(
        batch=batch,
        steps=steps,
        images=batch * steps,
        seconds=elapsed,
        ms=1000 * elapsed / steps,
        images_s=batch * steps / elapsed,
        allocated_bytes=torch.cuda.max_memory_allocated() if is_cuda else None,
        reserved_bytes=torch.cuda.max_memory_reserved() if is_cuda else None,
    )


def trace(operation, device, path):
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile

    sync(device)
    with profile(
        activities=[ProfilerActivity.CPU]
        + ([ProfilerActivity.CUDA] if device == "cuda" else []),
        record_shapes=True,
        profile_memory=True,
    ) as profiler:
        for _ in range(5):
            operation()
            profiler.step()
        sync(device)
    profiler.export_chrome_trace(str(path))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_meta(output_dir, args, data):
    from importlib.metadata import PackageNotFoundError, version

    import torch

    packages = {}
    for name in ("torch", "torchvision", "torchlens", "wandb"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    meta = dict(
        args=vars(args),
        versions=packages,
        python=platform.python_version(),
        host=platform.node(),
        cpu=platform.processor() or platform.machine(),
        threads=torch.get_num_threads(),
        seed=data["seed"],
        lr=data["lr"],
        cuda=torch.version.cuda,
        precision=torch.get_float32_matmul_precision(),
        slurm={
            k: os.getenv("SLURM_" + k)
            for k in (
                "JOB_ID",
                "CPUS_PER_TASK",
                "JOB_GPUS",
                "JOB_PARTITION",
                "MEM_PER_NODE",
                "NTASKS",
            )
        },
        hashes={
            f: hashlib.file_digest(
                (
                    args.source / f if f == "inputs.pt" else Path(__file__).with_name(f)
                ).open("rb"),
                "sha256",
            ).hexdigest()
            for f in ("inputs.pt", "smallvit.py")
        },
    )
    if args.device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        meta.update(gpu=properties.name, vram=properties.total_memory)
    (output_dir / "meta.json").write_text(json.dumps(meta, default=str, indent=2))
