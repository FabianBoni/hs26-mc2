"""Shared CPU settings and output handling for Experiments 1 and 2."""

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from src.utils.paths import new_run
from src.utils.smallvit import SmallViT


def configure_cpu():
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")


def training_pair():
    torch.manual_seed(42)
    model = SmallViT().cpu().float().train()
    return model, torch.optim.Adam(model.parameters(), lr=0.001)


def start_run(number, description, **settings):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--out", type=Path, help="New directory (default: a fresh run under Results)"
    )
    args = parser.parse_args()
    if args.out is None:
        out = new_run(number)
    else:
        out = args.out
        try:
            out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Output already exists: {out}")

    configure_cpu()
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    metadata = dict(
        experiment=number,
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        torchvision=version("torchvision"),
        cpu=cpu,
        threads=torch.get_num_threads(),
        dtype=str(torch.get_default_dtype()),
        precision=torch.get_float32_matmul_precision(),
        seed=42,
        optimizer="Adam",
        lr=0.001,
        slurm={
            k: os.getenv("SLURM_" + k)
            for k in ("JOB_ID", "CPUS_PER_TASK", "MEM_PER_NODE")
        },
        **settings,
    )
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Writing new CPU measurements to", out.resolve(), flush=True)
    return out
