import json
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.exp4_report import render_graph
from src.utils.exp8_traces import timelines

COLORS = {0: "#285681", 2: "#058070", 4: "#b55d07", 8: "#88499b"}
WORKERS = list(COLORS)


def read(path):
    return json.loads(path.read_text())


def load_tables(run):
    tables = {}
    cores = int(read(run / "environment.json")["env"]["SLURM_CPUS_PER_TASK"])
    for name in ("measurements", "batches", "cpu", "gpu", "startup"):
        df = pd.read_csv(run / f"{name}.csv")
        df["case"] = [
            f"{s}_{int(w)}" if s != "resident" else s
            for s, w in zip(df.storage, df.workers)
        ]
        tables[name] = df
    windows = tables["measurements"]
    windows["cpu_pct"] = (windows.main_pct + windows.worker_pct) / cores
    windows["pss_mib"] = (windows.pss_mib_start + windows.pss_mib_end) / 2
    return tables


def aggregate(tables, batch):
    rows = []
    for case, group in tables["measurements"].groupby("case", sort=False):
        batches = tables["batches"].query("case == @case")
        gpu = tables["gpu"].query("case == @case")
        wait = batches.wait_ms.dropna()
        w = group.workers.iloc[0]
        seconds = group.seconds.sum()
        steps = group.steps.sum()
        images = group.images.sum()
        assert len(batches) == steps and images == steps * batch
        assert len(group) == 5 and len(gpu) == group.samples.sum()
        row = {
            "case": case,
            "workers": w,
            "batch": batch,
            "windows": len(group),
            "steps": steps,
            "images": images,
            "seconds": seconds,
            "batch_ms": 1000 * seconds / steps,
            "images_s": images / seconds,
            "batch_sd_ms": group.batch_ms.std(),
            "throughput_sd": group.images_s.std(),
            "completion_ms": batches.completion_ms.mean(),
            "completion_sd_ms": batches.completion_ms.std(),
            "cv": batches.completion_ms.std() / batches.completion_ms.mean(),
            "host_ms": batches.host_ms.mean(),
            "host_sd_ms": batches.host_ms.std(),
            "waits": len(wait),
            "wait_ms": wait.mean(),
            "wait_sd_ms": wait.std(),
            "median_ms": wait.median(),
            "min_ms": wait.min(),
            "max_ms": wait.max(),
            "p95_ms": wait.quantile(0.95),
            "p99_ms": wait.quantile(0.99),
            "submit_ms": batches.submit_ms.mean(),
            "device_ms": batches.device_ms.mean(),
            "device_sd_ms": batches.device_ms.std(),
            "bytes_per_batch": batches.bytes.iloc[0],
            "effective_gb_s": batches.bytes.sum() / batches.device_ms.sum() / 1e6
            if len(wait)
            else np.nan,
            "samples": len(gpu),
            "gpu_pct": gpu.gpu_pct.mean(),
            "gpu_median": gpu.gpu_pct.median(),
            "gpu_min": gpu.gpu_pct.min(),
            "gpu_max": gpu.gpu_pct.max(),
            "memory_pct": gpu.memory_pct.mean(),
            "allocated_mib": group.allocated_mib.max(),
            "reserved_mib": group.reserved_mib.max(),
            "available_min_mib": group[["available_mib_start", "available_mib_end"]]
            .min()
            .min(),
            "shm_min_mib": group[["shm_free_mib_start", "shm_free_mib_end"]]
            .min()
            .min(),
        }
        for metric in ("cpu_pct", "main_pct", "worker_pct", "pss_mib"):
            row[metric] = group[metric].mean()
        for metric in ("rchar", "read_bytes", "voluntary", "involuntary"):
            row[metric] = group[metric].sum()
        if len(wait):
            row.update(
                factor=2 if w else None,
                prefetch_batches=2 * w,
                prefetch_images=2 * w * batch,
                capacity_mib=2 * w * batch * 3 * 64 * 64 * 4 / 2**20,
            )
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("case")
    reference = summary.loc["resident"]
    zero = summary.loc["shared_0", "images_s"]
    summary["speedup"] = summary.images_s / zero
    summary["gain_zero_pct"] = (summary.speedup - 1) * 100
    summary["relative_pct"] = summary.images_s / reference.images_s * 100
    summary["loss_pct"] = 100 - summary.relative_pct
    summary["additional_ms"] = summary.batch_ms - reference.batch_ms
    shared = summary.loc[[f"shared_{w}" for w in WORKERS]]
    summary["gain_previous_pct"] = shared.images_s.pct_change() * 100
    return summary


def lens(run, target):
    frames = []
    for w in (0, 8):
        source = run / "torchlens" / str(w)
        folder = target / f"lens_{w}"
        folder.mkdir(exist_ok=True)
        for name in (
            "torchlens_layers.csv",
            "torchlens_operations.csv",
            "capture.json",
        ):
            shutil.copyfile(source / name, folder / name)
        render_graph(source, folder)
        frame = pd.read_csv(folder / "torchlens_operations.csv")
        frames.append(frame.set_index("label", verify_integrity=True))
    fields = [
        "layer_label",
        "func_name",
        "module",
        "input_shapes",
        "shape",
        "activation_memory",
        "parents",
        "host_duration_ms",
    ]
    comparison = (
        frames[0][fields]
        .add_suffix("_0")
        .join(frames[1][fields].add_suffix("_8"), how="outer")
    )
    comparison["same_structure"] = True
    for name in fields[:-1]:
        comparison["same_structure"] &= (
            comparison[name + "_0"].fillna("").eq(comparison[name + "_8"].fillna(""))
        )
    comparison["source"] = "TorchLens func_duration (host)"
    comparison["device_ms"] = np.nan
    comparison.to_csv(target / "operations.csv")
    fig, ax = plt.subplots(figsize=(11, 3.6), layout="constrained")
    for w in (0, 8):
        ax.scatter(
            np.arange(len(comparison)),
            comparison[f"host_duration_ms_{w}"] * 1000,
            s=25,
            color=COLORS[w],
            label=f"{w} workers",
            marker="x" if w else "o",
        )
    ax.set(
        xlabel="Operation index in the collated table",
        ylabel="Instrumented host time (µs)",
        yscale="symlog",
        title="TorchLens  ·  one forward per configuration",
    )
    ax.legend()
    save(fig, target, "torchlens")
    return comparison


def save(fig, target, name):
    fig.savefig(target / f"{name}.png", dpi=145)
    plt.close(fig)


def panels(target, name, metrics, windows, summary, reference=False):
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(5.4 * len(metrics), 3.8),
        layout="constrained",
        squeeze=False,
    )
    for ax, (metric, title, unit) in zip(axes[0], metrics):
        for w, color in COLORS.items():
            vals = windows.loc[windows.workers == w, metric]
            point = (
                summary.at[f"shared_{w}", metric] if metric in summary else vals.mean()
            )
            ax.errorbar(
                w, point, yerr=vals.std(), fmt="o", capsize=4, color=color, ms=7
            )
        if reference:
            ax.axhline(
                summary.at["resident", metric],
                ls="--",
                color="#555555",
                label="Resident GPU inputs",
            )
            ax.legend(loc="best", fontsize=9)
        ax.set(
            xticks=WORKERS, xlabel="Workers", ylabel=unit, title=title, xlim=(-0.7, 8.7)
        )
        ax.grid(axis="y", alpha=0.22)
        if reference:
            ax.set_yscale("log")
            ax.set_ylabel(unit + " (log scale)")
        elif ax.get_ylim()[0] > 0:
            ax.set_ylim(bottom=0)
    save(fig, target, name)


def figures(tables, summary, target, cores):
    windows = tables["measurements"].query("storage == 'shared'").copy()
    batches = tables["batches"].query("storage == 'shared'")
    per_window = batches.groupby(["workers", "repeat"]).agg(
        wait_ms=("wait_ms", "mean"),
        submit_ms=("submit_ms", "mean"),
        device_ms=("device_ms", "mean"),
        completion_sd_ms=("completion_ms", "std"),
        cv=("completion_ms", lambda x: x.std() / x.mean()),
    )
    windows = windows.join(per_window, on=["workers", "repeat"])
    windows["gpu_pct"] = windows.mean_gpu_pct
    windows["gain_zero_pct"] = (
        windows.images_s
        / windows.repeat.map(windows[windows.workers == 0].set_index("repeat").images_s)
        - 1
    ) * 100
    windows["capacity_mib"] = windows.workers.map(
        summary.query("case != 'resident'")
        .drop_duplicates("workers")
        .set_index("workers")
        .capacity_mib
    )
    panels(
        target,
        "training",
        [
            ("images_s", "Training throughput", "Images/s"),
            ("batch_ms", "End-to-end batch time", "ms/batch"),
        ],
        windows,
        summary,
        True,
    )
    panels(
        target,
        "scaling",
        [
            ("images_s", "Pipeline throughput", "Images/s"),
            ("gain_zero_pct", "Change from zero workers", "%"),
        ],
        windows,
        summary,
    )
    panels(
        target,
        "variation",
        [
            ("completion_sd_ms", "Completion interval SD", "ms"),
            ("cv", "Coefficient of variation", "SD / mean"),
        ],
        windows,
        summary,
    )
    panels(
        target,
        "utilization",
        [
            ("cpu_pct", "Process CPU usage", "% of allocation"),
            ("gpu_pct", "GPU utilization", "%"),
        ],
        windows,
        summary,
    )
    panels(
        target,
        "memory",
        [
            ("pss_mib", "Measured process memory", "PSS (MiB)"),
            ("capacity_mib", "Theoretical image capacity", "MiB"),
        ],
        windows,
        summary,
    )
    panels(
        target,
        "transfer",
        [
            ("submit_ms", "Host submission", "ms/batch"),
            ("device_ms", "CUDA event interval", "ms/batch"),
        ],
        windows,
        summary,
    )
    panels(
        target,
        "startup",
        [
            ("loader_ms", "DataLoader construction", "ms"),
            ("iterator_ms", "Iterator creation", "ms"),
            ("ready_ms", "Time to first batch", "ms"),
        ],
        tables["startup"].query("storage == 'shared'"),
        summary,
    )
    fig, (ax, dist) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for w, c in COLORS.items():
        values = np.sort(batches[batches.workers == w].wait_ms)
        ax.errorbar(
            w,
            values.mean(),
            yerr=windows[windows.workers == w].wait_ms.std(),
            color=c,
            fmt="o",
            capsize=4,
        )
        dist.step(
            values,
            np.arange(1, len(values) + 1) / len(values),
            where="post",
            color=c,
            label=f"{w} workers",
        )
    ax.set(
        xticks=WORKERS,
        title="Mean next() duration",
        xlabel="Workers",
        ylabel="ms/batch",
    )
    dist.set(
        title="All measured waits",
        xlabel="Wait (ms, log scale)",
        xscale="log",
        ylabel="Cumulative fraction",
    )
    dist.legend()
    save(fig, target, "wait")
    fig, axes = plt.subplots(
        2, 2, figsize=(11, 5.6), layout="constrained", sharey=False
    )
    for ax, w in zip(axes.flat, WORKERS):
        cpu = tables["cpu"].query("storage=='shared' and workers==@w and repeat==0")
        cpu = cpu.groupby("offset_s").cpu_pct.sum() / cores
        gpu = tables["gpu"].query("storage=='shared' and workers==@w and repeat==0")
        ax.plot(cpu.index, cpu, color="#38475b", marker=".", label="CPU / allocation")
        ax.plot(
            gpu.offset_s, gpu.gpu_pct, color=COLORS[w], marker="o", ms=3, label="GPU"
        )
        ax.set(
            title=f"{w} workers  ·  first window",
            xlabel="Elapsed time (s)",
            ylabel="Utilization (%)",
            ylim=(-1, max(30, cpu.max() * 1.3, gpu.gpu_pct.max() * 1.3)),
        )
        ax.legend(loc="upper right", fontsize=8)
    save(fig, target, "series")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, metric, unit in zip(
        axes,
        ["images_s", "wait_ms", "mean_gpu_pct"],
        ["Images/s", "Mean wait (ms)", "GPU utilization (%)"],
    ):
        df = tables["measurements"].query("workers==4").copy()
        waits = (
            tables["batches"]
            .query("workers==4")
            .groupby(["storage", "repeat"])
            .wait_ms.mean()
        )
        points = df.join(waits, on=["storage", "repeat"]).pivot(
            index="repeat", columns="storage", values=metric
        )
        ax.plot(
            [0, 1],
            points[["shared", "scratch"]].values.T,
            color=COLORS[4],
            marker="o",
            alpha=0.65,
        )
        ax.set(
            xticks=[0, 1],
            xticklabels=["Shared", "Scratch"],
            ylabel=unit,
            xlim=(-0.3, 1.3),
        )
    fig.suptitle("Four workers  ·  paired windows with identical sample order")
    save(fig, target, "storage")


def report(run, target):
    target.mkdir(exist_ok=True, parents=True)
    tables = load_tables(run)
    summary = aggregate(tables, read(run / "configuration.json")["batch"])
    summary.to_csv(target / "summary.csv")
    summary.loc[["shared_4", "scratch_4"]].to_csv(target / "storage.csv")
    tables["startup"].groupby("case")[
        [
            "loader_ms",
            "iterator_ms",
            "first_next_ms",
            "ready_ms",
            "first_step_ms",
            "warm_s",
        ]
    ].agg(["mean", "std"]).to_csv(target / "startup.csv")
    figures(
        tables,
        summary,
        target,
        int(read(run / "environment.json")["env"]["SLURM_CPUS_PER_TASK"]),
    )
    traces = timelines(run, target)
    traces.to_csv(target / "gaps.csv", index=False)
    operations = lens(run, target)
    return tables, summary, traces, operations
