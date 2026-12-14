import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

from src.utils.gpu_samples import sample_stats

COLORS = ["#195d90", "#008472", "#ae5f10", "#79449b"]


def analyze(run):
    if not (run / "DONE").exists():
        raise ValueError("The job is incomplete.")
    config = json.loads((run / "configuration.json").read_text())
    environment = json.loads((run / "environment.json").read_text())
    batches = [int(x) for x in (run / "batches.txt").read_text().split()]
    validation = pd.DataFrame(
        [json.loads(p.read_text()) for p in run.glob("batch_*/validation.json")]
    ).sort_values("batch")
    assert validation.query("status == 'passed'").batch.tolist() == batches
    assert validation.uuid.eq(environment["uuid"]).all()
    rows = []
    windows = []
    samples = []
    for batch in batches:
        folder = run / f"batch_{batch}"
        w = pd.read_csv(folder / "measurements.csv")
        s = pd.read_csv(folder / "samples.csv")
        assert w.rep.tolist() == list(range(1, config["repeats"] + 1))
        assert w.steps.nunique() == 1 and w.warmup.eq(config["warmup"]).all()
        for frame in (w, s):
            assert (
                frame.batch.eq(batch).all() and frame.uuid.eq(environment["uuid"]).all()
            )
        assert (w.steps * batch == w.images).all()
        np.testing.assert_allclose(w.step_ms, 1000 * w.elapsed_s / w.steps)
        np.testing.assert_allclose(w.images_s, w.images / w.elapsed_s)
        assert (w.peak_reserved_mib >= w.peak_allocated_mib).all()
        assert (w.peak_allocated_mib >= w.allocated_mib).all()
        assert (w.peak_reserved_mib >= w.reserved_mib).all()
        assert (w.total_mib >= w.peak_reserved_mib).all()
        assert s.gpu_pct.between(0, 100).all()
        for row in w.itertuples():
            points = s[s.rep == row.rep]
            assert points.offset_s.between(1, row.elapsed_s).all()
            assert points.offset_s.is_monotonic_increasing
            for k, v in sample_stats(points.to_dict("records")).items():
                if pd.notna(v):
                    np.testing.assert_allclose(getattr(row, k), v)
        windows.append(w)
        samples.append(s)
        rows.append(
            {
                "batch": batch,
                "windows": len(w),
                "warmup_per_window": w.warmup.iloc[0],
                "steps": w.steps.sum(),
                "images": w.images.sum(),
                "elapsed_s": w.elapsed_s.sum(),
                "step_ms": 1000 * w.elapsed_s.sum() / w.steps.sum(),
                "median_step_ms": w.step_ms.median(),
                "sd_step_ms": w.step_ms.std(),
                "images_s": w.images.sum() / w.elapsed_s.sum(),
                "sd_images_s": w.images_s.std(),
                "peak_allocated_mib": w.peak_allocated_mib.max(),
                "peak_reserved_mib": w.peak_reserved_mib.max(),
                "total_mib": w.total_mib.iloc[0],
                "sd_gpu_pct": w.mean_gpu_pct.std(),
                **sample_stats(s.to_dict("records")),
            }
        )
    summary = pd.DataFrame(rows).set_index("batch")
    summary["gain_pct"] = 100 * summary.images_s.pct_change()
    summary["speedup"] = summary.images_s / summary.loc[4, "images_s"]
    for name, frame in [
        ("measurements", pd.concat(windows)),
        ("samples", pd.concat(samples)),
        ("validation", validation),
    ]:
        frame.to_csv(run / f"{name}.csv", index=False, na_rep="N/A")
    summary.to_csv(run / "summary.csv", na_rep="N/A")
    return validation, summary, pd.concat(windows), pd.concat(samples)


def merge_intervals(events):
    merged = []
    for start, end in sorted((e["ts"], e["ts"] + e["dur"]) for e in events):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return np.array(merged)


def trace_metrics(run, batch):
    folder = run / f"batch_{batch}"
    events = json.loads((folder / "trace.json").read_bytes())["traceEvents"]
    (span,) = [
        e
        for e in events
        if e.get("cat") == "user_annotation" and e["name"] == "training_window"
    ]
    start = span["ts"]
    events = [
        e for e in events if "dur" in e and start <= e["ts"] < start + span["dur"]
    ]
    devices = [
        e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    kernels = [e for e in devices if e["cat"] == "kernel"]
    launches = [
        e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver")
        and "launchkernel" in e["name"].lower()
    ]
    phases = [
        e
        for e in events
        if e.get("cat") == "user_annotation"
        and e["name"] in ("reset_gradients", "forward", "loss", "backward", "update")
    ]
    assert launches and kernels
    assert all(
        sum(e["name"] == name for e in phases) == 3
        for name in ("reset_gradients", "forward", "loss", "backward", "update")
    )
    kernel_table = pd.DataFrame(
        [
            {
                "name": e["name"],
                "start_us": e["ts"] - start,
                "duration_us": e["dur"],
                "stream": e["tid"],
            }
            for e in kernels
        ]
    )
    kernel_table.to_csv(folder / "kernels.csv", index=False)
    busy = merge_intervals(devices)
    gaps = busy[1:, 0] - busy[:-1, 1]
    pd.DataFrame({"start_us": busy[:, 0] - start, "end_us": busy[:, 1] - start}).to_csv(
        folder / "activity.csv", index=False
    )
    pd.DataFrame({"start_us": busy[:-1, 1] - start, "duration_us": gaps}).to_csv(
        folder / "gaps.csv", index=False
    )
    dt = kernel_table.duration_us
    stats = {
        "batch": batch,
        "kernels": len(dt),
        "streams": kernel_table.stream.nunique(),
        "launch_calls": len(launches),
        "copy_events": sum(e["cat"] == "gpu_memcpy" for e in devices),
        "set_events": sum(e["cat"] == "gpu_memset" for e in devices),
        "launch_union_ms": np.diff(merge_intervals(launches), axis=1).sum() / 1000,
        "median_kernel_us": dt.median(),
        "mean_kernel_us": dt.mean(),
        "p95_kernel_us": dt.quantile(0.95),
        "max_kernel_us": dt.max(),
        "kernel_union_ms": np.diff(merge_intervals(kernels), axis=1).sum() / 1000,
        "activity_ms": np.diff(busy, axis=1).sum() / 1000,
        "gaps": len(gaps),
        "gap_ms": gaps.sum() / 1000,
        "max_gap_us": gaps.max() if gaps.size else 0,
        "activity_span_ms": (busy[-1, 1] - busy[0, 0]) / 1000,
    }
    np.testing.assert_allclose(
        stats["activity_ms"] + stats["gap_ms"], stats["activity_span_ms"]
    )
    return stats, dt, (span, phases, launches, devices)


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def batch_axis(ax, batches):
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches, labels=batches)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(min(batches) / 2.4, max(batches) * 2.4)
    ax.set_xlabel("Batch size (images, log₂ scale)")
    ax.grid(axis="y", alpha=0.23)
    ax.spines[["top", "right"]].set_visible(False)


def performance_plots(stats, samples, out):
    batches = stats.index
    for key, unit, error, title in [
        ("step_ms", "Time per step (ms)", "sd_step_ms", "Training step time"),
        ("images_s", "Throughput (images/s)", "sd_images_s", "Training throughput"),
        ("peak_allocated_mib", "Peak allocation (MiB)", None, "GPU memory"),
        (
            "mean_gpu_pct",
            "GPU utilization (%)",
            "sd_gpu_pct",
            "Sampled GPU utilization",
        ),
        (
            "gain_pct",
            "Throughput change (%)",
            None,
            "Throughput change from the previous batch size",
        ),
        (
            "speedup",
            "Throughput ratio (×)",
            None,
            "Throughput relative to batch size 4",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(8, 3.35), layout="constrained")
        batch_axis(ax, batches)
        for i, (batch, value) in enumerate(stats[key].items()):
            if pd.isna(value):
                continue
            ax.errorbar(
                batch,
                value,
                yerr=stats.loc[batch, error] if error else None,
                fmt="o",
                capsize=5,
                color=COLORS[i],
                ms=8,
            )
            label = f"{value:,.2f}"
            if key == "gain_pct":
                label = f"{batches[i - 1]} → {batch}\n{value:+.2f}%"
            ax.annotate(
                label,
                (batch, value),
                ha="center",
                xytext=(0, 12),
                textcoords="offset points",
                fontsize=9,
            )
        ax.margins(y=0.35)
        if stats[key].min() >= 0:
            ax.set_ylim(bottom=-0.035 * stats[key].max())
        if key == "mean_gpu_pct":
            ax.set_ylim(0, 115)
            ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel(unit)
        ax.set_title(
            title + ("   ·   ± 1 window SD" if error else ""), loc="left", weight="bold"
        )
        save(fig, out / f"{key}.png")
    fig, ax = plt.subplots(figsize=(8, 3.65), layout="constrained")
    batch_axis(ax, batches)
    for key, marker, label in [
        ("peak_reserved_mib", "s", "Reserved"),
        ("peak_allocated_mib", "o", "Allocated"),
    ]:
        ax.scatter(
            batches,
            stats[key],
            marker=marker,
            s=95 if marker == "s" else 35,
            label=label,
            facecolors="none" if marker == "s" else COLORS,
            edgecolors=COLORS,
        )
    ax.set_yscale("log", base=2)
    ax.margins(y=0.10)
    low = int(np.floor(np.log2(stats.peak_allocated_mib.min())))
    high = int(np.ceil(np.log2(stats.peak_reserved_mib.max())))
    ticks = 2 ** np.arange(low, high + 1)
    ax.set_yticks(ticks, labels=ticks)
    ax.set_ylabel("Peak GPU memory (MiB, log₂ scale)")
    ax.legend()
    ax.set_title("PyTorch allocator peaks", loc="left", weight="bold")
    save(fig, out / "memory.png")
    fig, axes = plt.subplots(
        len(batches), 3, sharex=True, sharey=True, figsize=(10, 6), layout="constrained"
    )
    for i, batch in enumerate(batches):
        for j, ax in enumerate(axes[i]):
            selected = samples[(samples.batch == batch) & (samples.rep == j + 1)]
            ax.scatter(selected.offset_s, selected.gpu_pct, s=10, color=COLORS[i])
            ax.set_ylim(-4, 105)
            ax.grid(alpha=0.18)
            if not i:
                ax.set_title(f"Window {j + 1}")
            if not j:
                ax.set_ylabel(f"Batch {batch}\nGPU (%)")
    axes[0, 0].set_xlim(left=0)
    fig.supxlabel("Seconds from window start")
    fig.suptitle("GPU utilization samples   ·   250 ms polling", weight="bold")
    save(fig, out / "samples.png")


def trace_plots(run, batches, out):
    fig, axes = plt.subplots(
        4, 1, figsize=(11, 9.3), height_ratios=[3, 1, 3, 1], layout="constrained"
    )
    distribution, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    rows = []
    for batch, panel, detail, color in zip(
        batches, axes[::2], axes[1::2], [COLORS[0], COLORS[-1]]
    ):
        stats, durations, (span, phases, launches, devices) = trace_metrics(run, batch)
        rows.append(stats)
        ordered = np.sort(durations)
        ax.step(
            ordered,
            100 * np.arange(1, len(ordered) + 1) / len(ordered),
            where="post",
            label=f"Batch {batch}   ·   {len(ordered):,} kernels",
            color=color,
            lw=2,
        )

        def lane(events, y, tint, origin=span["ts"], axis=panel):
            intervals = [((e["ts"] - origin) / 1000, e["dur"] / 1000) for e in events]
            axis.broken_barh(
                intervals,
                (y - 0.34, 0.68),
                facecolors=tint,
                edgecolors=tint,
                linewidths=0.25,
            )

        for j, name in enumerate(
            ["update", "backward", "loss", "forward", "reset_gradients"]
        ):
            lane([e for e in phases if e["name"] == name], j + 3, "#48596d")
        lane(launches, 2, "#48596d")
        lane([e for e in devices if e["cat"] != "kernel"], 1, color)
        lane([e for e in devices if e["cat"] == "kernel"], 0, color)
        panel.set_yticks(
            range(8),
            [
                "GPU kernels",
                "GPU copies / sets",
                "CPU kernel launches",
                "CPU Adam",
                "CPU backward",
                "CPU loss",
                "CPU forward",
                "CPU gradient reset",
            ],
        )
        panel.set_title(
            f"Batch {batch}   ·   Three profiled steps",
            color=color,
            loc="left",
            weight="bold",
        )
        panel.set_xlim(0, span["dur"] / 1000)
        panel.set_xlabel("Time from annotation start (ms)")
        panel.grid(axis="x", alpha=0.22)
        first = sorted(
            (e for e in devices if e["cat"] == "kernel"), key=lambda e: e["ts"]
        )[:20]
        origin = first[0]["ts"]
        stop = first[-1]["ts"] + first[-1]["dur"]

        def zoom(events, y, tint, begin=origin, end=stop, axis=detail):
            intervals = [
                (e["ts"] - begin, e["dur"])
                for e in events
                if e["ts"] < end and e["ts"] + e["dur"] > begin
            ]
            axis.broken_barh(intervals, (y - 0.31, 0.62), facecolors=tint, linewidths=0)

        zoom(launches, 1, "#48596d")
        zoom(devices, 0, color)
        detail.set_xlim(0, stop - origin)
        detail.set_yticks([0, 1], ["GPU activity", "CPU kernel launches"])
        detail.set_xlabel(
            f"Batch {batch}   ·   First 20 kernels   ·   Time from first kernel start (µs)"
        )
        detail.grid(axis="x", alpha=0.22)
    ax.set_xscale("log")
    ax.set_xlabel("Kernel duration (µs, log scale)")
    ax.set_ylabel("Kernels at or below duration (%)")
    ax.set_title(
        "Empirical distribution of CUDA kernel durations", loc="left", weight="bold"
    )
    ax.legend()
    ax.grid(alpha=0.2)
    save(distribution, out / "kernels.png")
    save(fig, out / "timeline.png")
    comparison = pd.DataFrame(rows).set_index("batch")
    comparison.to_csv(run / "trace_summary.csv")
    return comparison
