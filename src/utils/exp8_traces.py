import gzip
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        elif end > start:
            result.append((start, end))
    return result


def length(intervals):
    return sum(b - a for a, b in intervals)


def overlap(left, right):
    return length(left) + length(right) - length(union(left + right))


def trace(folder):
    path = folder / "trace.json"
    content = (
        path.read_bytes()
        if path.exists()
        else gzip.decompress((folder / "trace.json.gz").read_bytes())
    )
    events = json.loads(content)["traceEvents"]
    spans = [e for e in events if e.get("ph") == "X" and e.get("dur", 0) > 0]
    (window,) = [
        e for e in spans if e["name"] == "pipeline" and e["cat"] == "user_annotation"
    ]
    # The eight-worker trace lacks GPU copy records for the first update.
    waits = sorted(
        e["ts"] for e in spans if e["name"] == "wait" and e["cat"] == "user_annotation"
    )
    assert len(waits) == 6
    start = waits[1]
    duration = (window["ts"] - start + window["dur"]) / 1000
    lanes = {
        name: []
        for name in [
            "wait",
            "H2D",
            "reset",
            "forward",
            "loss",
            "backward",
            "optimizer",
            "launch",
            "copy",
            "set",
            "kernel",
        ]
    }
    h2d = []
    for event in spans:
        name = event["name"]
        category = event.get("cat")
        if category == "user_annotation" and name in lanes:
            lane = name
        elif category in ("cuda_runtime", "cuda_driver") and "launch" in name.lower():
            lane = "launch"
        elif category in ("gpu_memcpy", "gpu_memset", "kernel"):
            lane = {"gpu_memcpy": "copy", "gpu_memset": "set", "kernel": "kernel"}[
                category
            ]
        else:
            continue
        a = (event["ts"] - start) / 1000
        b = min(duration, a + event["dur"] / 1000)
        if b > max(0, a):
            span = (max(0, a), b)
            lanes[lane].append(span)
            if lane == "copy" and "htod" in name.lower():
                h2d.append(span)
    assert len(lanes["wait"]) == 5 and len(h2d) == 10 and lanes["kernel"]
    counts = {k: len(v) for k, v in lanes.items()}
    lanes = {key: union(v) for key, v in lanes.items()}
    busy = union(lanes["kernel"] + lanes["copy"] + lanes["set"])
    gaps = [
        (a, b)
        for a, b in zip([0] + [e for _, e in busy], [s for s, _ in busy] + [duration])
        if a < b
    ]
    total = length(gaps)
    stats = {
        "start_in_region_ms": (start - window["ts"]) / 1000,
        "h2d_copies": len(h2d),
        "window_ms": duration,
        "gaps": len(gaps),
        "idle_ms": total,
        "idle_pct": 100 * total / duration,
        "mean_gap_ms": total / len(gaps) if gaps else 0,
        "max_gap_ms": max((b - a for a, b in gaps), default=0),
        "compute_inactive_ms": duration - length(lanes["kernel"]),
        "kernel_ms": length(lanes["kernel"]),
        "copy_ms": length(lanes["copy"]),
        "set_ms": length(lanes["set"]),
        "h2d_ms": length(union(h2d)),
        "kernel_h2d_overlap_ms": overlap(lanes["kernel"], union(h2d)),
        "wait_ms": length(lanes["wait"]),
        "wait_idle_ms": overlap(gaps, lanes["wait"]),
        "wait_kernel_ms": overlap(lanes["wait"], lanes["kernel"]),
        "launch_calls": counts["launch"],
        "kernels": counts["kernel"],
    }
    assert np.isclose(total + length(busy), duration)
    lanes["gap"] = gaps
    return stats, lanes


def timelines(run, target):
    names = [
        "CPU · next",
        "CPU · H2D",
        "Reset",
        "Forward",
        "Loss",
        "Backward",
        "Optimizer",
        "CUDA launches",
        "GPU · copies",
        "GPU · memset",
        "GPU · kernels",
        "GPU · gaps",
    ]
    colors = (
        ["#c47718", "#4589aa"]
        + ["#74549c"] * 5
        + ["#34455b", "#4589aa", "#998752", "#087f70", "#b34351"]
    )
    rows = []
    for w in (0, 4, 8):
        stats, lanes = trace(run / "traces" / str(w))
        rows.append(dict(workers=w, **stats))
        pd.DataFrame(
            [(k, a, b) for k, v in lanes.items() for a, b in v],
            columns=["lane", "start_ms", "end_ms"],
        ).to_csv(target / f"intervals_{w}.csv", index=False)
        fig, axes = plt.subplots(
            1, 2, figsize=(13, 4.2), layout="constrained", width_ratios=[1.5, 1]
        )
        for ax in axes:
            for j, (intervals, color) in enumerate(zip(lanes.values(), colors)):
                if intervals:
                    ax.broken_barh(
                        [(a, b - a) for a, b in intervals],
                        (j - 0.36, 0.72),
                        facecolors=color,
                        linewidth=0,
                    )
            ax.set_yticks(range(len(names)), names)
            ax.set_ylim(len(names) - 0.4, -0.6)
            ax.set_xlabel("Time from start of profile region (ms)")
            ax.grid(axis="x", alpha=0.2)
        axes[0].set_xlim(0, stats["window_ms"])
        axes[0].set_title(f"{w} workers  ·  steps 2–6")
        axes[1].set_title("First transfer and update in this interval")
        axes[1].set_xlim(max(0, lanes["H2D"][0][0] - 0.5), lanes["wait"][1][0] + 0.5)
        fig.savefig(target / f"timeline_{w}.png", dpi=145)
        plt.close(fig)
    return pd.DataFrame(rows)
