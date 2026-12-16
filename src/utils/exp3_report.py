import json
import math

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.reporting import read_json
from src.utils.results import table

PHASES = ["forward_loss_ms", "backward_ms", "optimizer_ms"]
BATCHES = (4, 64)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_run(folder, device):
    runs = table(folder)
    summary = table(folder, "summary.csv").set_index(["batch", "kind"])
    meta = json.loads((folder / "metadata.json").read_text())
    require(meta["device"] == device, f"Unexpected device in {folder}")
    gpu = device == "cuda:0"
    if gpu:
        require(
            meta["slurm"]["JOB_ID"] and meta["gpu"] and meta["device_count"] == 1,
            "Missing GPU allocation",
        )
        require(
            (runs.reserved_peak >= runs.allocated_peak).all()
            and (runs.allocated_peak > 0).all(),
            "Invalid GPU memory peaks",
        )
    kinds = ["step", "H2D"] if gpu else ["step"]
    repeats, steps = meta["repeats"], meta["steps"]
    require(
        repeats >= 3 and steps > 0 and meta["warmup"] > 0,
        "Invalid measurement protocol",
    )
    require(
        len(runs) == repeats * len(kinds) * 2 and len(summary) == len(kinds) * 2,
        "Unexpected row count",
    )
    phase_rows = []
    for batch in BATCHES:
        for kind in kinds:
            group = runs[(runs.batch == batch) & (runs.kind == kind)]
            require(
                sorted(group.rep) == list(range(1, repeats + 1)), "Missing repetition"
            )
            require(
                (group.steps == steps).all() and (group.images == steps * batch).all(),
                "Inconsistent workload",
            )
            require(
                all(
                    t > 0 and math.isclose(rate, 1000 * batch / t)
                    for t, rate in zip(group.ms, group.images_s)
                ),
                "Invalid rate",
            )
            row = summary.loc[(batch, kind)]
            for metric in ("ms", "images_s"):
                require(
                    math.isclose(row[metric], group[metric].mean())
                    and math.isclose(row["sd_" + metric], group[metric].std()),
                    "Summary mismatch",
                )
        phases = table(folder, f"phases_{batch}.csv")
        expected = pd.MultiIndex.from_product(
            [range(1, repeats + 1), range(1, steps + 1)]
        )
        require(
            phases.set_index(["rep", "step"]).index.equals(expected)
            and (phases.batch == batch).all(),
            "Missing phase measurements",
        )
        require(
            (phases[PHASES] >= 0).all().all()
            and phases[PHASES].map(math.isfinite).all().all(),
            "Invalid phase times",
        )
        means = phases.groupby("rep")[PHASES].mean()
        phase_rows.append(
            {
                "batch": batch,
                **means.mean().to_dict(),
                **means.std().add_prefix("sd_").to_dict(),
            }
        )
        operators = table(folder, f"operators_{batch}.csv")
        require((operators.self_cpu_us > 0).any(), "Missing CPU operator times")
        events = trace_events(folder, batch)
        for name in ("Forward + loss", "Backward", "Adam"):
            require(
                sum(e["cat"] == "user_annotation" and e["name"] == name for e in events)
                == meta["profile_steps"],
                f"Missing {name} ranges",
            )
        if gpu:
            kernels = table(folder, f"kernels_{batch}.csv")
            require(
                kernels.calls.sum() == sum(e["cat"] == "kernel" for e in events) > 0,
                "Missing CUDA kernels",
            )
            require(
                (operators.self_device_us > 0).any(), "Missing device operator times"
            )
            require(
                any("launch" in e["name"].lower() for e in events),
                "No CPU kernel launch events",
            )
    return meta, summary.unstack("kind"), pd.DataFrame(phase_rows).set_index("batch")


def trace_events(folder, batch):
    trace = read_json(folder / f"trace_{batch}.json")
    return [
        event
        for event in trace["traceEvents"]
        if event.get("ph") == "X" and "dur" in event and "cat" in event
    ]


def matched_runs(cpu, gpu):
    host = read_run(cpu, "cpu")
    accelerator = read_run(gpu, "cuda:0")
    for key in (
        "hashes",
        "implementation",
        "precision",
        "dtype",
        "autocast",
        "warmup",
        "steps",
        "repeats",
        "threads",
        "optimizer",
        "lr",
        "seed",
        "profile_steps",
        "torch",
        "torchvision",
        "python",
    ):
        require(host[0][key] == accelerator[0][key], f"Mismatched {key}")
    return host, accelerator


def bars(means, errors, title, unit):
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    means.plot.bar(ax=ax, yerr=errors, rot=0, capsize=4)
    ax.set(xlabel="Batch Size", ylabel=unit, title=title)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    return fig


def phase_plot(devices):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key, title in zip(
        axes, PHASES, ("Forward + Loss", "Backward", "Adam Update")
    ):
        means = pd.DataFrame({name: data[key] for name, data in devices.items()})
        errors = pd.DataFrame(
            {name: data["sd_" + key] for name, data in devices.items()}
        )
        means.plot.bar(ax=ax, yerr=errors, capsize=3, rot=0)
        ax.set(title=title, xlabel="Batch Size", ylabel="Time per Step (ms)")
    return fig


def operator_plot(cpu, gpu):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for column, (folder, name, metric) in enumerate(
        ((cpu, "CPU", "self_cpu_us"), (gpu, "GPU", "self_device_us"))
    ):
        for ax, batch in zip(axes[:, column], BATCHES):
            data = table(folder, f"operators_{batch}.csv")
            aten = data[data.op.str.startswith("aten::")]
            values = aten.groupby("op")[metric].sum().nlargest(8).sort_values() / 1000
            require(values.sum() > 0, "No ATen self times")
            values.plot.barh(ax=ax, color=f"C{column}")
            ax.set(
                title=f"{name} · Batch Size {batch}",
                xlabel="Accumulated Self Time (ms)",
                ylabel="",
            )
    return fig


def timeline_plot(gpu):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), layout="constrained")
    for ax, batch in zip(axes, BATCHES):
        events = trace_events(gpu, batch)
        rows = {"CPU phases": [], "CPU launches": [], "CPU synchronization": []}
        for event in events:
            name = event["name"]
            if event["cat"] == "user_annotation" and name in (
                "Forward + loss",
                "Backward",
                "Adam",
            ):
                lane = "CPU phases"
            elif "launch" in name.lower() and event["cat"] != "kernel":
                lane = "CPU launches"
            elif "synchronize" in name.lower():
                lane = "CPU synchronization"
            elif event["cat"] in ("kernel", "gpu_memcpy", "gpu_memset"):
                lane = f"GPU stream {event.get('args', {}).get('stream', event['tid'])}"
            else:
                continue
            rows.setdefault(lane, []).append((event["ts"], event["dur"]))
        origin = min(start for spans in rows.values() for start, _ in spans)
        for index, spans in enumerate(rows.values()):
            ax.broken_barh(
                [
                    ((start - origin) / 1000, duration / 1000)
                    for start, duration in spans
                ],
                (index - 0.35, 0.7),
                facecolors=f"C{index % 10}",
            )
        ax.set_yticks(range(len(rows)), list(rows))
        ax.invert_yaxis()
        ax.set(
            title=f"CPU and CUDA Trace · Batch Size {batch}",
            xlabel="Time From First Displayed Event (ms)",
        )
    return fig


def runtime_summary(gpu):
    rows = []
    for batch in BATCHES:
        events = trace_events(gpu, batch)
        for label, category, keyword in (
            ("Host launch", "cuda_runtime", "launch"),
            ("Host synchronization", "cuda_runtime", "synchronize"),
            ("GPU kernel", "kernel", ""),
        ):
            durations = [
                event["dur"]
                for event in events
                if event["cat"] == category and keyword in event["name"].lower()
            ]
            require(durations, f"Missing {label} events for batch size {batch}")
            rows.append(
                {
                    "Batch size": batch,
                    "Event": label,
                    "Count": len(durations),
                    "Mean (µs)": sum(durations) / len(durations),
                    "Accumulated (ms)": sum(durations) / 1000,
                }
            )
    return pd.DataFrame(rows)
