import json
import math
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.exp5_report import merge_intervals
from src.utils.reporting import read_bytes
from src.utils.reporting import read_json as read

MODES = ("eager", "compiled")
COLORS = {"eager": "#236693", "compiled": "#b95722"}
HORIZONS = (10, 100, 1000, 10000, 100000)


def crossing(extra_ms, saving_ms):
    if saving_ms <= 0:
        return np.nan, np.nan, np.nan
    exact = max(0, extra_ms / saving_ms)
    return exact, math.ceil(exact), max(1, math.floor(exact) + 1)


def compare(summary):
    comparisons = []
    estimates = []
    for batch, group in summary.groupby(level="batch"):
        eager, compiled = [group.loc[(batch, mode)] for mode in MODES]
        saved = eager.step_ms - compiled.step_ms
        extra = compiled.overhead_ms - eager.overhead_ms
        exact, recovered, faster = crossing(extra, saved)
        comparisons.append(
            {
                "batch": batch,
                "speedup": eager.step_ms / compiled.step_ms,
                "time_reduction_pct": 100 * saved / eager.step_ms,
                "throughput_improvement_pct": 100
                * (compiled.images_s - eager.images_s)
                / eager.images_s,
                "eager_overhead_ms": eager.overhead_ms,
                "compiled_overhead_ms": compiled.overhead_ms,
                "additional_cost_ms": extra,
                "saved_ms": saved,
                "equal_at": exact,
                "break_even_steps": recovered,
                "first_faster_step": faster,
            }
        )
        for steps in HORIZONS:
            estimates.append(
                {
                    "batch": batch,
                    "steps": steps,
                    **{
                        mode + "_s": (row.overhead_ms + steps * row.step_ms) / 1000
                        for mode, row in zip(MODES, (eager, compiled))
                    },
                }
            )
    return pd.DataFrame(comparisons).set_index("batch"), pd.DataFrame(estimates)


def measurements(run, out):
    if not (run / "DONE").exists():
        raise ValueError("Incomplete Slurm job")
    batches = [int(x) for x in (run / "batches.txt").read_text().split()]
    correct = []
    rows = []
    windows = []
    startup = []
    hardware = []
    for batch in batches:
        validation = run / f"validate_compiled_{batch}"
        checks = pd.read_csv(validation / "correctness.csv")
        assert checks.passed.all() and checks.finite.all()
        correct.append(checks)
        for mode in MODES:
            d = run / f"bench_{mode}_{batch}"
            env = read(d / "environment.json")
            hardware.append(env)
            assert (d / "DONE").exists()
            w = pd.read_csv(d / "measurements.csv")
            assert w.rep.tolist() == list(range(1, env["windows"] + 1))
            assert w.batch.eq(batch).all() and w["mode"].eq(mode).all()
            assert w.images.eq(batch * w.steps).all()
            assert (
                w.graphs_before.eq(w.graphs_after).all()
                and w.kernels_before.eq(w.kernels_after).all()
            )
            assert not read(d / "post_startup_compilations.json")
            np.testing.assert_allclose(w.step_ms, 1000 * w.elapsed_s / w.steps)
            np.testing.assert_allclose(w.images_s, w.images / w.elapsed_s)
            windows.append(w)
            cold = read(d / "startup.json")
            warm = pd.read_csv(d / "warmup.csv")
            assert len(warm) + 1 == env["warmup"]
            np.testing.assert_allclose(
                cold["startup_s"],
                cold["wrapper_s"] + cold["first_step_s"] + warm.elapsed_s.sum(),
            )
            startup.append({"batch": batch, "mode": mode, **cold})
            step = 1000 * w.elapsed_s.sum() / w.steps.sum()
            rows.append(
                {
                    "batch": batch,
                    "mode": mode,
                    "windows": len(w),
                    "warmup": env["warmup"],
                    "steps": w.steps.sum(),
                    "images": w.images.sum(),
                    "elapsed_s": w.elapsed_s.sum(),
                    "step_ms": step,
                    "median_ms": w.step_ms.median(),
                    "sd_ms": w.step_ms.std(),
                    "images_s": w.images.sum() / w.elapsed_s.sum(),
                    "sd_images_s": w.images_s.std(),
                    "allocated_mib": w.peak_allocated_mib.max(),
                    "reserved_mib": w.peak_reserved_mib.max(),
                    "startup_ms": 1000 * cold["startup_s"],
                    "overhead_ms": 1000 * cold["startup_s"] - env["warmup"] * step,
                }
            )
    assert len({e["uuid"] for e in hardware}) == 1
    summary = pd.DataFrame(rows).set_index(["batch", "mode"])
    cost, estimates = compare(summary)
    raw = pd.concat(windows, ignore_index=True)
    checks = pd.concat(correct, ignore_index=True)
    cold = pd.DataFrame(startup)
    for name, table in (
        ("measurements", raw),
        ("correctness", checks),
        ("startup", cold),
        ("estimates", estimates),
    ):
        table.to_csv(out / f"{name}.csv", index=False)
    cost.to_csv(out / "compilation_cost.csv", na_rep="no finite crossing")
    return summary, cost, estimates, raw, checks, cold


def intervals(events, start):
    return [((e["ts"] - start) / 1000, e["dur"] / 1000) for e in events]


def trace_data(source, target, batch, mode, ax):
    events = read(source / "trace.json")["traceEvents"]
    (span,) = [
        e
        for e in events
        if e.get("cat") == "user_annotation" and e["name"] == "training_window"
    ]
    start = span["ts"]
    events = [
        e for e in events if "dur" in e and start <= e["ts"] < start + span["dur"]
    ]
    phases = {
        key: [
            e for e in events if e.get("cat") == "user_annotation" and e["name"] == key
        ]
        for key in ("reset_gradients", "forward", "loss", "backward", "update")
    }
    steps = len(phases["forward"])
    assert steps == 3 and all(len(v) == steps for v in phases.values())
    kernels = [e for e in events if e.get("cat") == "kernel"]
    copies = [e for e in events if e.get("cat") in ("gpu_memset", "gpu_memcpy")]
    launches = [
        e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver")
        and "launchkernel" in e["name"].lower()
    ]
    regions = [e for e in events if "Torch-Compiled Region" in e["name"]]
    assert kernels and launches
    kernel_table = pd.DataFrame(
        [
            {
                "name": e["name"],
                "stream": e["tid"],
                "start_us": e["ts"] - start,
                "duration_us": e["dur"],
            }
            for e in kernels
        ]
    )
    kernel_table.to_csv(target / "kernels.csv", index=False)
    kernel_table.groupby("name").duration_us.agg(
        ["count", "mean", "median", "sum"]
    ).sort_values("sum", ascending=False).to_csv(target / "kernel_groups.csv")
    activity = merge_intervals(kernels + copies)
    gaps = activity[1:, 0] - activity[:-1, 1]
    pd.DataFrame({"start_us": activity[:-1, 1] - start, "gap_us": gaps}).to_csv(
        target / "gaps.csv", index=False
    )
    pd.DataFrame(
        {"start_us": activity[:, 0] - start, "end_us": activity[:, 1] - start}
    ).to_csv(target / "activity.csv", index=False)
    stats = {
        "batch": batch,
        "mode": mode,
        "profile_steps": steps,
        "launches": len(launches),
        "launches_per_step": len(launches) / steps,
        "kernels": len(kernels),
        "kernel_union_ms": np.diff(merge_intervals(kernels), axis=1).sum() / 1000,
        "median_kernel_us": kernel_table.duration_us.median(),
        "cpu_launch_union_ms": np.diff(merge_intervals(launches), axis=1).sum() / 1000,
        "activity_ms": np.diff(activity, axis=1).sum() / 1000,
        "gaps": len(gaps),
        "gap_ms": gaps.sum() / 1000,
        "regions": len(regions),
        "memory_events": len(copies),
        **{
            name + "_host_ms": sum(e["dur"] for e in group) / 1000
            for name, group in phases.items()
        },
    }
    np.testing.assert_allclose(
        stats["activity_ms"] + stats["gap_ms"],
        (activity[-1, 1] - activity[0, 0]) / 1000,
    )
    lanes = [
        kernels,
        copies,
        launches,
        regions,
        phases["update"],
        phases["backward"],
        phases["loss"],
        phases["forward"],
    ]
    for i, lane in enumerate(lanes):
        color = COLORS[mode] if i < 2 else "#465168"
        ax.broken_barh(
            intervals(lane, start),
            (i - 0.32, 0.64),
            facecolors=color,
            edgecolors=color,
            linewidths=0.18,
        )
    ax.set_yticks(
        range(len(lanes)),
        [
            "GPU kernels",
            "Copies / sets",
            "CPU launches",
            "Compiled regions",
            "CPU Adam",
            "CPU backward",
            "CPU loss",
            "CPU forward",
        ],
    )
    ax.set_xlim(0, span["dur"] / 1000)
    ax.set_xlabel("Time from annotation start (ms)")
    ax.set_title(
        f"{mode.title()}   ·   Batch {batch}",
        weight="bold",
        loc="left",
        color=COLORS[mode],
    )
    ax.grid(axis="x", alpha=0.2)
    return stats, {e["name"] for e in events if e.get("cat") == "cpu_op"}


def save(fig, plots, name):
    fig.savefig(plots / f"{name}.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def profiles(run, summary, plots):
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), layout="constrained")
    ops, panels = plt.subplots(2, 2, figsize=(12, 6.8), layout="constrained")
    stats = []
    evidence = []
    for (batch, mode), axis, panel in zip(summary.index, axes, panels.flat):
        source = run / f"profile_{mode}_{batch}"
        target = plots.parent / source.name
        target.mkdir(exist_ok=True)
        metrics, operator_names = trace_data(source, target, batch, mode, axis)
        stats.append(metrics)
        native = pd.read_csv(source / "operators.csv")
        grouped = (
            native[(native.self_cpu_us > 0) & native.operation.isin(operator_names)]
            .groupby("operation")[["calls", "self_cpu_us", "self_device_us"]]
            .sum()
        )
        grouped.sort_values("self_device_us", ascending=False).to_csv(
            target / "operator_totals.csv"
        )
        top = (
            grouped.query("self_device_us > 0").nlargest(6, "self_device_us").iloc[::-1]
        )
        labels = [
            name if len(name) <= 34 else name[:24] + "…" + name[-8:]
            for name in top.index
        ]
        panel.barh(range(len(top)), top.self_device_us / 1000, color=COLORS[mode])
        panel.set_yticks(range(len(top)), labels, fontsize=8)
        panel.set_title(
            f"{mode.title()}   ·   Batch {batch}", loc="left", weight="bold"
        )
        panel.set_xlabel("Self CUDA time over three steps (ms)")
        comp = read(source / "compiler.json")
        log = read_bytes(source / "diagnostics.log").decode(errors="replace")
        if mode == "compiled":
            rounds = re.findall(r"completed fusion round [^\n]+", log)
            generated = sorted(set(re.findall(r"def (triton_\w+)\(", log)))
            names = set(pd.read_csv(target / "kernels.csv").name)
            save_evidence = {
                "fusion_rounds": rounds,
                "generated": generated,
                "observed": sorted(names.intersection(generated)),
            }
            (target / "fusion.json").write_text(json.dumps(save_evidence, indent=2))
        events = [
            line
            for line in log.splitlines()
            if "__recompiles" in line or "__graph_breaks" in line
        ]
        (target / "breaks_and_recompiles.txt").write_text(
            "\n".join(events) or "No matching diagnostic entries.\n"
        )
        evidence.append(
            {
                "batch": batch,
                "mode": mode,
                **{
                    k: comp[k]
                    for k in (
                        "unique_graphs",
                        "graph_breaks",
                        "generated_kernels",
                        "pre_fusion_nodes",
                    )
                },
                "recompile_log_lines": sum("__recompiles" in line for line in events),
                "post_startup_compilations": len(
                    read(
                        run / f"bench_{mode}_{batch}" / "post_startup_compilations.json"
                    )
                ),
            }
        )
    save(fig, plots, "timelines")
    save(ops, plots, "operators")
    trace = pd.DataFrame(stats).set_index(["batch", "mode"])
    diagnostics = pd.DataFrame(evidence).set_index(["batch", "mode"])
    trace.to_csv(plots.parent / "trace_summary.csv")
    diagnostics.to_csv(plots.parent / "diagnostics.csv")
    return trace, diagnostics


def pair_plot(data, field, title, unit, plots, error=None):
    batches = data.index.unique("batch")
    fig, axes = plt.subplots(1, len(batches), figsize=(9, 3.4), layout="constrained")
    for batch, ax in zip(batches, axes):
        subset = data.loc[batch].loc[list(MODES)]
        values = subset[field]
        sd = subset[error] if error else None
        bars = ax.bar(
            ["Eager", "Compiled"],
            values,
            width=0.56,
            color=list(COLORS.values()),
            yerr=sd,
            capsize=5,
        )
        ax.bar_label(bars, fmt=lambda x: f"{x:,.3f}", padding=4)
        ax.set_title(f"Batch {batch}", loc="left")
        ax.set_ylabel(unit)
        ax.margins(y=0.23)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title + ("   ·   ± 1 window SD" if error else ""), weight="bold")
    save(fig, plots, field)


def comparison_plots(summary, cost, plots):
    for key, title, unit, sd in [
        ("step_ms", "Training step time", "Time per step (ms)", "sd_ms"),
        ("images_s", "Training throughput", "Images per second", "sd_images_s"),
        ("allocated_mib", "Peak allocated GPU memory", "Peak allocation (MiB)", None),
        (
            "overhead_ms",
            "Estimated startup overhead",
            "Excess above 15 steady steps (ms)",
            None,
        ),
        (
            "launches_per_step",
            "CPU kernel launch calls",
            "Launch calls per training step",
            None,
        ),
    ]:
        pair_plot(summary, key, title, unit, plots, sd)
    for key, title, unit, reference in [
        ("speedup", "Compiled speedup", "Eager time / compiled time (×)", 1),
        (
            "time_reduction_pct",
            "Relative step time reduction",
            "Reduction from eager (%)",
            0,
        ),
    ]:
        fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
        bars = ax.bar(
            [f"Batch {b}" for b in cost.index],
            cost[key],
            color=COLORS["compiled"],
            width=0.46,
        )
        ax.bar_label(bars, fmt="%.3f", padding=6)
        ax.axhline(
            reference, color=COLORS["eager"], ls="--", lw=1.5, label="Eager reference"
        )
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylabel(unit)
        ax.margins(y=0.34)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.04), frameon=False)
        save(fig, plots, key)
    fig, axes = plt.subplots(
        2,
        len(cost),
        sharex="col",
        height_ratios=[3, 1.3],
        figsize=(11, 6.1),
        layout="constrained",
    )
    for (batch, row), ax, delta in zip(cost.iterrows(), axes[0], axes[1]):
        cross = row.equal_at
        steps = np.linspace(
            0, max(20, 2 * cross) if np.isfinite(cross) else 100000, 400
        )
        for mode in MODES:
            entry = summary.loc[(batch, mode)]
            ax.plot(
                steps,
                (entry.overhead_ms + steps * entry.step_ms) / 1000,
                color=COLORS[mode],
                label=mode.title(),
                lw=2,
            )
        if np.isfinite(cross):
            y = (entry.overhead_ms + cross * entry.step_ms) / 1000
            ax.scatter([cross], [y], color="#152032", zorder=4)
            ax.axvline(cross, color="#485468", ls=":", alpha=0.7)
            ax.annotate(
                f"{cross:,.2f} steps",
                (cross, y),
                xytext=(-14, 28),
                textcoords="offset points",
                ha="right",
                arrowprops={"arrowstyle": "->"},
            )
        else:
            ax.text(0.05, 0.86, "No finite recovery", transform=ax.transAxes)
        ax.set_title(f"Batch {batch}", loc="left", weight="bold")
        delta.plot(
            steps,
            (row.additional_cost_ms - steps * row.saved_ms) / 1000,
            color="#394959",
            lw=2,
        )
        delta.axhline(0, color="#707780", ls="--", lw=1)
        if np.isfinite(cross):
            delta.scatter([cross], [0], color="#152032", zorder=4)
            delta.axvline(cross, color="#485468", ls=":", alpha=0.7)
        delta.grid(alpha=0.18)
        delta.set_ylabel("Compiled − eager (s)")
        delta.set_xlabel("Training steps")
        delta.ticklabel_format(axis="x", style="plain")
        ax.set_ylabel("Estimated cumulative time (s)")
        ax.grid(alpha=0.18)
        ax.legend(loc="lower right")
    fig.suptitle("Estimated training time including startup", weight="bold")
    save(fig, plots, "break_even")
