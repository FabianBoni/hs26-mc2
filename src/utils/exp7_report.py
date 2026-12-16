import re

import graphviz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.experiments.exp7 import observe
from src.utils.exp5_report import merge_intervals
from src.utils.reporting import read_json as read

COLORS = {
    "manual": "#246699",
    "auto": "#008071",
    "math": "#c37212",
    "efficient": "#754597",
    "E6 eager": "#689fb7",
    "E6 compiled": "#aa3d50",
}
SCOPES = ["forward", "backward", "combined", "training"]


def load_results(run, out):
    if not (run / "DONE").exists():
        raise ValueError("Incomplete job")
    env = read(run / "environment_measure.json")
    for stage in ("validate", "profile"):
        assert read(run / f"environment_{stage}.json") == env
    # Preserve the precision of the recorded strings when joining the two batches.
    for name in ("compatibility", "correctness"):
        rows = pd.concat(
            [
                pd.read_csv(run / f"{name}_{b}.csv", dtype=str, keep_default_na=False)
                for b in (4, 4096)
            ],
            ignore_index=True,
        )
        pd.testing.assert_frame_equal(
            rows, pd.read_csv(run / f"{name}.csv", dtype=str, keep_default_na=False)
        )
        rows.to_csv(out / f"{name}.csv", index=False, lineterminator="\r\n")
    compat = pd.read_csv(out / "compatibility.csv", keep_default_na=False)
    checks = pd.read_csv(out / "correctness.csv")
    assert checks.finite.all() and checks.passed.all()
    names = read(run / "selected.json")
    raw = pd.concat(
        [pd.read_csv(run / f"windows_{b}.csv") for b in [4, 4096]], ignore_index=True
    )
    raw = raw.merge(
        compat[["batch", "requested", "observed"]],
        on=["batch", "requested"],
        validate="many_to_one",
    )
    assert len(raw) == len(names) * 2 * 5 * 4
    assert raw.images.eq(raw.batch * raw.steps).all() and raw.warmup.eq(15).all()
    assert raw.reserved_mib.ge(raw.allocated_mib).all()
    np.testing.assert_allclose(raw.time_ms, raw.elapsed_s * 1000 / raw.steps)
    np.testing.assert_allclose(raw.images_s, raw.images / raw.elapsed_s)
    for scope in ("attention", "training"):
        raw[raw.scope.eq("training") == (scope == "training")].to_csv(
            out / f"{scope}_measurements.csv", index=False
        )
    grouped = raw.groupby(["batch", "requested", "observed", "scope"], sort=False)
    rows = []
    for (batch, name, observed, scope), w in grouped:
        assert sorted(w.rep) == [1, 2, 3, 4, 5]
        rows.append(
            {
                "batch": batch,
                "requested": name,
                "observed": observed,
                "scope": scope,
                "tokens": 64,
                "heads": 2,
                "head_dim": 8,
                "windows": len(w),
                "iterations": w.steps.sum(),
                "elapsed_s": w.elapsed_s.sum(),
                "time_ms": 1000 * w.elapsed_s.sum() / w.steps.sum(),
                "sd_ms": w.time_ms.std(),
                "images_s": w.images.sum() / w.elapsed_s.sum(),
                "sd_images_s": w.images_s.std(),
                "allocated_mib": w.allocated_mib.max(),
                "reserved_mib": w.reserved_mib.max(),
            }
        )
    metrics = pd.DataFrame(rows)
    base = metrics[metrics.requested == "manual"].set_index(["batch", "scope"])
    ref = base.loc[list(zip(metrics.batch, metrics.scope))].reset_index()
    metrics["speedup"] = ref.time_ms / metrics.time_ms
    metrics["time_reduction_pct"] = 100 * (1 - metrics.time_ms / ref.time_ms)
    metrics["memory_reduction_pct"] = 100 * (
        1 - metrics.allocated_mib / ref.allocated_mib
    )
    metrics.to_csv(out / "metrics.csv", index=False)
    return env, compat, checks, metrics


def union_ms(events):
    if not events:
        return 0.0
    # Subtracting the time origin preserves precision when adding short durations.
    origin = min(e["ts"] for e in events)
    relative = [{"ts": e["ts"] - origin, "dur": e["dur"]} for e in events]
    return np.diff(merge_intervals(relative), axis=1).sum() / 1000


def is_manual_kernel(op, shape, batch):
    if op == "aten::bmm":
        return True
    if shape == [batch, 2, 64, 64]:
        return op in {
            "aten::div",
            "aten::mul",
            "aten::_softmax",
            "aten::_softmax_backward_data",
            "aten::copy_",
        }
    return op == "aten::copy_" and shape in ([batch, 2, 64, 8], [batch, 2, 8, 64])


def trace_stats(path, target, batch, requested, observed, scope, axis):
    events = read(path / f"{scope}.json")["traceEvents"]
    ops = {
        e["args"]["External id"]: e
        for e in events
        if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})
    }
    keys = {op["name"] for op in ops.values()}
    actual = observe(keys, requested)
    assert actual == observed, (path, actual, observed)
    phases = [e for e in events if e.get("cat") == "user_annotation" and "dur" in e]
    forward = [e for e in phases if e["name"] in ("forward", "attention_forward")]
    backward = [e for e in phases if e["name"] in ("backward", "attention_backward")]
    steps = 3 if scope == "trace" else 1
    assert len(forward) == len(backward) == steps
    device = [
        e for e in events if e.get("cat") in ("kernel", "gpu_memset", "gpu_memcpy")
    ]
    kernels = [e for e in device if e["cat"] == "kernel"]
    launches = [
        e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver")
        and "launchkernel" in e["name"].lower()
    ]
    assert kernels and launches
    start = min(e["ts"] for e in phases)
    records = []
    attention = []
    for e in device:
        op = ops.get(e["args"].get("External id"), {})
        name = op.get("name", "")
        dims = op.get("args", {}).get("Input Dims", [])
        hit = requested == "manual" and is_manual_kernel(
            name, dims[0] if dims else [], batch
        )
        if hit:
            attention.append(e)
        records.append(
            {
                "start_us": e["ts"] - start,
                "duration_us": e["dur"],
                "stream": e["tid"],
                "category": e["cat"],
                "name": e["name"],
                "operator": name,
                "shapes": str(dims),
                "manual_region": hit,
            }
        )
    pd.DataFrame(records).to_csv(target / f"{scope}_device.csv", index=False)
    pd.DataFrame(
        [
            {
                "operation": op["name"],
                "input_shapes": str(op["args"].get("Input Dims", [])),
                "host_us": op["dur"],
            }
            for op in ops.values()
            if "dur" in op
        ]
    ).groupby(["operation", "input_shapes"]).host_us.agg(["count", "sum"]).to_csv(
        target / f"{scope}_ops.csv"
    )
    if axis is not None:
        lane_events = [kernels, launches, backward, forward]
        for i, group in enumerate(lane_events):
            color = COLORS[requested] if i == 0 else "#42516b"
            axis.broken_barh(
                [(e["ts"] - start, e["dur"]) for e in group],
                (i - 0.31, 0.62),
                facecolors=color,
                edgecolors=color,
                linewidths=0.25,
            )
        axis.set_yticks(
            range(4), ["GPU kernels", "CPU launches", "CPU backward", "CPU forward"]
        )
        axis.set_xlim(left=0)
        axis.set_xlabel("Time from annotation start (µs)")
        axis.set_title(
            f"Batch {batch}   ·   {requested} → {actual}",
            color=COLORS[requested],
            loc="left",
            weight="bold",
        )
        axis.grid(axis="x", alpha=0.2)
    n_forward = sum(
        any(f["ts"] <= e["ts"] < f["ts"] + f["dur"] for f in forward) for e in launches
    )
    n_backward = sum(
        any(f["ts"] <= e["ts"] < f["ts"] + f["dur"] for f in backward) for e in launches
    )
    return {
        "batch": batch,
        "requested": requested,
        "observed": actual,
        "scope": "training" if scope == "trace" else "combined",
        "calls": steps,
        "launches": len(launches),
        "launches_per_call": len(launches) / steps,
        "forward_launches_per_call": n_forward / steps,
        "backward_launches_per_call": n_backward / steps,
        "kernels": len(kernels),
        "kernel_union_ms": union_ms(kernels),
        "median_kernel_us": np.median([e["dur"] for e in kernels]),
        "device_union_ms": union_ms(device),
        "manual_region_ms": union_ms(attention) / steps
        if requested == "manual"
        else None,
    }


def inspect_profiles(run, metrics, plots):
    rows = []
    names = read(run / "selected.json")
    fig, axes = plt.subplots(
        len(names), 2, figsize=(13, len(names) * 2.4), layout="constrained"
    )
    training, panels = plt.subplots(
        len(names), 2, figsize=(13, len(names) * 2.4), layout="constrained"
    )
    for i, name in enumerate(names):
        for j, batch in enumerate((4, 4096)):
            observed = metrics[
                (metrics.batch == batch) & (metrics.requested == name)
            ].observed.iloc[0]
            path = run / f"{name}_{batch}"
            target = plots.parent / path.name
            target.mkdir(exist_ok=True)
            for scope in ("attention", "trace"):
                panel = axes[i, j] if scope == "attention" else panels[i, j]
                rows.append(
                    trace_stats(path, target, batch, name, observed, scope, panel)
                )
    fig.suptitle(
        "Native attention traces   ·   One forward and backward per panel",
        weight="bold",
    )
    save(fig, plots, "timelines")
    training.suptitle(
        "Full-step traces   ·   Three training steps per panel", weight="bold"
    )
    save(training, plots, "training_timelines")
    stats = pd.DataFrame(rows)
    stats.to_csv(plots.parent / "trace_summary.csv", index=False, na_rep="N/A")
    return stats


def summarize(metrics, profiles, out):
    index = ["batch", "requested", "observed"]
    result = metrics.pivot(index=index, columns="scope", values="time_ms")[
        SCOPES
    ].add_suffix("_ms")
    for scope in ("combined", "training"):
        data = metrics.query("scope==@scope").set_index(index)
        result[scope + "_speedup"] = data.speedup
        result[scope + "_mib"] = data.allocated_mib
        result[scope + "_launches"] = (
            profiles.query("scope==@scope").set_index(index).launches_per_call
        )
    result["images_s"] = data.images_s
    result = result.reindex(data.index).reset_index()
    baseline = profiles.query("scope=='training' and requested=='manual'").set_index(
        "batch"
    )
    times = result[result.requested == "manual"].set_index("batch").training_ms
    result["p"] = result.batch.map(baseline.manual_region_ms / times)
    assert result.p.between(0, 1, inclusive="neither").all()
    result["estimated_speedup"] = 1 / (
        1 - result.p + result.p / result.combined_speedup
    )
    result["limit"] = 1 / (1 - result.p)
    result.to_csv(out / "summary.csv", index=False)
    return result


def compare_previous(run, prev, prev_summary, metrics, out):
    def hashes(path):
        return {
            s[66:]: s[:64]
            for s in (path / "provenance.txt").read_text().splitlines()
            if re.match(r"^[0-9a-f]{64}  ", s)
        }

    a, b = hashes(run), hashes(prev)
    for file in (
        "src/utils/smallvit.py",
        "src/utils/benchmarking.py",
        "src/experiments/exp5.py",
        "data/inputs.pt",
        "data/places.pt",
    ):
        assert a[file] == b[file]
    env = read(run / "environment_measure.json")
    old = pd.read_csv(prev_summary)
    old_rows = []
    for r in old.itertuples():
        benchmark = prev / f"bench_{r.mode}_{r.batch}"
        info = read(benchmark / "environment.json")
        windows = pd.read_csv(benchmark / "measurements.csv")
        np.testing.assert_allclose(
            [r.step_ms, r.images_s, r.sd_ms, r.sd_images_s],
            [
                1000 * windows.elapsed_s.sum() / windows.steps.sum(),
                windows.images.sum() / windows.elapsed_s.sum(),
                windows.step_ms.std(),
                windows.images_s.std(),
            ],
            rtol=1e-10,
        )
        for key in (
            "gpu",
            "cpu",
            "torch",
            "cuda",
            "python",
            "lr",
            "seed",
            "precision",
            "threads",
        ):
            assert env[key] == info[key]
        assert (
            info["dtype"] == "torch.float32"
            and info["optimizer"] == "Adam"
            and info["loss"] == "cross_entropy"
        )
        assert (
            r.warmup == 15
            and r.windows == 5
            and r.steps == read(run / "configuration.json")["steps"][str(r.batch)] * 5
        )
        old_rows.append(
            {
                "batch": r.batch,
                "requested": "E6 " + r.mode,
                "time_ms": r.step_ms,
                "sd_ms": r.sd_ms,
                "images_s": r.images_s,
                "sd_images_s": r.sd_images_s,
            }
        )
    previous = pd.DataFrame(old_rows)
    table = pd.concat(
        [previous, metrics.query("scope=='training'")[previous.columns]],
        ignore_index=True,
    )
    table.to_csv(out / "experiment6_comparison.csv", index=False)
    return table


def save(fig, plots, name):
    fig.savefig(plots / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_graph(run, plots, name):
    nodes = read(run / f"{name}_4" / "graph.json")
    g = graphviz.Digraph(
        graph_attr={
            "dpi": "110",
            "ranksep": ".19",
            "nodesep": ".2",
            "label": f"Batch 4   ·   {name}   ·   autograd dependencies",
            "labelloc": "t",
            "fontname": "DejaVu Sans",
        },
        node_attr={
            "fontname": "DejaVu Sans",
            "fontsize": "10",
            "style": "rounded,filled",
            "shape": "box",
            "color": COLORS[name],
        },
        edge_attr={"color": "#657084", "arrowsize": ".6"},
    )
    for n in nodes:
        shape = " / ".join(" × ".join(map(str, s)) for s in n["shapes"])
        label = n["op"] + "\n" + shape
        highlight = (
            n["id"] == 0 or len(n["op"]) == 1 or "Softmax" in label or "Bmm" in label
        )
        g.node(
            str(n["id"]),
            label,
            fillcolor=COLORS[name] if highlight else "#f6f7fa",
            fontcolor="white" if highlight else "#203048",
        )
        for parent in n["parents"]:
            g.edge(str(parent), str(n["id"]))
    for fmt in ("svg", "png"):
        (plots / f"graph_{name}.{fmt}").write_bytes(g.pipe(format=fmt))


def compatibility_plot(compat, plots):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), layout="constrained")
    for ax, (batch, rows) in zip(axes, compat.groupby("batch")):
        ax.set_title(f"Batch {batch}", loc="left", weight="bold")
        ax.set_xticks(range(4), ["Forward", "Backward", "Validation", "Observed"])
        ax.set_yticks(range(len(rows)), rows.requested)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(-0.5, 3.5)
        ax.spines[:].set_visible(False)
        for i, row in enumerate(rows.itertuples()):
            ok = row.status == "supported"
            values = (
                ["Pass", "Pass", "Pass", row.observed]
                if ok
                else ["Blocked", "N/A", "N/A", "—"]
            )
            for j, v in enumerate(values):
                color = (
                    COLORS[row.requested]
                    if ok
                    else ("#943838" if j == 0 else "#edf0f4")
                )
                ax.add_patch(
                    plt.Rectangle((j - 0.49, i - 0.48), 0.98, 0.96, facecolor=color)
                )
                ax.text(
                    j,
                    i,
                    v,
                    ha="center",
                    va="center",
                    color="white" if ok or j == 0 else "#515967",
                    fontsize=10,
                )
    fig.suptitle("FP32 compatibility   ·   Requested backend by row", weight="bold")
    save(fig, plots, "compatibility")


def bars(data, fields, title, label, plots, file, errors=None, reference=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7), layout="constrained")
    for ax, (batch, table) in zip(axes, data.groupby("batch")):
        y = np.arange(len(table))
        ax.set_yticks(y, table.requested)
        colors = [COLORS[n] for n in table.requested]
        for i, field in enumerate(fields):
            values = table[field].to_numpy()
            sd = table[errors].to_numpy() if errors else None
            pos = y if len(fields) == 1 else y + (i - 0.5) * 0.35
            ax.barh(
                pos,
                values,
                height=0.57 if len(fields) == 1 else 0.32,
                color=colors,
                alpha=1 if i == 0 else 0.53,
                xerr=sd,
                capsize=3,
            )
            for j, value in enumerate(values):
                offset = sd[j] if sd is not None else 0
                text = f"{value:,.3f}" if value < 100 else f"{value:,.1f}"
                if file == "launches":
                    text = f"{value:,.0f}"
                ax.annotate(
                    text,
                    (value + offset, pos[j]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
        if reference:
            ax.axvline(1, color="#243348", ls="--", lw=1.1)
        ax.margins(x=0.31)
        ax.invert_yaxis()
        ax.set_title(f"Batch {batch}", loc="left")
        ax.set_xlabel(label)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
    if len(fields) > 1:
        fig.legend(
            handles=[
                Patch(color="#475066", alpha=a, label=t)
                for a, t in zip([1, 0.53], fields.values())
            ],
            ncols=2,
            loc="outside lower center",
            frameon=False,
        )
    fig.suptitle(title + ("   ·   ± 1 window SD" if errors else ""), weight="bold")
    save(fig, plots, file)


def plot_results(run, plots, compat, metrics, summary, prev):
    compatibility_plot(compat, plots)
    for name in read(run / "selected.json"):
        render_graph(run, plots, name)
    for scope in SCOPES:
        cut = metrics[metrics.scope == scope]
        title = {
            "forward": "Attention forward",
            "backward": "Attention backward",
            "combined": "Attention forward and backward",
            "training": "Complete training step",
        }[scope]
        bars(
            cut, {"time_ms": title}, title, "Time per call (ms)", plots, scope, "sd_ms"
        )
    bars(
        cut,
        {"images_s": "Throughput"},
        "Training throughput",
        "Images per second",
        plots,
        "throughput",
        "sd_images_s",
    )
    bars(
        summary,
        {"combined_speedup": "Attention", "training_speedup": "Training step"},
        "Speedup relative to manual attention",
        "Speedup (×)",
        plots,
        "speedups",
        reference=True,
    )
    bars(
        summary,
        {"combined_mib": "Attention", "training_mib": "Training step"},
        "Peak GPU allocation",
        "Peak allocated memory (MiB)",
        plots,
        "memory",
    )
    bars(
        summary,
        {"combined_launches": "Attention", "training_launches": "Training step"},
        "CUDA kernel launch calls",
        "Launches per forward + backward or training step",
        plots,
        "launches",
    )
    bars(
        prev,
        {"time_ms": "Training step"},
        "Experiments 6 and 7   ·   Steady-state training",
        "Time per step (ms)",
        plots,
        "previous",
        "sd_ms",
    )
    bars(
        summary,
        {
            "estimated_speedup": "Amdahl estimate",
            "training_speedup": "Measured training step",
        },
        "Overall speedup relative to manual attention",
        "Speedup (×)",
        plots,
        "amdahl",
        reference=True,
    )
