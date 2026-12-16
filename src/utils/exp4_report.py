import json

import graphviz
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import ScalarFormatter

from src.utils.reporting import read_json

MODES = ["baseline", "basic", "shapes_stacks", "torchlens"]
LABELS = ["Baseline", "Basic profiler", "Shapes + stacks", "TorchLens"]
COLORS = ["#236289", "#00836c", "#ce7800", "#8845a3"]


def bars(data, columns, title, target, errors=None, log=False):
    fig, axes = plt.subplots(
        1,
        len(columns),
        figsize=(5 * len(columns) + 2, 3.3),
        sharey=True,
        sharex=len(columns) > 1 and errors is None,
        layout="constrained",
        squeeze=False,
    )
    for ax, (column, unit) in zip(axes[0], columns.items()):
        values = data.loc[MODES, column]
        sd = data.loc[MODES, errors[column]] if errors and errors[column] else None
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe5ea")
        ax.spines[:].set_visible(False)
        if log:
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.scatter(values, LABELS, color=COLORS, s=65)
            ax.margins(x=0.24)
        else:
            ax.barh(LABELS, values, color=COLORS, height=0.57, xerr=sd, capsize=3)
            ax.margins(x=0.33)
        for i, value in enumerate(values):
            end = value if sd is None else value + sd.iloc[i]
            ax.annotate(
                f"{value:,.2f}",
                (end, i),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        ax.set_xlabel(unit)
    axes[0, 0].invert_yaxis()
    fig.suptitle(title, weight="bold")
    fig.savefig(target, dpi=155)
    plt.close(fig)


def render_graph(directory, target):
    target.mkdir(parents=True, exist_ok=True)
    layers = pd.read_csv(directory / "torchlens_layers.csv").fillna("")
    graph = graphviz.Digraph(
        graph_attr={"dpi": "110", "nodesep": ".25", "ranksep": ".18"},
        node_attr={
            "shape": "box",
            "style": "rounded,filled",
            "fontname": "DejaVu Sans",
            "fontsize": "11",
            "color": COLORS[-1],
        },
        edge_attr={"color": "#616679", "arrowsize": ".65"},
    )
    for layer in layers.itertuples():
        name = layer.module or layer.layer_label
        graph.node(
            layer.layer_label,
            f"{name}  {layer.shape}",
            fillcolor="#e7d5f0" if layer.module else "#f8f5fa",
        )
        for parent in json.loads(layer.parents):
            graph.edge(parent, layer.layer_label)
    for fmt in ("svg", "png"):
        (target / f"torchlens_graph.{fmt}").write_bytes(graph.pipe(format=fmt))


def timeline(directory, target):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), layout="constrained")
    for ax, mode, color in zip(
        axes, ("baseline", "torchlens"), (COLORS[0], COLORS[-1])
    ):
        events = read_json(directory / f"diagnostic_{mode}.json")["traceEvents"]
        (span,) = [
            e
            for e in events
            if e.get("cat") == "user_annotation" and e["name"] == "diagnostic_" + mode
        ]
        start = span["ts"]
        for i, category in enumerate(
            ("gpu_memcpy", "kernel", "cuda_runtime", "cpu_op", "user_annotation")
        ):
            intervals = [
                ((e["ts"] - start) / 1000, e["dur"] / 1000)
                for e in events
                if e.get("cat") == category
                and "dur" in e
                and start <= e["ts"] < start + span["dur"]
            ]
            if not intervals and category == "gpu_memcpy":
                continue
            if not intervals:
                raise ValueError(f"Missing {category} in {mode}")
            ax.broken_barh(
                intervals,
                (i - 0.31, 0.62),
                facecolors=color,
                edgecolors=color,
                linewidths=0.28,
            )
        ax.set_yticks(
            range(5),
            [
                "GPU copies",
                "CUDA kernels",
                "CUDA runtime",
                "CPU operators",
                "Capture span",
            ],
        )
        ax.set_xlim(0, span["dur"] / 1000)
        ax.set_xlabel("Time since annotation start (ms)")
        ax.set_title(
            f"{mode.capitalize() if mode == 'baseline' else 'TorchLens'}   ·   {span['dur'] / 1000:.3f} ms",
            loc="left",
            weight="bold",
            color=color,
        )
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(
        "GPU diagnostics   /   Three forwards per panel, independent time axes"
    )
    fig.savefig(target, dpi=160)
    plt.close(fig)


def plot_results(cpu, gpu, out):
    errors = {"mean_ms": "sd_ms"}
    bars(
        gpu,
        {"mean_ms": "Time per forward (ms)"},
        "GPU   /   Mean ± 1 SD",
        out / "time.png",
        errors,
    )
    bars(
        gpu,
        {"mean_ms": "Mean time per forward (ms, log scale)"},
        "GPU   /   Execution time",
        out / "time_log.png",
        log=True,
    )
    for key, unit, label in [
        ("overhead_pct", "%", "Relative overhead"),
        ("overhead_ms", "ms", "Absolute overhead"),
    ]:
        bars(
            gpu,
            {key: f"Change from GPU baseline ({unit})"},
            f"GPU   /   {label}",
            out / f"{key}.png",
        )
        data = pd.DataFrame({"CPU": cpu[key], "GPU": gpu[key]})
        bars(
            data,
            {device: f"{device} overhead ({unit})" for device in data},
            f"{label}   /   Device-specific baselines",
            out / f"compare_{key}.png",
        )
    bars(
        gpu,
        {
            "mean_peak_allocated_mib": "Peak allocated (MiB)",
            "mean_peak_reserved_mib": "Peak reserved (MiB)",
        },
        "GPU   /   Mean of window peaks",
        out / "memory.png",
    )


def load_results(directory):
    if not (directory / "DONE").exists():
        raise ValueError(f"Incomplete run in {directory}")
    raw = pd.read_csv(directory / "runs.csv")
    summary = pd.read_csv(directory / "summary.csv", index_col="mode")
    config = json.loads((directory / "experiment4_config.json").read_text())
    assert config["modes"] == MODES and summary.index.tolist() == MODES
    assert len(raw) == len(MODES) * config["repeats"]
    assert (raw.steps == config["steps"]).all() and (raw.batch_size == 64).all()
    assert not raw.duplicated(["mode", "repetition"]).any()
    duration = 1000 * raw.elapsed_s / raw.steps
    grouped = duration.groupby(raw["mode"])
    baseline = grouped.mean()["baseline"]

    def compare(actual, expected):
        pd.testing.assert_series_equal(
            actual,
            expected.loc[actual.index],
            check_names=False,
            rtol=1e-10,
            atol=1e-10,
        )

    compare(raw.duration_ms, duration)
    compare(summary.elapsed_s, raw.groupby("mode").elapsed_s.sum())
    compare(summary.mean_ms, grouped.mean())
    compare(summary.median_ms, grouped.median())
    compare(summary.sd_ms, grouped.std())
    for frame, t in ((raw, duration), (summary, grouped.mean())):
        compare(frame.overhead_ms, t - baseline)
        compare(frame.slowdown, t / baseline)
        compare(frame.overhead_pct, 100 * (t / baseline - 1))
    for field in (
        "peak_allocated_mib",
        "peak_reserved_mib",
        "rss_start_mib",
        "rss_end_mib",
    ):
        compare(summary["mean_" + field], raw.groupby("mode")[field].mean())
    return raw, summary


def capture_details(runs):
    rows = []
    for device, directory in runs.items():
        for path in (directory / "batch4", directory):
            info = json.loads((path / "capture.json").read_text())
            layers = pd.read_csv(path / "torchlens_layers.csv")
            ops = pd.read_csv(path / "torchlens_operations.csv")
            assert len(layers) == info["layers"] == info["saved"]
            assert len(ops) == info["operations"]
            assert layers.saved_device.nunique() == 1
            rows.append(
                {
                    "device": device,
                    "batch": info["batch"],
                    "layers": len(layers),
                    "operations": len(ops),
                    "saved": info["saved"],
                    "location": layers.saved_device.iloc[0],
                    "activation_KiB": layers.memory_kib.sum(),
                }
            )
    return pd.DataFrame(rows)
