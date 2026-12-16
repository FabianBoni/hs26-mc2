import json
import matplotlib.pyplot as plt


def comparison(labels, panels, title):
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(5.4 * len(panels), 3.8),
        layout="constrained",
        squeeze=False,
    )
    fig.suptitle(title)
    for ax, (values, errors, unit) in zip(axes[0], panels):
        ax.barh(labels, values, xerr=errors, capsize=4, color="tab:blue")
        ax.set_xlabel(unit)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.3)
    return fig


def timeline(folder):
    phases = ["Forward Pass", "Backward Pass", "Optimizer Step"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 4), layout="constrained")
    for batch, ax in zip((4, 64), axes):
        events = json.loads((folder / f"cpu_trace_batch_{batch}.json").read_text())[
            "traceEvents"
        ]
        spans = [
            event
            for event in events
            if event.get("name") in phases and event["ph"] == "X"
        ]
        origin = min(event["ts"] for event in spans)
        for index, name in enumerate(phases):
            intervals = [
                ((event["ts"] - origin) / 1000, event["dur"] / 1000)
                for event in spans
                if event["name"] == name
            ]
            ax.broken_barh(intervals, (index - 0.35, 0.7), facecolors=f"C{index}")
        ax.set_yticks(range(3), phases)
        ax.invert_yaxis()
        ax.set_title(f"CPU Trace for Batch Size {batch}")
        ax.set_xlabel("Time Since the First Forward Pass Started (ms)")
    return fig
