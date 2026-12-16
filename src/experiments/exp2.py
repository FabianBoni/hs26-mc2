"""Measure resident CPU training steps, then profile separate five-step runs."""

import json
import statistics
from collections import defaultdict
from functools import partial

import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from src.utils.benchmarking import train_step, window, write_csv
from src.utils.cpu_run import start_run, training_pair
from src.utils.data_loading import first_batch, loaders, places
from src.utils.paths import results
from src.utils.smallvit import SmallViT, load_weights, normalize_checkpoint

BATCHES = (4, 64)
WARMUP = 10
WINDOWS = 3
STEPS = 100
PROFILE_STEPS = 5


def forward_graph():
    from torchview import draw_graph

    model = SmallViT().eval()
    checkpoint = torch.load(
        results(1) / "best_checkpoint.pt", map_location="cpu", weights_only=True
    )
    load_weights(model, normalize_checkpoint(checkpoint)["model"])
    return draw_graph(
        model,
        input_size=(4, 3, 64, 64),
        device="cpu",
        expand_nested=True,
        graph_name="SmallViT",
        depth=5,
    ).visual_graph


def benchmark(dataset, batch_size):
    images, labels = first_batch(dataset, batch_size)
    model, optimizer = training_pair()
    step = partial(train_step, model, optimizer, images, labels)
    for _ in range(WARMUP):
        step()
    timings = []
    for number in range(1, WINDOWS + 1):
        row = window(step, "cpu", STEPS, batch_size)
        timings.append(
            {
                "batch_size": batch_size,
                "window": number,
                "steps": STEPS,
                "elapsed_s": row["seconds"],
                "step_ms": row["ms"],
                "images_s": row["images_s"],
            }
        )
    median = statistics.median(row["step_ms"] for row in timings)
    return {
        "batch_size": batch_size,
        "step_time_ms": median,
        "images_per_second": 1000 * batch_size / median,
    }, timings


def measure(dataset, out):
    summaries, windows = [], []
    for batch in BATCHES:
        summary, timings = benchmark(dataset, batch)
        summaries.append(summary)
        windows.extend(timings)
    write_csv(out / "steps.csv", summaries)
    write_csv(out / "windows.csv", windows)
    return pd.DataFrame(summaries)


def cpu_profiling(dataset, batch_size, out):
    images, labels = first_batch(dataset, batch_size)
    model, optimizer = training_pair()
    for _ in range(WARMUP):
        train_step(model, optimizer, images, labels)

    with profile(
        activities=[ProfilerActivity.CPU], record_shapes=True, profile_memory=True
    ) as prof:
        for _ in range(PROFILE_STEPS):
            optimizer.zero_grad(set_to_none=True)
            with record_function("Forward Pass"):
                loss = torch.nn.functional.cross_entropy(model(images), labels)
            with record_function("Backward Pass"):
                loss.backward()
            with record_function("Optimizer Step"):
                optimizer.step()
    prof.export_chrome_trace(str(out / f"cpu_trace_batch_{batch_size}.json"))
    return prof


def operator_times(folder, batch):
    path = folder / f"cpu_trace_batch_{batch}.json"
    events = json.loads(path.read_bytes())["traceEvents"]
    spans = [
        e
        for e in events
        if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation")
    ]
    stacks = defaultdict(list)
    rows = []
    for event in sorted(spans, key=lambda e: (e["ts"], -e["dur"])):
        start = event["ts"]
        end = start + event["dur"]
        stack = stacks[event["pid"], event["tid"]]
        while stack and stack[-1]["end"] <= start:
            stack.pop()
        if stack:
            assert end <= stack[-1]["end"] + 0.002
            stack[-1]["self_us"] -= event["dur"]

        row = {
            "end": end,
            "operator": event["name"],
            "input_shapes": str(event.get("args", {}).get("Input Dims", [])),
            "self_us": event["dur"],
            "inclusive_us": event["dur"],
        }
        rows.append(row)
        stack.append(row)

    frame = pd.DataFrame(rows)
    assert frame.self_us.min() >= -0.002
    frame["self_pct"] = 100 * frame.self_us / frame.self_us.sum()
    return frame.groupby(["operator", "input_shapes"]).agg(
        calls=("self_us", "size"),
        self_ms=("self_us", lambda x: x.sum() / 1000),
        inclusive_ms=("inclusive_us", lambda x: x.sum() / 1000),
        self_pct=("self_pct", "sum"),
    )


def compare_operators(folder):
    profiles = {batch: operator_times(folder, batch) for batch in BATCHES}
    operators = pd.concat(profiles, axis=1).sort_index()
    operators.columns = [f"{metric}_{batch}" for batch, metric in operators.columns]
    return profiles, operators


def main():
    out = start_run(
        2,
        __doc__,
        batches=BATCHES,
        warmup=WARMUP,
        windows=WINDOWS,
        steps=STEPS,
        profile_steps=PROFILE_STEPS,
        record_shapes=True,
        profile_memory=True,
    )
    graph = forward_graph()
    (out / "smallvit.dot").write_text(graph.source)
    (out / "smallvit_graph.svg").write_bytes(graph.pipe(format="svg"))
    train_loader, _ = loaders(places("train-standard"))
    dataset = train_loader.dataset
    print(measure(dataset, out))
    with (out / "cpu_profile.txt").open("w") as log:
        for batch in BATCHES:
            prof = cpu_profiling(dataset, batch, out)
            print(f"Batch {batch}", file=log)
            print(
                prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15),
                file=log,
            )
    _, operators = compare_operators(out)
    operators.to_csv(out / "operators_by_shape.csv")
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
