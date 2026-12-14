import statistics

from src.utils.benchmarking import resident, trace, train_step, window, write_csv


def run(args, data, reset, output_dir):
    if not 2 <= len(set(args.batches)) == len(args.batches) <= 4:
        raise ValueError("Expected two to four distinct batch sizes.")
    if set(args.batches) - set(data["batches"]):
        raise ValueError(
            "Batch sizes available in the export: " + str(list(data["batches"]))
        )
    rows, summary = [], []
    for batch_size in sorted(args.batches):
        x, y = resident(data, batch_size, args.device)
        group = []
        for repetition in range(args.repeats):
            model, optimizer = reset()

            def step(model=model, optimizer=optimizer, x=x, y=y):
                return train_step(model, optimizer, x, y)

            for _ in range(args.warmup):
                step()
            result = window(step, args.device, args.steps, batch_size)
            group.append(dict(mode="manual", rep=repetition + 1, **result))
            if (
                args.trace
                and repetition == args.repeats - 1
                and batch_size in (min(args.batches), max(args.batches))
            ):
                trace(step, args.device, output_dir / f"trace_{batch_size}.json")
            del step, model, optimizer
        del x, y
        rows.extend(group)
        batch_summary = dict(batch=batch_size, repeats=args.repeats)
        for key in ("ms", "images_s", "allocated_bytes", "reserved_bytes"):
            values = [row[key] for row in group if row[key] is not None]
            if values:
                batch_summary[key] = statistics.mean(values)
                batch_summary[key + "_sd"] = statistics.stdev(values)
        summary.append(batch_summary)
        write_csv(output_dir / "runs.csv", rows)
        write_csv(output_dir / "summary.csv", summary)
