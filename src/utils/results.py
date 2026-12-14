import pandas as pd


def table(run, filename="runs.csv"):
    if not (run / "DONE").is_file():
        raise ValueError(f"Incomplete run: {run}")
    return pd.read_csv(run / filename)


def read_step_times(path):
    # I keep the old column names readable for earlier CPU benchmark exports.
    return pd.read_csv(path).rename(
        columns={
            "Batch": "batch_size",
            "Zeit (ms)": "step_time_ms",
            "Bilder/s": "images_per_second",
        }
    )
