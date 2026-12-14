import csv
import statistics
import subprocess
from datetime import datetime

INTERVAL_MS = 250
FIELDS = "timestamp,uuid,utilization.gpu,utilization.memory,power.draw,temperature.gpu"


def start_monitor(uuid):
    return subprocess.Popen(
        [
            "stdbuf",
            "-oL",
            "nvidia-smi",
            f"--id={uuid}",
            f"--query-gpu={FIELDS}",
            "--format=csv,noheader,nounits",
            f"--loop-ms={INTERVAL_MS}",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )


def read_samples(output, uuid, start, end):
    rows = []
    for fields in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(fields) != 6:
            continue
        stamp, device, *metrics = fields
        if device.lower() != uuid.lower():
            raise ValueError(f"Unexpected GPU {device}")
        seconds = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
        # The first second can overlap the preceding warm-up.
        if start + 1 <= seconds < end:
            row = {"timestamp": stamp, "uuid": device, "offset_s": seconds - start}
            for key, value in zip(
                ("gpu_pct", "memory_pct", "power_w", "temperature_c"), metrics
            ):
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = None
            rows.append(row)
    return rows


def sample_stats(rows):
    values = [r["gpu_pct"] for r in rows if r["gpu_pct"] is not None]
    if not values:
        raise RuntimeError("No valid GPU utilization samples.")
    result = {
        "samples": len(values),
        "mean_gpu_pct": statistics.mean(values),
        "median_gpu_pct": statistics.median(values),
        "min_gpu_pct": min(values),
        "max_gpu_pct": max(values),
        "interval_ms": INTERVAL_MS,
    }
    for key in ("memory_pct", "power_w", "temperature_c"):
        available = [r[key] for r in rows if r[key] is not None]
        result["mean_" + key] = statistics.mean(available) if available else None
    return result
