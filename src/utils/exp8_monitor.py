import os
import shutil
import threading
import time
from pathlib import Path

from src.utils.gpu_samples import read_samples, start_monitor

TICKS = os.sysconf("SC_CLK_TCK")


def fields(path):
    return {
        line.split(":")[0]: line.split(":")[1].strip().split()[0]
        for line in path.read_text().splitlines()
        if ":" in line and line.split(":")[1].strip()
    }


def memory(pids):
    return {
        "pss_mib": sum(
            int(fields(Path(f"/proc/{pid}/smaps_rollup"))["Pss"]) for pid in pids
        )
        / 1024,
        "available_mib": int(fields(Path("/proc/meminfo"))["MemAvailable"]) / 1024,
        "shm_free_mib": shutil.disk_usage("/dev/shm").free / 2**20,
    }


def snapshot(pid):
    path = Path(f"/proc/{pid}")
    stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
    status = fields(path / "status")
    io = fields(path / "io")
    return {
        "ticks": int(stat[11]) + int(stat[12]),
        "rchar": int(io["rchar"]),
        "read_bytes": int(io["read_bytes"]),
        "voluntary": int(status["voluntary_ctxt_switches"]),
        "involuntary": int(status["nonvoluntary_ctxt_switches"]),
    }


class Monitor:
    def __init__(self, iterator, uuid):
        self.pids = [os.getpid()] + [p.pid for p in getattr(iterator, "_workers", [])]
        self.uuid = uuid
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.poll)
        self.gpu = start_monitor(uuid)
        self.output = []
        self.reader = threading.Thread(
            target=self.output.extend, args=(self.gpu.stdout,)
        )
        self.reader.start()

    def sample(self):
        self.samples.append((time.time(), [snapshot(pid) for pid in self.pids]))

    def poll(self):
        while not self.stop.wait(0.5):
            self.sample()

    def begin(self):
        self.before = memory(self.pids)
        self.sample()
        self.thread.start()

    def finish(self, start, end):
        self.stop.set()
        self.thread.join()
        self.sample()
        after = memory(self.pids)
        self.gpu.terminate()
        self.reader.join()
        self.gpu.wait()
        gpu = read_samples("".join(self.output), self.uuid, start, end)
        rows = []
        for (a, previous), (b, current) in zip(self.samples, self.samples[1:]):
            for i, (pid, left, right) in enumerate(zip(self.pids, previous, current)):
                delta = {key: right[key] - left[key] for key in right}
                rows.append(
                    dict(
                        pid=pid,
                        role="worker" if i else "main",
                        unix_s=b,
                        offset_s=b - start,
                        interval_s=b - a,
                        cpu_pct=delta["ticks"] * 100 / TICKS / (b - a),
                        **delta,
                    )
                )
        seconds = self.samples[-1][0] - self.samples[0][0]
        stats = {
            role + "_pct": sum(r["ticks"] for r in rows if r["role"] == role)
            * 100
            / TICKS
            / seconds
            for role in ("main", "worker")
        }
        stats.update(
            {
                key: sum(row[key] for row in rows)
                for key in ("rchar", "read_bytes", "voluntary", "involuntary")
            }
        )
        stats.update({key + "_start": value for key, value in self.before.items()})
        stats.update({key + "_end": value for key, value in after.items()})
        return stats, rows, gpu
