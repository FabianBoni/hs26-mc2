"""Locate the historical measurements without writing into their directories."""

import ast
import gzip
import json
from pathlib import Path

from src.utils.paths import results

# Experiments 3 and 4 combine several runs. Later comparisons use one GPU job each.
JOBS = {5: "296504", 6: "296510", 7: "296519", 8: "296520"}


def comparison(number):
    base = results(number) / "comparisons"
    if number == 5:
        return base / f"run-gpu-{JOBS[number]}"
    return base / JOBS[number] if number in JOBS else base


def run_inputs(number, name=None):
    """Use a completed original run or its exact archived counterpart."""
    if number in JOBS:
        if name is not None:
            raise ValueError("Specify a run name only for Experiments 3 and 4.")
        raw = results(number) / f"run-gpu-{JOBS[number]}"
        compact = comparison(number) / "inputs"
    elif number in (3, 4) and name:
        raw = results(number) / name
        compact = comparison(number) / "inputs" / name
    else:
        raise ValueError("Experiments 3 and 4 require a run name.")
    for source in (raw, compact):
        if (source / "DONE").is_file():
            print("Reading", source.relative_to(results(number).parent))
            return source
    raise FileNotFoundError(f"No completed run in {raw} or {compact}")


def prior_summary(number):
    """A raw job may be complete before its derived summary has been written."""
    raw = results(number) / f"run-gpu-{JOBS[number]}"
    if (raw / "DONE").is_file() and (raw / "summary.csv").is_file():
        return raw / "summary.csv"
    return comparison(number) / "summary.csv"


def report_dir(number):
    target = results(number) / "run-report"
    target.mkdir(parents=True, exist_ok=True)
    return target


def read_bytes(path):
    """Read a trace or diagnostic log in its original or gzip representation."""
    if path.suffix != ".gz" and path.is_file():
        return path.read_bytes()
    if path.suffix != ".gz":
        path = path.with_name(path.name + ".gz")
    with gzip.open(path, "rb") as stream:
        return stream.read()


def read_json(path):
    return json.loads(read_bytes(path))


def function_source(module, name):
    """Show a measured function without importing GPU-only dependencies."""
    path = Path(__file__).parents[1] / "experiments" / f"{module}.py"
    source = path.read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise ValueError(f"No function {name} in {path}")
