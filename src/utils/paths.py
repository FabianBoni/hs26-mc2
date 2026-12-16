import os
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
DATASET = (
    Path(os.getenv("PLACES365_ROOT", ROOT / "data" / "places365"))
    .expanduser()
    .resolve()
)
INPUTS = ROOT / "data" / "inputs.pt"


def results(number):
    return ROOT / "Results" / f"Experiment {number}"


def new_run(number):
    folder = results(number)
    folder.mkdir(exist_ok=True, parents=True)
    return Path(mkdtemp(prefix="run-", dir=folder))
