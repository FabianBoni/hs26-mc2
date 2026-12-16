import argparse
import importlib
from pathlib import Path

from src.utils.benchmarking import load, save_meta
from src.utils.paths import ROOT

PLANS = dict(
    exp4="Forward pass with four profiling modes",
    exp5="Step time and throughput by batch size",
    exp6="Eager execution and torch.compile",
    exp7="Manual attention and SDPA",
    exp8="DataLoader wait times",
    opt1="Full training with W&B",
    opt2="Mixed Precision",
    opt3="DDP scaling",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        choices=["exp4", "exp5", "exp6", "exp7", "exp8", "opt1", "opt2", "opt3"],
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run the experiment. The default only displays the plan.",
    )
    parser.add_argument("--source", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batches", type=int, nargs="+", default=[4, 64])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(PLANS[args.experiment])
    if not args.run:
        return
    module = importlib.import_module("src.experiments." + args.experiment)
    if not hasattr(module, "run"):
        parser.error("This experiment is still a draft.")
    if (
        not args.out
        or args.repeats < 3
        or min(args.steps, args.warmup, args.threads, *args.batches) < 1
    ):
        parser.error(
            "Expected a new --out directory, positive values, and at least three repetitions."
        )
    data, reset = load(args.source, args.device, args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    save_meta(args.out, args, data)
    module.run(args, data, reset, args.out)
    (args.out / "DONE").touch()


if __name__ == "__main__":
    main()
