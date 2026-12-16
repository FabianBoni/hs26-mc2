"""Check the submission with the standard library. Optionally run the notebooks."""

import argparse
import hashlib
import os
from pathlib import Path

from src.utils.paths import ROOT, results
from src.utils.reporting import JOBS, comparison, read_bytes, report_dir


def entries(manifest):
    return {
        Path(line[66:]): line[:64] for line in manifest.read_text().splitlines() if line
    }


def check(content, expected, path):
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path}")


def verify_files(base, manifest):
    records = entries(manifest)
    if not records:
        raise ValueError(f"Empty manifest {manifest}")
    for name, digest in records.items():
        check((base / name).read_bytes(), digest, base / name)
    return records


def verify_inputs(number):
    base = results(number)
    records = verify_files(base, base / "report.sha256")
    compressed = 0
    if number >= 3:
        package = comparison(number) / "inputs"
        original = entries(next(base.glob("measurements*.sha256")))
        if number == 3:
            original.update(entries(comparison(3) / "local-3KewHF.sha256"))
        # Experiments 3 and 4 retain the run names under inputs/.
        prefix = Path(f"run-gpu-{JOBS[number]}") if number in JOBS else Path()
        for item in package.rglob("*"):
            if not item.is_file():
                continue
            if item.relative_to(base) not in records:
                raise ValueError(f"Unlisted reporting input {item}")
            relative = item.relative_to(package)
            if item.suffix == ".gz":
                source = relative.with_suffix("")
                check(read_bytes(item), original[prefix / source], item)
                compressed += 1
            elif prefix / relative in original:
                check(item.read_bytes(), original[prefix / relative], item)
    print(
        f"Experiment {number} · {len(records)} archived files verified, "
        f"{compressed} gzip contents matched to original hashes"
    )
    return len(records), compressed


def verify_originals():
    count = 0
    for number in range(3, 9):
        base = results(number)
        count += len(verify_files(base, next(base.glob("measurements*.sha256"))))
    count += len(verify_files(ROOT, results(4) / "source.sha256"))
    verify_files(results(3), comparison(3) / "local-3KewHF.sha256")
    print(f"{count} original SHA256 checks passed, plus the local Experiment 3 run")


def compare_tables(number, out, before):
    import pandas as pd

    def regenerated(name):
        path = out / name
        if before.get(path) == path.stat().st_mtime_ns:
            raise ValueError(f"Report did not regenerate {path}")
        return path

    if number == 1:
        # Full-precision epoch histories were unavailable. Check only the logged digits.
        losses = pd.read_csv(regenerated("checkpoint_losses.csv"))
        lines = [
            f"Epoch {r.epoch} | Training loss {r.train_loss:.4f} | Validation loss {r.val_loss:.4f}"
            for r in losses.itertuples()
        ]
        log = (results(1) / "checkpoint_run.txt").read_text()
        if lines != log.split("\n\n")[0].splitlines():
            raise ValueError("Checkpoint losses differ from the logged epochs")
        return "checkpoint losses matched the log"
    references = (
        [results(2) / "operators_by_shape.csv"]
        if number == 2
        else sorted(comparison(number).glob("*.csv"))
    )
    exact = 0
    for ref in references:
        generated = regenerated(ref.name)
        if generated.read_bytes() == ref.read_bytes():
            exact += 1
        else:
            # Allow tiny differences in floating point formatting across environments.
            header = [0, 1] if number == 8 and ref.name == "startup.csv" else 0
            pd.testing.assert_frame_equal(
                pd.read_csv(generated, header=header),
                pd.read_csv(ref, header=header),
                rtol=1e-10,
                atol=1e-10,
                obj=ref.name,
            )
    if number == 6:
        inputs = comparison(6) / "inputs"
        for ref in inputs.glob("profile_compiled_*/fusion.json"):
            if regenerated(ref.relative_to(inputs)).read_bytes() != ref.read_bytes():
                raise ValueError(f"Fusion evidence differs from {ref}")
    return f"CSV matches {len(references)} ({exact} byte-identical)"


def execute(number):
    import nbformat
    from nbclient import NotebookClient
    from PIL import Image

    path = ROOT / f"Experiment {number}/experiment_{number}.ipynb"
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    if number in (1, 2, 4):
        settings = [
            line
            for c in nb.cells
            if c.cell_type == "code"
            for line in c.source.splitlines()
            if line.startswith("RUN_EXPERIMENTS =")
        ]
        if (
            len(settings) != 1
            or settings[0].split("#")[0].strip() != "RUN_EXPERIMENTS = False"
        ):
            raise ValueError(f"Restore the reporting default in {path} first")
    out = report_dir(number)
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    client = NotebookClient(nb, kernel_name="python3", timeout=300)
    client.execute(cwd=str(path.parent), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    figures = [p for p in out.rglob("*.png") if before.get(p) != p.stat().st_mtime_ns]
    expected = {1: 2, 2: 2, 3: 9, 4: 13, 5: 10, 6: 10, 7: 17, 8: 16}
    if len(figures) != expected[number]:
        raise ValueError(
            f"Experiment {number} produced {len(figures)} PNGs, expected {expected[number]}"
        )
    for path in figures:
        with Image.open(path) as im:
            im.verify()
    print(
        f"Experiment {number} · {compare_tables(number, out, before)}, {len(figures)} PNGs verified",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Also verify the private raw runs, logs and input file",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run and check all eight reports in fresh kernels",
    )
    args = parser.parse_args()
    totals = [verify_inputs(n) for n in range(1, 9)]
    print(
        f"Verified {sum(t[0] for t in totals)} archived files and {sum(t[1] for t in totals)} decompressions",
        flush=True,
    )
    if args.raw:
        verify_originals()
    if args.execute:
        for n in range(1, 9):
            execute(n)


if __name__ == "__main__":
    main()
