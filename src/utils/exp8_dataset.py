import csv
import hashlib
import shutil
import subprocess
from pathlib import Path
from time import perf_counter

from PIL import Image
from torchvision import datasets, transforms


class SubsetPlaces(datasets.Places365):
    def __init__(self, root):
        super().__init__(
            str(root),
            split="train-standard",
            small=True,
            download=False,
            transform=transforms.Compose(
                [transforms.Resize((64, 64)), transforms.ToTensor()]
            ),
        )

    def load_file_list(self, download=False):
        with (Path(self.root) / "subset.csv").open() as stream:
            self.rows = list(csv.DictReader(stream))
        images = [
            (str(Path(self.root) / row["name"]), int(row["target"]))
            for row in self.rows
        ]
        return images, [label for _, label in images]

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, (label, index)


def filesystem(root):
    return subprocess.check_output(
        ["findmnt", "-T", str(root), "-no", "FSTYPE,SOURCE,TARGET"], text=True
    ).strip()


def stage(shared, local):
    dataset = SubsetPlaces(shared)
    assert len(dataset) == len({r["index"] for r in dataset.rows}) == 24576
    assert set(dataset.targets) == set(range(365))
    volume = sum(int(row["bytes"]) for row in dataset.rows)
    free = shutil.disk_usage(local.parent).free
    assert free > volume * 2 and filesystem(local.parent).split()[0] in (
        "ext4",
        "xfs",
        "btrfs",
        "zfs",
        "ext3",
        "overlay",
    )
    start = perf_counter()
    shutil.copytree(shared, local)
    duration = perf_counter() - start
    sizes = set()
    for row in dataset.rows:
        file = Path(row["name"])
        for base in (shared, local):
            assert (
                hashlib.sha256((base / file).read_bytes()).hexdigest() == row["sha256"]
            )
        with Image.open(shared / file) as image:
            image.load()
            sizes.add(image.size)
    return {
        "shared": str(shared.resolve()),
        "local": str(local),
        "shared_mount": filesystem(shared),
        "local_mount": filesystem(local),
        "free_bytes": free,
        "stage_s": duration,
        "image_bytes": volume,
        "copied_bytes": volume
        + sum(
            (shared / name).stat().st_size
            for name in ("subset.csv", "categories_places365.txt")
        ),
        "files": len(dataset),
        "unique_hashes": len({r["sha256"] for r in dataset.rows}),
        "sizes": sorted(sizes),
        "transform": str(dataset.transform),
        "classes": len(set(dataset.targets)),
        "verified": True,
    }
