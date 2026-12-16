import csv
import hashlib
import random
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from src.utils.data_loading import places
from src.utils.paths import DATASET


def package(destination):
    train = places("train-standard")
    indices = random.Random(42).sample(range(len(train)), 24576)
    with TemporaryDirectory() as folder, tarfile.open(destination, "x") as archive:
        manifest = Path(folder) / "subset.csv"
        with manifest.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["index", "name", "target", "bytes", "sha256"])
            for index in indices:
                path, target = train.imgs[index]
                path = Path(path)
                name = path.relative_to(DATASET)
                content = path.read_bytes()
                writer.writerow(
                    [
                        index,
                        name,
                        target,
                        len(content),
                        hashlib.sha256(content).hexdigest(),
                    ]
                )
                archive.add(path, str(name))
        archive.add(manifest, manifest.name)
        archive.add(DATASET / "categories_places365.txt", "categories_places365.txt")
    print(len(train), len(indices), destination.stat().st_size)


if __name__ == "__main__":
    package(Path(sys.argv[1]))
