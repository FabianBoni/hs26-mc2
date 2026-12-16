import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.utils.data_loading import places
from src.utils.paths import INPUTS


def prepare(path):
    data = torch.load(INPUTS, map_location="cpu", weights_only=True)
    train = places("train-standard")
    indices = random.Random(data["seed"]).sample(range(len(train)), 4096)
    loader = DataLoader(Subset(train, indices), batch_size=32, num_workers=0)
    images, labels = [], []
    for x, y in loader:
        packed = (x * 255).round().byte()
        assert torch.equal(packed.float() / 255, x)
        images.append(packed)
        labels.append(y)
    with path.open("xb") as stream:
        torch.save(
            {
                "indices": indices,
                "images": torch.cat(images),
                "labels": torch.cat(labels),
            },
            stream,
        )


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare(Path(sys.argv[1]))
