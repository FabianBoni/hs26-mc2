import random

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.utils.paths import DATASET


def places(split):
    return datasets.Places365(
        root=str(DATASET),
        split=split,
        small=True,
        download=False,
        transform=transforms.Compose(
            [transforms.Resize((64, 64)), transforms.ToTensor()]
        ),
    )


def loaders(train):
    validation = places("val")
    # Draw both subsets from the same random stream to preserve the original split.
    selection = random.Random(42)
    train_ids = selection.sample(range(len(train)), 2048)
    val_ids = selection.sample(range(len(validation)), 512)
    return (
        DataLoader(
            Subset(train, train_ids),
            batch_size=32,
            shuffle=True,
            generator=torch.Generator().manual_seed(42),
        ),
        DataLoader(Subset(validation, val_ids), batch_size=32, shuffle=False),
    )


def first_batch(dataset, batch_size):
    return next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False)))
