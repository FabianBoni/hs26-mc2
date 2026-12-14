from time import perf_counter


def loader(dataset, batch, workers, seed, use_pinned_memory=True, prefetch=2):
    import torch

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=workers,
        pin_memory=use_pinned_memory,
        prefetch_factor=prefetch if workers else None,
    )


def fetch(iterator):
    start = perf_counter()
    x, y = next(iterator)
    return x, y, perf_counter() - start
