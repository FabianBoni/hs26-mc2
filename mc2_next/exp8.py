"""Wann wartet die GPU auf Bilder?
Bei fixer Variante und Batchgrösse bis zu vier Workerzahlen inkl. 0 vergleichen.
"""
from time import perf_counter

def loader(dataset,batch,workers,seed,pin=True,prefetch=2):
    import torch
    return torch.utils.data.DataLoader(dataset,batch_size=batch,shuffle=True,drop_last=True,
        generator=torch.Generator().manual_seed(seed),num_workers=workers,pin_memory=pin,
        prefetch_factor=prefetch if workers else None)

def fetch(iterator):
    start=perf_counter()
    x,y=next(iterator)
    return x,y,perf_counter()-start

# TODO: Places365(root=...,small=True,download=False,split="train-standard",transform=...)
# Deterministisches Subset und Reihenfolge sichern. Worker-Budget aus Slurm prüfen.
# Start, Wartezeit, H2D, gesamte Pipeline und Vergleich mit residenten Daten trennen.
# CPU/GPU-Auslastung, Streuung und Prefetch-Menge erfassen. Speicherort oder
# ersten und zweiten Durchgang vergleichen. TorchLens und Traces bei wenig/viel Workern.
