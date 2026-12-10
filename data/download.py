from pathlib import Path
from torchvision.datasets import Places365

root = "./places365"

for split in ("train-standard", "val"):
    daten = Places365(root=root, split=split, small=True, download=False)
    bild, label = daten[0]
    print(f"{split}: {len(daten):,} Bilder | Erstes Bild: {bild.size} | Klasse: {label}")