# SmallViT inputs

I use Places365-Standard at 256 × 256 pixels. I keep the official file lists and the image directories `data_256_standard/` and `val_256/` together under `data/places365/`. On Calculon, I can set `PLACES365_ROOT` to the corresponding shared directory. I disable automatic downloads.

I keep the original initial weights and the transformed batches of 4 and 64 images in `inputs.pt`. This file contains image data, so I keep it in the private project.
