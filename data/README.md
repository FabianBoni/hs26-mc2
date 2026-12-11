# Places365-Standard dataset

Place the extracted 256 × 256 training and validation images and the official
Places365-Standard file lists under `data/places365/` for `mc2.ipynb`. The notebook
uses torchvision's `Places365` loader with `small=True` and `download=False`.

The training and validation image directories are `data_256_standard/` and
`val_256/` inside the dataset directory. Git ignores the dataset directory.
