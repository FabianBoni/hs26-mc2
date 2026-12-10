# Places365-Standard data

This repository pins the Places365-Standard 256 × 256 training and validation archives and the file-list archive using SHA-256 checksums. Use the prepared course dataset or obtain the archives through the dataset provider. [Places365 access](https://places2.csail.mit.edu/download.html)

## Use a prepared copy

From the repository root, point the loader at the directory containing `data_256_standard`, `val_256`, and the Places365 file lists.

```bash
python data/download.py --root /path/to/places365
```

You can also set `PLACES365_ROOT` to that directory. The loader checks both splits without downloading any files.

## Prepare a copy from the original archives

Place the three archives in a fresh directory. From the repository root, set `PLACES365_ROOT` to that directory and run:

```bash
manifest="$PWD/data/places365-standard-256.sha256"
(
  set -e
  cd "$PLACES365_ROOT"
  sha256sum --check "$manifest"
  tar -xf filelist_places365-standard.tar
  tar -xf val_256.tar
  tar -xf train_256_places365standard.tar
  mv data_256 data_256_standard
)
```
