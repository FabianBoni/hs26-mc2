import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Check a prepared Places365-Standard dataset.")
    parser.add_argument(
        "--root",
        type=Path,
        default=os.environ.get("PLACES365_ROOT") or Path(__file__).resolve().parent / "places365",
        help="Dataset directory (defaults to PLACES365_ROOT or data/places365).",
    )
    args = parser.parse_args()

    from torchvision.datasets import Places365

    for split in ("train-standard", "val"):
        dataset = Places365(root=args.root.expanduser(), split=split, small=True, download=False)
        image, label = dataset[0]
        print(f"{split}: {len(dataset):,} Bilder | Erstes Bild: {image.size} | Klasse: {label}")


if __name__ == "__main__":
    main()
