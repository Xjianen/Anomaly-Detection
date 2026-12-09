"""Dataset loader for brokenchairs180k anomaly images and annotations.

Expected directory layout::

    /data/xje/datasets/brokenchairs180k/
        images/
            104/
                render_1277_33052_2.5_280_20_3_anomaly.png
                ...
            105/
                ...
        annotations/
            104/
                seg_new_1277_33052_2.5_280_20_3_anomaly.png
                ...

Only file names containing ``anomaly`` are used, and at most
``num_per_folder`` images are taken from each folder.  The annotation file
name is derived from the image name by replacing the ``render_`` prefix
with ``seg_new_``.

Annotation masks are colour PNGs: pixel (0, 0, 0) is background, every
other pixel is foreground.  ``load_annotation_mask`` converts this to a
binary uint8 mask (0 = background, 1 = foreground).

Quick check on the server::

    python data_loader.py --print_samples
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_IMAGES_ROOT = "/data/xje/datasets/brokenchairs180k/images"
DEFAULT_ANNOTATIONS_ROOT = "/data/xje/datasets/brokenchairs180k/annotations"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
ANOMALY_TOKEN = "anomaly"


@dataclass(frozen=True)
class Sample:
    """One image / annotation pair."""

    folder: str
    image_path: Path
    mask_path: Path


def annotation_name(image_name: str) -> str:
    """``render_xxx_anomaly.png`` -> ``seg_new_xxx_anomaly.png``."""
    if image_name.startswith("render_"):
        return "seg_new_" + image_name[len("render_") :]
    return image_name


def collect_samples(
    images_root: str | Path,
    annotations_root: str | Path,
    num_per_folder: int = 100,
    verbose: bool = True,
) -> list[Sample]:
    """Collect up to ``num_per_folder`` anomaly images per folder.

    Folders are the immediate subdirectories of ``images_root``.  Samples
    without a matching annotation file are skipped with a warning.
    """
    images_root = Path(images_root)
    annotations_root = Path(annotations_root)

    if not images_root.is_dir():
        raise FileNotFoundError(f"Images root does not exist: {images_root}")

    samples: list[Sample] = []
    missing_masks = 0
    folder_count = 0

    for folder in sorted(p for p in images_root.iterdir() if p.is_dir()):
        image_files = sorted(
            f
            for f in folder.iterdir()
            if f.is_file()
            and f.suffix.lower() in IMAGE_EXTS
            and ANOMALY_TOKEN in f.name.lower()
        )
        if not image_files:
            continue

        folder_count += 1
        if len(image_files) > num_per_folder:
            image_files = image_files[:num_per_folder]

        mask_dir = annotations_root / folder.name
        for image_file in image_files:
            mask_file = mask_dir / annotation_name(image_file.name)
            if not mask_file.is_file():
                missing_masks += 1
                print(f"[WARN] annotation not found: {mask_file}")
                continue
            samples.append(
                Sample(
                    folder=folder.name,
                    image_path=image_file,
                    mask_path=mask_file,
                )
            )

    if verbose:
        print(
            f"Loaded {len(samples)} samples from {folder_count} folders "
            f"({missing_masks} images without annotations skipped)."
        )
    return samples


def load_annotation_mask(mask_path: str | Path) -> np.ndarray:
    """Load a colour annotation mask as a binary uint8 mask.

    Background = pixels equal to (0, 0, 0); all other pixels = foreground.
    """
    image = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read annotation mask: {mask_path}")
    return np.any(image != 0, axis=2).astype(np.uint8)


class AnomalyMaskDataset:
    """Simple indexable dataset of RGB images and binary annotation masks."""

    def __init__(
        self,
        images_root: str | Path = DEFAULT_IMAGES_ROOT,
        annotations_root: str | Path = DEFAULT_ANNOTATIONS_ROOT,
        num_per_folder: int = 100,
    ):
        self.images_root = Path(images_root)
        self.annotations_root = Path(annotations_root)
        self.samples = collect_samples(
            self.images_root, self.annotations_root, num_per_folder
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        image_bgr = cv2.imread(str(sample.image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {sample.image_path}")
        return {
            "image": cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
            "mask": load_annotation_mask(sample.mask_path),
            "folder": sample.folder,
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Load brokenchairs180k anomaly data")
    parser.add_argument("--images_root", default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--annotations_root", default=DEFAULT_ANNOTATIONS_ROOT)
    parser.add_argument("--num_per_folder", type=int, default=100)
    parser.add_argument(
        "--print_samples",
        action="store_true",
        help="Print the first 20 collected image/mask pairs",
    )
    args = parser.parse_args()

    samples = collect_samples(
        args.images_root, args.annotations_root, args.num_per_folder
    )
    if args.print_samples:
        for sample in samples[:20]:
            print(f"{sample.folder}: {sample.image_path} -> {sample.mask_path}")


if __name__ == "__main__":
    main()
