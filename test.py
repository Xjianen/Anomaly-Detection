"""Evaluate SAM foreground segmentation with mIoU.

For every folder under ``images_root``, up to ``--num_per_folder`` anomaly
images are loaded.  The original colour image is segmented with the same
SAM segmenter used by the training pipeline (``segment/sam_segment.py``).
The predicted mask is written to a temporary folder *inside this code
directory*, compared against the matching annotation mask from
``annotations_root``, and deleted when evaluation finishes.

Usage (on the server)::

    python test.py --checkpoint /path/to/sam_vit_h_4b8939.pth

Annotation masks are colour PNGs: (0, 0, 0) is background, every other
pixel is foreground.  mIoU is the mean of the background and foreground
IoUs accumulated over all evaluated images.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from data.data_loader import (
    DEFAULT_ANNOTATIONS_ROOT,
    DEFAULT_IMAGES_ROOT,
    collect_samples,
    load_annotation_mask,
)

CODE_DIR = Path(__file__).resolve().parent


def build_segmenter(args: argparse.Namespace):
    """Instantiate the SAM segmenter (imported lazily for lighter test runs)."""
    from segment.sam_segment import SAMSegmenter

    return SAMSegmenter(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        device=args.device,
    )


def binarize(mask: np.ndarray) -> np.ndarray:
    """Convert a 0/255 or colour mask to a binary uint8 mask (0/1)."""
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = np.any(mask != 0, axis=-1)
    return (mask > 0).astype(np.uint8)


def accumulate_confusion(
    confusion: np.ndarray, pred: np.ndarray, gt: np.ndarray
) -> None:
    """Add one prediction/ground-truth pair to a [class, (intersect, union)] accumulator."""
    pred = binarize(pred)
    gt = binarize(gt)
    if pred.shape != gt.shape:
        pred = cv2.resize(
            pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST
        )

    for cls in (0, 1):
        p = pred == cls
        g = gt == cls
        confusion[cls, 0] += np.count_nonzero(p & g)
        confusion[cls, 1] += np.count_nonzero(p | g)


def miou_from_confusion(confusion: np.ndarray) -> tuple[float, list[float | None]]:
    """Return (mIoU, per-class IoU); classes absent everywhere are skipped."""
    ious: list[float | None] = []
    for cls in (0, 1):
        intersection, union = confusion[cls]
        ious.append(float(intersection / union) if union > 0 else None)
    valid = [iou for iou in ious if iou is not None]
    return (float(np.mean(valid)) if valid else float("nan")), ious


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM foreground mIoU evaluation")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the SAM checkpoint (.pth)",
    )
    parser.add_argument("--model_type", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--images_root", default=DEFAULT_IMAGES_ROOT)
    parser.add_argument("--annotations_root", default=DEFAULT_ANNOTATIONS_ROOT)
    parser.add_argument("--num_per_folder", type=int, default=100)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N images (debugging)",
    )
    parser.add_argument(
        "--keep_masks",
        action="store_true",
        help="Keep the temporary prediction masks instead of deleting them",
    )
    args = parser.parse_args()

    samples = collect_samples(
        args.images_root, args.annotations_root, args.num_per_folder
    )
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        print("ERROR: no image/annotation pairs found. Check the dataset roots.")
        return 1

    # Temporary masks live in the code directory and are removed at the end.
    temp_dir = Path(tempfile.mkdtemp(prefix="sam_pred_masks_", dir=str(CODE_DIR)))
    print(f"Temporary prediction masks: {temp_dir}")

    confusion = np.zeros((2, 2), dtype=np.int64)
    evaluated = 0
    failed = 0

    try:
        segmenter = build_segmenter(args)
        for idx, sample in enumerate(samples, start=1):
            pred_path = temp_dir / f"{sample.folder}_{sample.image_path.stem}_mask.png"
            try:
                ok = segmenter.segment_file(str(sample.image_path), str(pred_path))
                if not ok or not pred_path.is_file():
                    raise RuntimeError("segment_file did not produce a mask")
                pred_mask = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
                if pred_mask is None:
                    raise RuntimeError(f"cannot read predicted mask: {pred_path}")
                gt_mask = load_annotation_mask(sample.mask_path)
                accumulate_confusion(confusion, pred_mask, gt_mask)
                evaluated += 1
            except Exception as exc:  # keep evaluating the remaining images
                failed += 1
                print(f"[WARN] skipped {sample.image_path}: {exc}")

            if idx % 20 == 0 or idx == len(samples):
                print(f"  progress: {idx}/{len(samples)} images processed")

        miou, ious = miou_from_confusion(confusion)
    finally:
        if args.keep_masks:
            print(f"Temporary masks kept at: {temp_dir}")
        else:
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"Temporary masks deleted: {temp_dir}")

    print("\n===== mIoU evaluation =====")
    print(f"Images evaluated : {evaluated} (failed: {failed})")
    for cls, name in ((0, "background"), (1, "foreground")):
        iou = ious[cls]
        print(f"IoU ({name:10s}): {'n/a' if iou is None else f'{iou:.4f}'}")
    print(f"mIoU             : {miou:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
