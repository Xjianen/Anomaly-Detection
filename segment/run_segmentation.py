"""Batch SAM foreground segmentation.

Usage (on server):

    python -m segment.run_segmentation \
        --checkpoint /path/to/sam_vit_h_4b8939.pth \
        --data_root /data/xje/datasets/brokenchairs180k/shapes \
        --model_type vit_h \
        --device cuda

For a single shape (debugging):

    python -m segment.run_segmentation \
        --checkpoint /path/to/sam_vit_h_4b8939.pth \
        --data_root /data/xje/datasets/brokenchairs180k/shapes \
        --shape_filter shape_1127
"""

import argparse
import time
from pathlib import Path

from segment.sam_segment import SAMSegmenter

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description="SAM foreground segmentation")
    parser.add_argument(
        "--data_root",
        type=str,
        default="/data/xje/datasets/brokenchairs180k/shapes",
        help="Root directory containing shape_xxxx folders",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to SAM checkpoint (.pth)",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="vit_h",
        choices=["vit_h", "vit_l", "vit_b"],
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--shape_filter",
        type=str,
        default=None,
        help="Only process shapes whose name contains this string (e.g. shape_1127)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-segment even if mask already exists",
    )
    args = parser.parse_args()

    print(f"Loading SAM ({args.model_type}) from {args.checkpoint} ...")
    segmenter = SAMSegmenter(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        device=args.device,
    )
    print("SAM loaded.")

    data_root = Path(args.data_root)
    shape_dirs = sorted(data_root.glob("shape_*"))
    if args.shape_filter:
        shape_dirs = [d for d in shape_dirs if args.shape_filter in d.name]

    print(f"Found {len(shape_dirs)} shape directories.")
    if len(shape_dirs) == 0:
        print("Nothing to process. Check --data_root and --shape_filter.")
        return

    total_done = 0
    total_skipped = 0
    total_failed = 0
    t0 = time.time()

    for shape_dir in shape_dirs:
        images_dir = shape_dir / "images"
        if not images_dir.exists():
            continue

        mask_dir = shape_dir / "sam_mask"
        mask_dir.mkdir(exist_ok=True)

        image_files = sorted(
            f for f in images_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS
        )
        if len(image_files) == 0:
            continue

        shape_done = 0
        for img_file in image_files:
            mask_path = mask_dir / img_file.name
            if mask_path.exists() and not args.overwrite:
                total_skipped += 1
                continue
            ok = segmenter.segment_file(str(img_file), str(mask_path))
            if ok:
                total_done += 1
                shape_done += 1
            else:
                total_failed += 1

        print(f"  {shape_dir.name}: {shape_done}/{len(image_files)} masks written")

        if total_done > 0 and total_done % 50 == 0:
            elapsed = time.time() - t0
            print(f"  [progress] {total_done} done, {total_skipped} skipped, "
                  f"{total_failed} failed, {elapsed:.1f}s elapsed")

    elapsed = time.time() - t0
    print(f"\nDone. {total_done} segmented, {total_skipped} skipped, "
          f"{total_failed} failed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
