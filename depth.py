"""Depth Anything 3 (DA3) depth -> masked camera-frame point cloud.

Phase 2 prototype: process ONE shape from ``data/dataset.py``.  For every
``shape_xxxx/images/*.png`` the existing ``BrokenChairsDataset`` supplies the
RGB image and its ``sam_mask/*.png`` foreground mask.  DA3 predicts depth,
the depth is resampled to the original image size, pixels outside the mask
are discarded, and the remaining pixels are back-projected with the camera
intrinsics K only.  Extrinsics (RT / RT_) are intentionally NOT used, so the
resulting PLY is in the camera coordinate frame.

Setup (on the GPU server)::

    git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
    cd Depth-Anything-3
    pip install "xformers" "torch>=2" torchvision
    pip install -e .                      # installs the depth_anything_3 package
    # If Hugging Face is unreachable:
    # export HF_ENDPOINT=https://hf-mirror.com

Run from this repo::

    python depth.py
    python depth.py --shape_filter shape_1127 --max_images 10

The PLY is written to the code directory as ``<shape_id>_points.ply``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from data.dataset import BrokenChairsDataset

CODE_DIR = Path(__file__).resolve().parent

# Camera intrinsics provided by the user.  Only K is used; RT / RT_ are ignored.
DEFAULT_K = np.array(
    [[355.0, 0.0, 128.0], [0.0, 355.0, 128.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def load_intrinsics(args: argparse.Namespace) -> np.ndarray:
    """Use the built-in K unless --intrinsics_json supplies a new one."""
    if not args.intrinsics_json:
        return DEFAULT_K.copy()
    with open(args.intrinsics_json, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    K = np.asarray(payload["K"], dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K.shape}")
    # RT / RT_ in the JSON are deliberately ignored.
    return K


def build_model(args: argparse.Namespace):
    """Load a DA3 checkpoint (lazy import so the module stays testable)."""
    from depth_anything_3.api import DepthAnything3

    if "/" in args.model:
        model = DepthAnything3.from_pretrained(args.model)
    else:
        model = DepthAnything3(model_name=args.model)
    return model.to(device=args.device)


def infer_depth(model, image_rgb: np.ndarray, process_res: int) -> np.ndarray:
    """Return the predicted depth map for one RGB image."""
    prediction = model.inference([image_rgb], process_res=process_res)
    depth = np.asarray(prediction.depth)
    if depth.ndim == 3:
        depth = depth[0]
    return depth.astype(np.float64)


def apply_metric_scale(
    depth: np.ndarray, K: np.ndarray, enabled: bool
) -> np.ndarray:
    """Convert DA3Metric output to metric depth: focal * output / 300.

    The focal length comes from K only; no extrinsics are involved.
    """
    if not enabled:
        return depth
    focal = 0.5 * (K[0, 0] + K[1, 1])
    return focal * depth / 300.0


def depth_to_pointcloud(
    depth: np.ndarray,
    mask: np.ndarray,
    image_rgb: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project masked pixels to camera coordinates.

    Args:
        depth: (H_d, W_d) depth map, possibly at DA3's processed resolution.
        mask: (H, W) foreground mask; only non-zero pixels are kept.
        image_rgb: (H, W, 3) uint8 image, used for point colours.
        K: (3, 3) camera intrinsics.

    Returns:
        points: (N, 3) float array in camera coordinates (X, Y, Z).
        colors: (N, 3) uint8 RGB colours.
    """
    h, w = mask.shape[:2]
    if image_rgb.shape[:2] != (h, w):
        raise ValueError(
            f"image {image_rgb.shape[:2]} and mask {(h, w)} sizes differ"
        )
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)

    valid = (mask > 0) & np.isfinite(depth) & (depth > 0)
    ys, xs = np.nonzero(valid)
    z = depth[valid]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    points = np.stack([x, y, z], axis=-1)
    colors = image_rgb[valid]
    return points, colors


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write an ASCII PLY with XYZ coordinates and RGB colours."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    if len(points) == 0:
        path.write_text(header, encoding="utf-8")
        return
    rows = np.concatenate(
        [points, colors.astype(np.float64)], axis=1
    )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(header)
        np.savetxt(fh, rows, fmt="%.6f %.6f %.6f %d %d %d")


def main() -> int:
    parser = argparse.ArgumentParser(description="DA3 depth -> masked point cloud")
    parser.add_argument(
        "--data_root",
        default="/data/xje/datasets/brokenchairs180k/shapes",
        help="Root containing shape_xxxx folders (same as data/dataset.py)",
    )
    parser.add_argument(
        "--shape_filter",
        default=None,
        help="Process this shape_id; default = first shape with usable masks",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Limit the number of images processed within the shape",
    )
    parser.add_argument(
        "--model",
        default="depth-anything/DA3METRIC-LARGE",
        help="DA3 Hugging Face repo or preset name (e.g. da3metric-large)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--process_res", type=int, default=504)
    parser.add_argument(
        "--intrinsics_json",
        default=None,
        help="Optional JSON file with a 'K' field; RT/RT_ are ignored",
    )
    parser.add_argument(
        "--metric_scale",
        action="store_true",
        default=None,
        help="Apply focal*depth/300 metric conversion (auto for DA3Metric)",
    )
    parser.add_argument(
        "--no_metric_scale",
        action="store_true",
        help="Disable metric conversion even for DA3Metric",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="PLY path (default: <code_dir>/<shape_id>_points.ply)",
    )
    args = parser.parse_args()

    K = load_intrinsics(args)
    metric_scale = args.metric_scale
    if metric_scale is None:
        metric_scale = (
            "METRIC" in args.model.upper() and "NESTED" not in args.model.upper()
        )
    if args.no_metric_scale:
        metric_scale = False

    dataset = BrokenChairsDataset(args.data_root)
    groups: dict[str, list[int]] = {}
    for idx, sample in enumerate(dataset.samples):
        if sample["mask"] is not None:
            groups.setdefault(sample["shape_id"], []).append(idx)

    shape_ids = sorted(groups)
    if not shape_ids:
        print(f"ERROR: no images with masks found under {args.data_root}")
        return 1

    if args.shape_filter:
        shape_id = args.shape_filter
        if shape_id not in groups:
            print(
                f"ERROR: shape {shape_id} not found. Available: {shape_ids[:10]}"
            )
            return 1
    else:
        shape_id = shape_ids[0]

    indices = groups[shape_id]
    if args.max_images is not None:
        indices = indices[: args.max_images]

    print(
        f"Dataset: {len(dataset)} samples, {len(shape_ids)} shapes. "
        f"Processing shape {shape_id}: {len(indices)} images."
    )
    print(f"Model: {args.model} on {args.device}; metric scaling: {metric_scale}")
    print(f"Intrinsics K (only):\n{K}")

    model = build_model(args)
    all_points: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []

    for n, idx in enumerate(indices, start=1):
        item = dataset[idx]
        image_rgb = item["image"]
        mask = item["mask"]

        depth = infer_depth(model, image_rgb, args.process_res)
        depth = apply_metric_scale(depth, K, metric_scale)
        points, colors = depth_to_pointcloud(depth, mask, image_rgb, K)
        if len(points):
            all_points.append(points)
            all_colors.append(colors)
        image_path = dataset.samples[idx]["image"]
        print(f"  [{n}/{len(indices)}] {image_path}: {len(points)} points")
        sys.stdout.flush()

    if all_points:
        points = np.concatenate(all_points, axis=0)
        colors = np.concatenate(all_colors, axis=0)
    else:
        points = np.empty((0, 3), dtype=np.float64)
        colors = np.empty((0, 3), dtype=np.uint8)

    output = Path(args.output) if args.output else CODE_DIR / f"{shape_id}_points.ply"
    write_ply(output, points, colors)

    print(f"\nSaved {len(points)} points to {output}")
    if len(points):
        print(f"  X range: [{points[:, 0].min():.3f}, {points[:, 0].max():.3f}]")
        print(f"  Y range: [{points[:, 1].min():.3f}, {points[:, 1].max():.3f}]")
        print(f"  Z range: [{points[:, 2].min():.3f}, {points[:, 2].max():.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
