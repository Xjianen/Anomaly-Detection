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

Each image gets its own PLY in the code directory, named
``<shape_id>_<image_stem>_points.ply``, plus a colour-coded depth PNG named
``<shape_id>_<image_stem>_depth.png`` (near = red, far = blue).  Isolated
point clusters are removed with a 3D voxel connected-component filter before
both outputs are written.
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-project masked pixels to camera coordinates.

    Args:
        depth: (H_d, W_d) depth map, possibly at DA3's processed resolution.
        mask: (H, W) foreground mask; only non-zero pixels are kept.
        image_rgb: (H, W, 3) uint8 image, used for point colours.
        K: (3, 3) camera intrinsics.

    Returns:
        points: (N, 3) float array in camera coordinates (X, Y, Z).
        colors: (N, 3) uint8 RGB colours.
        ys, xs: pixel rows/columns of the points, for the depth image.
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
    return points, colors, ys, xs


def remove_isolated_points(
    points: np.ndarray,
    voxel_size: float = 0.02,
    min_cluster_voxels: int = 20,
) -> tuple[np.ndarray, dict]:
    """Keep only 3D voxel components large enough to be part of the object.

    Points are bucketed into a 3D grid and 26-connected components are
    labelled.  Components smaller than ``min_cluster_voxels`` are treated as
    isolated noise.  If no component reaches the threshold, the largest one
    is kept so that a small object is never removed entirely.

    ``voxel_size`` is in the same units as the point coordinates (metres when
    metric scaling is enabled).

    Returns:
        keep: boolean array, True for points to retain.
        info: statistics for logging.
    """
    if len(points) == 0:
        return np.zeros(0, dtype=bool), {"components": 0, "kept_components": 0}

    try:
        from scipy import ndimage
    except ImportError as exc:  # pragma: no cover - depends on server env
        raise RuntimeError(
            "Denoising needs scipy: pip install scipy (or use --no_denoise)"
        ) from exc

    origin = points.min(axis=0)
    idx = np.floor((points - origin) / voxel_size).astype(np.int64)
    shape = tuple(int(v) + 1 for v in idx.max(axis=0))
    grid = np.zeros(shape, dtype=bool)
    grid[tuple(idx.T)] = True

    labels, n_components = ndimage.label(
        grid, structure=np.ones((3, 3, 3), dtype=bool)
    )
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # background
    keep_voxel = sizes >= min_cluster_voxels
    if not keep_voxel.any():
        keep_voxel[int(np.argmax(sizes))] = True

    point_labels = labels[tuple(idx.T)]
    keep = keep_voxel[point_labels]
    info = {
        "components": int(n_components),
        "kept_components": int(keep_voxel.sum()),
        "removed_points": int((~keep).sum()),
    }
    return keep, info


def colorize_depth(
    depth: np.ndarray,
    keep_mask: np.ndarray,
    path: Path,
    lower_pct: float = 2.0,
    upper_pct: float = 98.0,
) -> None:
    """Write a depth PNG: near = red, far = blue; discarded pixels = black."""
    h, w = depth.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    valid = keep_mask & np.isfinite(depth) & (depth > 0)
    if valid.any():
        d = depth[valid]
        lo, hi = np.percentile(d, [lower_pct, upper_pct])
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1e-6
        norm = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
        # JET: 0=blue, 255=red -> invert so near depth maps to red.
        jet_bgr = cv2.applyColorMap(
            (255.0 * (1.0 - norm)).astype(np.uint8), cv2.COLORMAP_JET
        )
        jet_rgb = jet_bgr.reshape(-1, 3)[:, ::-1]  # BGR -> RGB
        out[valid] = jet_rgb
    path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite silently fails on non-ASCII paths on Windows; imencode+tofile works.
    ok, encoded = cv2.imencode(".png", out[:, :, ::-1])  # RGB -> BGR
    if not ok:
        raise RuntimeError(f"Could not encode depth PNG: {path}")
    encoded.tofile(str(path))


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
        "--output_dir",
        default=str(CODE_DIR),
        help="Directory for per-image PLY/PNG files (default: code directory)",
    )
    parser.add_argument(
        "--no_denoise",
        action="store_true",
        help="Do not remove isolated point clusters",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.02,
        help="3D voxel size for denoising, in point-coordinate units",
    )
    parser.add_argument(
        "--min_cluster_voxels",
        type=int,
        default=20,
        help="Components with fewer voxels are considered isolated noise",
    )
    parser.add_argument(
        "--no_depth_image",
        action="store_true",
        help="Do not write the colour-coded depth PNG",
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
    output_dir = Path(args.output_dir)
    used_names: set[str] = set()
    total_points = 0

    for n, idx in enumerate(indices, start=1):
        item = dataset[idx]
        image_rgb = item["image"]
        mask = item["mask"]

        depth = infer_depth(model, image_rgb, args.process_res)
        depth = apply_metric_scale(depth, K, metric_scale)
        if depth.shape != mask.shape[:2]:
            depth = cv2.resize(
                depth,
                (mask.shape[1], mask.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        points, colors, ys, xs = depth_to_pointcloud(depth, mask, image_rgb, K)

        denoise_info = {}
        if not args.no_denoise and len(points):
            keep, denoise_info = remove_isolated_points(
                points, args.voxel_size, args.min_cluster_voxels
            )
            points, colors = points[keep], colors[keep]
            # Apply the same point filter to the depth image pixels.
            point_mask = np.zeros(mask.shape[:2], dtype=bool)
            point_mask[ys[keep], xs[keep]] = True
        else:
            point_mask = np.zeros(mask.shape[:2], dtype=bool)
            point_mask[ys, xs] = True

        image_path = dataset.samples[idx]["image"]
        stem = Path(image_path).stem
        name = f"{shape_id}_{stem}_points.ply"
        if name in used_names:  # avoid overwriting duplicate image stems
            name = f"{shape_id}_{stem}_{n}_points.ply"
        used_names.add(name)
        output = output_dir / name
        write_ply(output, points, colors)
        total_points += len(points)

        if not args.no_depth_image:
            depth_png = output_dir / f"{shape_id}_{stem}_depth.png"
            colorize_depth(depth, point_mask, depth_png)
            depth_msg = f", depth -> {depth_png}"
        else:
            depth_msg = ""

        removed = denoise_info.get("removed_points", 0)
        print(
            f"  [{n}/{len(indices)}] {image_path}: {len(points)} points "
            f"({removed} isolated removed) -> {output}{depth_msg}"
        )
        sys.stdout.flush()

    print(
        f"\nSaved {len(indices)} PLY files ({total_points} points total) "
        f"to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
