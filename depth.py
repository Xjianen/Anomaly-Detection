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

Run from this repo (one PLY + one depth PNG per query image, all in tmp/)::

    python depth.py
    python depth.py --shape_filter shape_1127 --max_images 10

Denoise and re-render an EXISTING PLY (no DA3 / no GPU needed)::

    python depth.py --ply /path/to/foo_points.ply

Each query image gets its own ``<shape_id>_<image_stem>_points.ply`` and
``<shape_id>_<image_stem>_depth.png`` (near = red, far = blue) under
``<code_dir>/tmp/`` (or ``--output_dir``).  No merged point cloud is written.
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
    max_dist_to_core: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Remove points that are far away from the dominant object component.

    The old implementation only dropped components with fewer than
    ``min_cluster_voxels`` voxels.  That leaves large-but-distant floating
    clusters (e.g. depth spikes at z=3.4 or z=6.1) untouched.  Here the
    largest 3D connected component is taken as the object "core" and every
    point farther than ``max_dist_to_core`` from that core (measured with a
    KD-tree, in point-coordinate units) is removed, no matter how large its
    own cluster is.

    Small components that sit right on the core are kept, so thin chair legs
    and other tiny but attached parts are not lost.  If no core can be found,
    nothing is removed.

    Returns:
        keep: boolean array, True for points to retain.
        info: statistics for logging.
    """
    if len(points) == 0:
        return np.zeros(0, dtype=bool), {"removed_points": 0, "core_points": 0}

    try:
        from scipy import ndimage
        from scipy.spatial import cKDTree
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
    point_labels = labels[tuple(idx.T)]
    counts = np.bincount(point_labels)
    counts[0] = 0  # background
    if counts.max(initial=0) == 0:
        return np.ones(len(points), dtype=bool), {
            "removed_points": 0,
            "core_points": len(points),
            "components": 0,
        }

    core_label = int(np.argmax(counts))
    core = points[point_labels == core_label]
    tree = cKDTree(core)
    dist, _ = tree.query(points, k=1)

    # A point is kept when it is close to the object core.  Small components
    # within a fraction of the threshold are treated as part of the object.
    near_core = float(max_dist_to_core) * 0.2
    component_sizes = np.bincount(point_labels)
    is_substantial = component_sizes[point_labels] >= min_cluster_voxels
    keep = (dist <= max_dist_to_core) & (is_substantial | (dist <= near_core))
    if not keep.any():
        # Never delete the whole object.
        keep = point_labels == core_label

    info = {
        "components": int(n_components),
        "core_points": int(len(core)),
        "kept_components": int(len(np.unique(point_labels[keep]))),
        "removed_points": int((~keep).sum()),
        "removed_far": int(((dist > max_dist_to_core) & ~is_substantial).sum()),
        "max_core_dist_kept": float(dist[keep].max()) if keep.any() else 0.0,
    }
    return keep, info


def render_depth_from_pointcloud(
    points: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int],
    auto_expand: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise a point cloud into a depth map with the given intrinsics.

    Each point (X, Y, Z) is projected back to pixel (u, v) with K; when
    several points land in one pixel the nearest one (smallest Z) wins.
    This makes the PNG exactly correspond to the denoised PLY.

    When a projected point falls outside ``image_size`` the canvas is
    automatically expanded to contain every point (plus a small margin), so
    an existing PLY is never silently cropped even if its scale differs from
    the nominal K-based image size.  Set ``auto_expand=False`` to clip.

    Returns:
        depth: (H, W) float depth map (0 where no point projects).
        valid: (H, W) boolean mask of pixels with a projected point.
    """
    h, w = image_size
    depth = np.zeros((h, w), dtype=np.float64)
    valid = np.zeros((h, w), dtype=bool)
    if len(points) == 0:
        return depth, valid

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    z = points[:, 2]
    ok = np.isfinite(z) & (z > 0)
    if not ok.any():
        return depth, valid

    u = np.rint(fx * points[ok, 0] / z[ok] + cx).astype(np.int64)
    v = np.rint(fy * points[ok, 1] / z[ok] + cy).astype(np.int64)

    if auto_expand:
        margin = 0.02
        u0, u1 = int(u.min()), int(u.max())
        v0, v1 = int(v.min()), int(v.max())
        off_u, off_v = 0, 0
        if u0 < 0 or v0 < 0:
            off_u, off_v = max(0, -u0), max(0, -v0)
            u, v = u + off_u, v + off_v
            u0, u1, v0, v1 = 0, int(u.max()), 0, int(v.max())
        need_w, need_h = u1 + 1, v1 + 1
        if need_w > w or need_h > h:
            w, h = int(np.ceil(need_w * (1 + margin))), int(
                np.ceil(need_h * (1 + margin))
            )
        depth = np.zeros((h, w), dtype=np.float64)
        valid = np.zeros((h, w), dtype=bool)

    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, zz = u[inside], v[inside], z[ok][inside]
    if not len(zz):
        return depth, valid

    flat = v * w + u
    order = np.lexsort((zz, flat))  # nearest Z first for each pixel
    flat, zz = flat[order], zz[order]
    first = np.r_[True, flat[1:] != flat[:-1]]
    depth_flat = np.zeros(h * w, dtype=np.float64)
    depth_flat[flat[first]] = zz[first]
    depth = depth_flat.reshape(h, w)
    valid = depth > 0
    return depth, valid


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
    rows = np.concatenate([points, colors.astype(np.float64)], axis=1)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(header)
        np.savetxt(fh, rows, fmt="%.6f %.6f %.6f %d %d %d")


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an ASCII PLY with x/y/z and optional RGB columns."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header_end = lines.index("end_header")
    header = lines[: header_end + 1]
    n_vertices = int(
        next(line.split()[2] for line in header if line.startswith("element vertex"))
    )
    data = np.loadtxt(lines[header_end + 1 : header_end + 1 + n_vertices])
    if data.size == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)
    if data.ndim == 1:
        data = data[None]
    points = data[:, :3]
    if data.shape[1] >= 6:
        colors = np.clip(data[:, 3:6], 0, 255).astype(np.uint8)
    else:
        colors = np.full((len(points), 3), 255, dtype=np.uint8)
    return points, colors


def unique_path(directory: Path, name: str) -> Path:
    """Return a non-colliding path inside ``directory`` for ``name``."""
    candidate = directory / name
    if not candidate.exists():
        return candidate
    stem, suffix = Path(name).stem, Path(name).suffix
    i = 2
    while (directory / f"{stem}_{i}{suffix}").exists():
        i += 1
    return directory / f"{stem}_{i}{suffix}"


def process_one_image(
    points: np.ndarray,
    colors: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int],
    output_dir: Path,
    basename: str,
    args: argparse.Namespace,
) -> str:
    """Denoise one point cloud and write its PLY + depth PNG into tmp/."""
    denoise_info = {}
    if not args.no_denoise and len(points):
        keep, denoise_info = remove_isolated_points(
            points, args.voxel_size, args.min_cluster_voxels,
            args.max_dist_to_core,
        )
        points, colors = points[keep], colors[keep]

    # Avoid doubled suffixes such as "foo_points_points.ply" when the input
    # stem already ends in "_points".
    stem = basename[:-7] if basename.endswith("_points") else basename
    ply_path = unique_path(output_dir, f"{stem}_points.ply")
    write_ply(ply_path, points, colors)

    depth_msg = ""
    if not args.no_depth_image:
        depth, valid = render_depth_from_pointcloud(points, K, image_size)
        png_path = unique_path(output_dir, f"{stem}_depth.png")
        colorize_depth(depth, valid, png_path)
        depth_msg = f", depth -> {png_path}"

    removed = denoise_info.get("removed_points", 0)
    print(
        f"  {basename}: {len(points)} points "
        f"({removed} isolated removed) -> {ply_path}{depth_msg}"
    )
    sys.stdout.flush()
    return depth_msg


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
        default=str(CODE_DIR / "tmp"),
        help="Directory for per-image PLY/PNG files (default: <code_dir>/tmp)",
    )
    parser.add_argument(
        "--ply",
        default=None,
        help="Denoise an existing ASCII PLY and render its depth PNG (no DA3)",
    )
    parser.add_argument(
        "--image_size",
        default=None,
        help="WxH for --ply depth rendering (default: 2*cx x 2*cy from K)",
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
        "--max_dist_to_core",
        type=float,
        default=0.5,
        help="Remove points farther than this distance from the object core",
    )
    parser.add_argument(
        "--no_depth_image",
        action="store_true",
        help="Do not write the colour-coded depth PNG",
    )
    args = parser.parse_args()

    K = load_intrinsics(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Mode 1: denoise + render an existing PLY (no DA3 needed) ---
    if args.ply:
        points, colors = read_ply(Path(args.ply))
        if args.image_size:
            w, h = (int(v) for v in args.image_size.lower().split("x"))
        else:
            w = int(round(2 * K[0, 2]))
            h = int(round(2 * K[1, 2]))
        print(
            f"PLY mode: {args.ply} ({len(points)} points); "
            f"image size {w}x{h}; K (only):\n{K}"
        )
        process_one_image(
            points, colors, K, (h, w), output_dir, Path(args.ply).stem, args
        )
        print(f"\nDone. Outputs in {output_dir}")
        return 0

    # --- Mode 2: run DA3 on one shape of the dataset ---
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
    print(f"Outputs (one PLY + one PNG per image) in {output_dir}")

    model = build_model(args)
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
        points, colors, _, _ = depth_to_pointcloud(depth, mask, image_rgb, K)

        image_path = dataset.samples[idx]["image"]
        basename = f"{shape_id}_{Path(image_path).stem}"
        process_one_image(
            points, colors, K, mask.shape[:2], output_dir, basename, args
        )
        total_points += len(points)

    print(
        f"\nSaved {len(indices)} independent PLY files "
        f"({total_points} points total) to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
