"""Depth Anything 3 (DA3) depth -> masked point cloud + RGB-aligned depth PNG.

Phase 2 prototype: process ONE shape from ``data/dataset.py``.  For every
``shape_xxxx/images/*.png`` the ``BrokenChairsDataset`` supplies the RGB image
and its ``sam_mask/*.png`` foreground mask.  DA3 predicts depth **and** a
camera pose; the depth is resampled to the source image size, pixels outside
the mask are discarded, and the remaining pixels are back-projected with the
camera intrinsics K only (RT/RT_ from a JSON are never used as input poses).

Camera-pose convention (IMPORTANT): DA3's ``prediction.extrinsics`` is a
**world-to-camera (w2c)** matrix.  We invert it once to obtain c2w and use the
single convention ``c2w = [R | t], p_world = R @ p_cam + t`` everywhere.

Per query image we write, into ``<code_dir>/tmp/`` (or --output_dir):

* ``<stem>_points.ply`` — one independent PLY per image, in the world frame,
  with mask-filtered and de-noised (isolated-point-removed) points.
* ``<stem>_depth.png``  — a depth image rendered from those same points through
  the query camera (``--render_view original``, the default).  Because the
  points were back-projected from this RGB image with K, projecting them back
  with K lands on the exact same pixel grid: the PNG is **pixel-aligned with
  the query RGB image**, and no auto-expansion shifts the canvas.

Setup (on the GPU server)::

    git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
    cd Depth-Anything-3
    pip install "xformers" "torch>=2" torchvision
    pip install -e .                      # installs the depth_anything_3 package
    # If Hugging Face is unreachable:
    # export HF_ENDPOINT=https://hf-mirror.com

Run from this repo::

    python depth.py                                   # first shape, aligned depth
    python depth.py --shape_filter shape_1127 --max_images 10
    python depth.py --render_view bird                # optional NEW viewpoint

Denoise and re-render an EXISTING PLY (no DA3 / no GPU needed)::

    python depth.py --ply /path/to/foo_points.ply
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from data.dataset import BrokenChairsDataset

CODE_DIR = Path(__file__).resolve().parent

# Camera intrinsics provided by the user.  Only K is used for backprojection;
# RT / RT_ from an intrinsics JSON are deliberately ignored as input poses.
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


def as_4x4(extrinsics, name: str = "extrinsics") -> np.ndarray:
    """Normalise a (3,4)/(4,4)/(N,4,4) extrinsic matrix to a 4x4 array."""
    ext = np.asarray(extrinsics, dtype=np.float64)
    if ext.ndim == 3:
        ext = ext[0]
    if ext.shape == (3, 4):
        ext = np.vstack([ext, np.array([[0.0, 0.0, 0.0, 1.0]])])
    if ext.shape != (4, 4):
        raise ValueError(f"{name} must be 3x4 or 4x4, got {ext.shape}")
    return ext


def infer_depth(
    model, image_rgb: np.ndarray, process_res: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(depth_map, c2w)`` for one RGB image.

    DA3's ``prediction.extrinsics`` is a world-to-camera (w2c) matrix (see
    ``utils/export/glb.py``: ``c2w = np.linalg.inv(ext_w2c)``).  We invert it
    here so every other function in this file uses ONE convention: c2w with
    ``p_world = R @ p_cam + t``.  Model stubs without extrinsics yield None
    (identity c2w downstream).
    """
    prediction = model.inference([image_rgb], process_res=process_res)
    depth = np.asarray(prediction.depth)
    if depth.ndim == 3:
        depth = depth[0]
    c2w = None
    ext = getattr(prediction, "extrinsics", None)
    if ext is not None and np.asarray(ext).size:
        w2c = as_4x4(ext, "prediction.extrinsics (w2c)")
        c2w = np.linalg.inv(w2c)
    return depth.astype(np.float64), c2w


def apply_metric_scale(
    depth: np.ndarray, K: np.ndarray, enabled: bool
) -> tuple[np.ndarray, float]:
    """Convert DA3Metric output to metric depth: focal * output / 300.

    The focal length comes from K only; no extrinsics are involved.  Returns
    the depth and the multiplicative factor, which is also applied to the
    c2w translation so depth and pose stay in the same scale.
    """
    if not enabled:
        return depth, 1.0
    focal = 0.5 * (K[0, 0] + K[1, 1])
    factor = focal / 300.0
    return depth * factor, factor


def depth_to_pointcloud(
    depth: np.ndarray,
    mask: np.ndarray,
    image_rgb: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-project masked pixels to camera coordinates (x=right, y=down, z=fwd)."""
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


# ---------------------------------------------------------------------------
# Extrinsics / world-frame helpers (single convention: c2w, camera looks +Z)
# ---------------------------------------------------------------------------

def camera_to_world(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """p_world = R @ p_camera + t, with ``c2w = [R | t]``."""
    c2w = as_4x4(c2w)
    return points @ c2w[:3, :3].T + c2w[:3, 3]


def world_to_camera(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Inverse of :func:`camera_to_world` (R is orthonormal)."""
    c2w = as_4x4(c2w)
    return (points - c2w[:3, 3]) @ c2w[:3, :3]


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else None


def look_at_c2w(
    eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray
) -> np.ndarray:
    """Build a camera-to-world matrix (right-handed, camera looks along +Z)."""
    forward = _unit(np.asarray(target) - np.asarray(eye))
    if forward is None:
        raise ValueError("look_at_c2w: eye and target coincide")
    right = _unit(np.cross(np.asarray(up_hint, dtype=float), forward))
    if right is None:
        for alt in (np.array([1.0, 0, 0]), np.array([0, 0, 1.0])):
            right = _unit(np.cross(alt, forward))
            if right is not None:
                break
    if right is None:
        raise ValueError("look_at_c2w: could not build a camera basis")
    down_or_up = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = down_or_up
    c2w[:3, 2] = forward
    c2w[:3, 3] = np.asarray(eye, dtype=float)
    return c2w


def build_render_pose(
    view: str,
    world_points: np.ndarray,
    predicted_c2w: np.ndarray | None,
    K: np.ndarray,
    custom_json: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (c2w, intrinsics) of the camera used to render the depth PNG.

    ``original`` (default) reuses the query camera pose, so the PNG is aligned
    with the query RGB image.  ``bird`` / ``front`` build a NEW viewpoint
    relative to the predicted camera (opt-in only).  ``custom`` loads a JSON
    with ``c2w`` and optional ``K``.
    """
    predicted_c2w = as_4x4(predicted_c2w) if predicted_c2w is not None else np.eye(4)

    if view == "custom":
        if not custom_json:
            raise ValueError("--render_view custom needs --render_pose_json")
        with open(custom_json, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        pose = as_4x4(payload["c2w"], "render_pose_json.c2w")
        K_render = (
            np.asarray(payload["K"], dtype=np.float64) if "K" in payload else K.copy()
        )
        return pose, K_render

    if view == "original":
        return predicted_c2w.copy(), K.copy()

    if view not in ("bird", "front"):
        raise ValueError(f"unknown --render_view {view!r}")

    if len(world_points) == 0:
        return predicted_c2w.copy(), K.copy()

    center = np.median(world_points, axis=0)
    radius = float(np.linalg.norm(world_points - center, axis=1).max())
    if radius < 1e-6:
        radius = 1.0
    dist = 2.5 * radius

    R = predicted_c2w[:3, :3]
    cam_up = _unit(-R[:, 1])       # camera local up = -Y (image y points down)
    cam_fwd = _unit(R[:, 2])       # camera local forward = +Z
    if cam_up is None or cam_fwd is None:
        cam_up, cam_fwd = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

    if view == "bird":
        eye = center + cam_up * dist
        up_hint = cam_fwd
    else:  # front
        eye = center + cam_fwd * dist
        up_hint = cam_up
    return look_at_c2w(eye, center, up_hint), K.copy()


def render_depth_from_world(
    world_points: np.ndarray,
    c2w: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int],
    auto_expand: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a depth PNG from ``world_points`` through camera ``c2w``.

    The world points are mapped back to that camera with ``world_to_camera``
    and projected with K.  With ``c2w`` = the query camera and
    ``auto_expand=False`` at the original image size, the output is pixel-
    aligned with the query RGB image.
    """
    cam_points = world_to_camera(world_points, c2w)
    return render_depth_from_pointcloud(cam_points, K, image_size, auto_expand=auto_expand)


def remove_isolated_points(
    points: np.ndarray,
    voxel_size: float = 0.02,
    min_cluster_voxels: int = 20,
    max_dist_to_core: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Drop points far from the dominant object component.

    The largest 3D voxel connected component is the object core; points
    farther than ``max_dist_to_core`` from it (KD-tree nearest distance) are
    removed regardless of their own cluster size.  Small parts near the core
    are kept.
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
    counts[0] = 0
    if counts.max(initial=0) == 0:
        return np.ones(len(points), dtype=bool), {
            "removed_points": 0,
            "core_points": len(points),
            "components": 0,
        }

    core_label = int(np.argmax(counts))
    core = points[point_labels == core_label]
    dist, _ = cKDTree(core).query(points, k=1)

    near_core = float(max_dist_to_core) * 0.2
    component_sizes = np.bincount(point_labels)
    is_substantial = component_sizes[point_labels] >= min_cluster_voxels
    keep = (dist <= max_dist_to_core) & (is_substantial | (dist <= near_core))
    if not keep.any():
        keep = point_labels == core_label  # never delete the whole object

    return keep, {
        "components": int(n_components),
        "core_points": int(len(core)),
        "removed_points": int((~keep).sum()),
        "max_core_dist_kept": float(dist[keep].max()) if keep.any() else 0.0,
    }


def render_depth_from_pointcloud(
    points: np.ndarray,
    K: np.ndarray,
    image_size: tuple[int, int],
    auto_expand: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise camera-frame points into a depth map via K (nearest Z wins).

    ``auto_expand=False`` (the default and the aligned path) keeps the exact
    ``image_size`` canvas so the PNG stays on the query image's pixel grid.
    Set it True only when rendering a NEW viewpoint and no cropping is wanted.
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
        u0, u1 = int(u.min()), int(u.max())
        v0, v1 = int(v.min()), int(v.max())
        if u0 < 0 or v0 < 0:
            off_u, off_v = max(0, -u0), max(0, -v0)
            u, v = u + off_u, v + off_v
            u1, v1 = int(u.max()), int(v.max())
        need_w, need_h = u1 + 1, v1 + 1
        if need_w > w or need_h > h:
            w, h = int(np.ceil(need_w * 1.02)), int(np.ceil(need_h * 1.02))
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
    return depth, depth > 0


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
        jet_bgr = cv2.applyColorMap(
            (255.0 * (1.0 - norm)).astype(np.uint8), cv2.COLORMAP_JET
        )
        out[valid] = jet_bgr.reshape(-1, 3)[:, ::-1]  # BGR -> RGB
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
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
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
    colors = (
        np.clip(data[:, 3:6], 0, 255).astype(np.uint8)
        if data.shape[1] >= 6
        else np.full((len(points), 3), 255, dtype=np.uint8)
    )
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
    c2w: np.ndarray | None = None,
    pose_scale: float = 1.0,
    model_depth: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> None:
    """World-frame PLY (masked + de-noised) + depth PNG from the query camera."""
    c2w = as_4x4(c2w) if c2w is not None else np.eye(4)
    c2w = c2w.copy()
    c2w[:3, 3] *= pose_scale  # keep pose in the same scale as metric depth

    world_points = camera_to_world(points, c2w) if not args.no_world else points.copy()

    if not args.no_denoise and len(world_points):
        keep, info = remove_isolated_points(
            world_points, args.voxel_size, args.min_cluster_voxels,
            args.max_dist_to_core,
        )
        world_points, colors = world_points[keep], colors[keep]
    else:
        info = {}

    stem = basename[:-7] if basename.endswith("_points") else basename
    ply_path = unique_path(output_dir, f"{stem}_points.ply")
    write_ply(ply_path, world_points, colors)

    depth_msg = ""
    depth_tag = ""
    if not args.no_depth_image:
        png_path = unique_path(output_dir, f"{stem}_depth.png")
        if (
            getattr(args, "depth_source", "render") == "model"
            and model_depth is not None
            and mask is not None
        ):
            # Optional: DA3's own depth at the source view (no pose involved).
            aligned = model_depth
            if aligned.shape[:2] != mask.shape[:2]:
                aligned = cv2.resize(
                    aligned, (mask.shape[1], mask.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            colorize_depth(aligned, mask > 0, png_path)
            depth_tag = "DA3 depth (RGB-aligned)"
        else:
            render_pose, K_render = build_render_pose(
                args.render_view, world_points, c2w, K, args.render_pose_json
            )
            aligned_view = args.render_view == "original"
            depth, valid = render_depth_from_world(
                world_points, render_pose, K_render, image_size,
                auto_expand=not aligned_view,
            )
            colorize_depth(depth, valid, png_path)
            depth_tag = (
                "original view (RGB-aligned)" if aligned_view
                else f"{args.render_view} view (new viewpoint)"
            )
        depth_msg = f", depth -> {png_path}"

    print(
        f"  {basename}: {len(world_points)} points "
        f"({info.get('removed_points', 0)} isolated removed) "
        f"[{depth_tag or args.render_view}] -> {ply_path}{depth_msg}"
    )
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="DA3 depth -> masked world point cloud")
    parser.add_argument(
        "--data_root",
        default="/data/xje/datasets/brokenchairs180k/shapes",
        help="Root containing shape_xxxx folders (same as data/dataset.py)",
    )
    parser.add_argument(
        "--shape_filter", default=None,
        help="Process this shape_id; default = first shape with usable masks",
    )
    parser.add_argument(
        "--max_images", type=int, default=None,
        help="Limit the number of images processed within the shape",
    )
    parser.add_argument(
        "--model", default="weights/DA3METRIC-LARGE",
        help="DA3 Hugging Face repo or preset name (e.g. da3metric-large)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--process_res", type=int, default=504)
    parser.add_argument(
        "--intrinsics_json", default=None,
        help="Optional JSON with a 'K' field; RT/RT_ in the JSON are ignored",
    )
    parser.add_argument(
        "--metric_scale", action="store_true", default=None,
        help="Apply focal*depth/300 metric conversion (auto for DA3Metric)",
    )
    parser.add_argument(
        "--no_metric_scale", action="store_true",
        help="Disable metric conversion even for DA3Metric",
    )
    parser.add_argument(
        "--output_dir", default=str(CODE_DIR / "tmp"),
        help="Directory for per-image PLY/PNG files (default: <code_dir>/tmp)",
    )
    parser.add_argument(
        "--ply", default=None,
        help="Denoise an existing ASCII PLY and render its depth PNG (no DA3)",
    )
    parser.add_argument(
        "--image_size", default=None,
        help="WxH for --ply depth rendering (default: 2*cx x 2*cy from K)",
    )
    parser.add_argument(
        "--depth_source", default="render", choices=["render", "model"],
        help="Depth PNG source: 'render' (default) = rasterise the point cloud "
             "through --render_view (use 'original' for RGB alignment); "
             "'model' = DA3's raw depth map masked by SAM",
    )
    parser.add_argument(
        "--render_view", default="original",
        choices=["original", "bird", "front", "custom"],
        help="Camera pose for the rendered depth PNG (default: original = query "
             "camera, pixel-aligned with RGB). bird/front/custom are NEW views.",
    )
    parser.add_argument(
        "--render_pose_json", default=None,
        help="JSON with 'c2w' (and optional 'K') for --render_view custom",
    )
    parser.add_argument(
        "--input_c2w_json", default=None,
        help="For --ply: JSON with 'c2w' to convert the input camera-frame PLY "
             "into world coordinates before denoising/rendering",
    )
    parser.add_argument(
        "--no_world", action="store_true",
        help="Keep points in the camera frame instead of applying predicted c2w",
    )
    parser.add_argument(
        "--no_denoise", action="store_true", help="Do not remove isolated points",
    )
    parser.add_argument(
        "--voxel_size", type=float, default=0.02,
        help="3D voxel size for denoising, in point-coordinate units",
    )
    parser.add_argument(
        "--min_cluster_voxels", type=int, default=20,
        help="Components with fewer voxels are considered isolated noise",
    )
    parser.add_argument(
        "--max_dist_to_core", type=float, default=0.5,
        help="Remove points farther than this distance from the object core",
    )
    parser.add_argument(
        "--no_depth_image", action="store_true", help="Do not write the depth PNG",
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
            w, h = int(round(2 * K[0, 2])), int(round(2 * K[1, 2]))
        input_c2w = None
        if args.input_c2w_json:
            with open(args.input_c2w_json, "r", encoding="utf-8") as fh:
                input_c2w = as_4x4(json.load(fh)["c2w"], "input_c2w_json.c2w")
        print(
            f"PLY mode: {args.ply} ({len(points)} points); "
            f"image size {w}x{h}; input c2w: "
            f"{'provided' if input_c2w is not None else 'identity'}; K (only):\n{K}"
        )
        process_one_image(
            points, colors, K, (h, w), output_dir, Path(args.ply).stem, args,
            c2w=input_c2w,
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
            print(f"ERROR: shape {shape_id} not found. Available: {shape_ids[:10]}")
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
    print(f"Intrinsics K (only, for backprojection):\n{K}")
    depth_desc = (
        "DA3 model depth (RGB-aligned)" if args.depth_source == "model"
        else f"point cloud, {args.render_view} view"
        + (" (RGB-aligned)" if args.render_view == "original" else " (new view)")
    )
    print(f"Depth PNG source: {depth_desc}; outputs in {output_dir}")

    model = build_model(args)

    for n, idx in enumerate(indices, start=1):
        item = dataset[idx]
        image_rgb, mask = item["image"], item["mask"]

        depth, c2w = infer_depth(model, image_rgb, args.process_res)
        depth, pose_scale = apply_metric_scale(depth, K, metric_scale)
        if depth.shape != mask.shape[:2]:
            depth = cv2.resize(
                depth, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        points, colors, _, _ = depth_to_pointcloud(depth, mask, image_rgb, K)

        image_path = dataset.samples[idx]["image"]
        basename = f"{shape_id}_{Path(image_path).stem}"
        print(f"  [{n}/{len(indices)}] {image_path}")
        process_one_image(
            points, colors, K, mask.shape[:2], output_dir, basename, args,
            c2w=c2w, pose_scale=pose_scale, model_depth=depth, mask=mask,
        )

    print(f"\nDone. {len(indices)} independent PLY files in {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# CUDA_VISIBLE_DEVICES=7 python depth.py --shape_filter shape_1127 --max_images 10
# CUDA_VISIBLE_DEVICES=7 python depth.py --shape_filter shape_1127 --max_images 10
