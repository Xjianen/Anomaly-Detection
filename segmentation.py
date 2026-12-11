# coding=utf-8
"""Segmentation / depth-preparation stage for the dual-depth anomaly detector.

Formerly the placeholder ``train.py`` of this repo.  Now it is stage 1 of the
dual-depth pipeline:

    stage 1 (this script): for every query image under
      ``<data_root>/images/<bucket>/render_<model>_..._<anomaly|normal>.png``
      run Depth Anything 3 (DA3) to predict a metric depth map, cut it by the
      SAM foreground mask, and save it next to the annotations:

          <data_root>/annotations/<bucket>/depth_query_<key>.png

      ``key`` = query filename minus the ``render_`` prefix (same convention as
      ``info_<key>.json`` / ``mask_new_<key>.png``).  Default format: uint16
      PNG with the depth in MILLIMETRES (0 = background) so the training
      loader can do metric scale alignment against the 3DGS reference depth
      (turbo pseudocolour, [2,5] metres).  ``--u8`` switches back to the
      legacy percentile-encoded uint8 format.

    stage 2 (train.py): dual-depth anomaly training / evaluation, see there.

Only DA3 depth is generated here.  The 3DGS-rendered reference depth views
under ``shapes/shape_<model>/reference/`` are produced upstream and consumed
directly by the training dataset.

Usage (server)::

    # all query images
    python segmentation.py --data-path /data/xje/datasets/brokenchairs180k

    # one shape only, useful for a smoke test
    python segmentation.py --data-path ... --shape_filter 1127

    # limit images processed, keep going on failures
    python segmentation.py --data-path ... --limit 50 --skip_errors

CLI examples (kept from the original file, SAM stage)::

    CUDA_VISIBLE_DEVICES=6 python -m segment.run_segmentation \
        --checkpoint checkpoints/sam_vit_h_4b8939.pth \
        --data_root /data/xje/datasets/brokenchairs180k/shapes \
        --shape_filter shape_1127
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

import depth as depth_mod  # noqa: E402  (repo-local DA3 helpers)

# Camera intrinsics of the Blender render (user-provided).  Only the focal is
# needed here, for the DA3 metric-scale conversion (focal * output / 300).
DEFAULT_K = depth_mod.DEFAULT_K


def query_key(filename: str) -> str:
    """render_1293_13834_2.5_260_30_5_anomaly.png -> 1293_13834_..._anomaly."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem[len("render_"):] if stem.startswith("render_") else stem


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    """Windows-safe PNG writer (cv2.imwrite fails on non-ASCII paths)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Could not encode PNG: {path}")
    encoded.tofile(str(path))


def load_sam_mask(data_root: str, bucket: str, key: str):
    """Foreground mask for a query key, or None.

    Resolution priority (same chain as the training dataset):
      1. shapes/shape_<model>/sam_mask/<same render filename> (stage-1 SAM run
         of this repo)
      2. annotations/<bucket>/mask_new_<key>.png fallback (binary anomaly
         region, coarser but always present)
    """
    candidates = []
    model_id = key.split("_")[0]
    render_name = f"render_{key}.png"
    candidates.append(os.path.join(
        data_root, "shapes", f"shape_{model_id}", "sam_mask", render_name))
    candidates.append(os.path.join(
        data_root, "annotations", bucket, f"mask_new_{key}.png"))
    for p in candidates:
        if os.path.exists(p):
            # cv2.imread fails on non-ASCII paths -> np.fromfile + imdecode
            buf = np.fromfile(p, dtype=np.uint8)
            if buf.size == 0:
                continue
            m = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if m is None:
                continue
            if m.ndim == 3:
                m = m.max(axis=-1)
            return (m > 0).astype(np.uint8) * 255
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: DA3 query-depth generation for dual-depth "
                    "anomaly detection")
    parser.add_argument("--data-path", type=str,
                        default="/data/xje/datasets/brokenchairs180k",
                        help="dataset root (images/, shapes/, annotations/)")
    parser.add_argument("--model", type=str, default="weights/DA3METRIC-LARGE",
                        help="DA3 model id or local checkpoint dir "
                             "(repo default: weights/DA3METRIC-LARGE)")
    parser.add_argument("--process_res", type=int, default=504,
                        help="DA3 processing resolution")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--shape_filter", type=str, default=None,
                        help="only process images of this model id "
                             "(e.g. 1127)")
    parser.add_argument("--bucket_filter", type=str, default=None,
                        help="only process this images/<bucket>/ folder")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after N images (0 = all)")
    parser.add_argument("--overwrite", action="store_true",
                        help="regenerate depth PNGs that already exist")
    parser.add_argument("--skip_errors", action="store_true",
                        help="log failures and continue instead of aborting")
    parser.add_argument("--no_mask", action="store_true",
                        help="skip SAM-mask filtering (keep full-frame depth)")
    parser.add_argument("--u8", action="store_true",
                        help="legacy output: percentile-encoded uint8 PNG "
                             "instead of uint16 millimetres")
    parser.add_argument("--intrinsics_json", type=str, default=None,
                        help="optional JSON with 'K' to replace DEFAULT_K")
    args = parser.parse_args()

    root = args.data_path
    query_paths = sorted(glob.glob(
        os.path.join(root, "images", "*", "render_*.png")))
    if args.shape_filter:
        query_paths = [
            p for p in query_paths
            if os.path.basename(p).split("_")[1] == args.shape_filter]
    if args.bucket_filter:
        query_paths = [
            p for p in query_paths
            if os.path.basename(os.path.dirname(p)) == args.bucket_filter]
    if not query_paths:
        print(f"[segmentation] no query images under {root}")
        return
    print(f"[segmentation] {len(query_paths)} query images to process")

    # ---- DA3 model -------------------------------------------------------
    # depth_mod.build_model expects .model / .device attributes only.
    ns = argparse.Namespace(model=args.model, device=args.device)
    print(f"[segmentation] loading DA3 model: {args.model}")
    model = depth_mod.build_model(ns)

    # intrinsics (K): only the focal matters, for metric scaling
    K = DEFAULT_K
    if args.intrinsics_json:
        with open(args.intrinsics_json, "r", encoding="utf-8") as fh:
            K = np.asarray(json.load(fh)["K"], dtype=np.float64)

    n_done = n_skip = n_fail = 0
    for img_path in query_paths:
        filename = os.path.basename(img_path)
        bucket = os.path.basename(os.path.dirname(img_path))
        key = query_key(filename)
        out_path = Path(root) / "annotations" / bucket / f"depth_query_{key}.png"

        if out_path.exists() and not args.overwrite:
            n_skip += 1
            continue

        try:
            # query RGB (np.fromfile + imdecode: non-ASCII safe)
            buf = np.fromfile(img_path, dtype=np.uint8)
            query_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if query_bgr is None:
                raise RuntimeError(f"could not read {img_path}")
            query_rgb = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2RGB)
            h, w = query_rgb.shape[:2]

            # DA3 predicted depth (metric via focal*depth/300)
            d, _ = depth_mod.infer_depth(model, query_rgb, args.process_res)
            d = depth_mod.apply_metric_scale(d, K, enabled=True)[0]
            if d.shape != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

            # foreground filtering with the SAM mask (background -> invalid)
            keep = np.ones((h, w), dtype=bool)
            if not args.no_mask:
                mask = load_sam_mask(root, bucket, key)
                if mask is not None:
                    if mask.shape != (h, w):
                        mask = cv2.resize(
                            mask, (w, h), interpolation=cv2.INTER_NEAREST)
                    keep = mask > 0
                else:
                    print(f"  [warn] no SAM mask for {key}; keeping full frame")

            # Metric storage: uint16 millimetres (0 = background) so the
            # training loader can align scales in the METRIC domain against
            # the 3DGS reference (turbo, [2,5] m).  --u8 keeps the legacy
            # percentile-encoded uint8 format for quick visual checks.
            d_masked = np.where(keep & (d > 0), d, 0.0)
            valid = d_masked > 0
            if not valid.any():
                raise RuntimeError("empty depth after mask filtering")
            if args.u8:
                lo, hi = np.percentile(d_masked[valid], [2.0, 98.0])
                if hi <= lo:
                    hi = lo + 1e-6
                norm = np.clip((d_masked - lo) / (hi - lo), 0.0, 1.0)
                out_img = (norm * 255.0).astype(np.uint8)
            else:
                mm = np.clip(np.rint(d_masked * 1000.0), 0, 65535)
                out_img = mm.astype(np.uint16)

            imwrite_unicode(out_path, out_img)
            n_done += 1
            if (n_done % 50) == 0:
                print(f"  [{n_done}] {bucket}/{filename}")
        except Exception as exc:  # noqa: BLE001
            n_fail += 1
            if args.skip_errors:
                print(f"  [fail] {img_path}: {exc}")
                continue
            raise

        if args.limit and n_done >= args.limit:
            break

    print(f"[segmentation] done: {n_done} written, {n_skip} skipped "
          f"(existing), {n_fail} failed")


if __name__ == "__main__":
    main()
