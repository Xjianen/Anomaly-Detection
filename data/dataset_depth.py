# coding=utf-8
"""Dual-depth dataset for BrokenChairs180k anomaly detection.

Unified-modality variant of the PTAD_v2 dataset: BOTH the reference and the
query inputs are depth images, so the shared-backbone comparison is no longer
cross-modal (depth pseudocolor vs RGB) but same-modality (depth vs depth).

    reference : 3DGS/Blender-rendered depth view (upstream, saved as a
                grayscale/RGB image under shapes/shape_<model>/reference/)
    query     : DA3-predicted depth (stage 1, segmentation.py, saved as
                annotations/<bucket>/depth_query_<key>.png)

Scale mismatch and how it is handled
------------------------------------
The 3DGS reference depth and the DA3 query depth DO NOT share an absolute
scale: the renderer writes its own depth units and DA3's metric head has a
scale ambiguity relative to it.  Three layers of protection:

1. **Per-image percentile encoding (segmentation.py)** — each stored depth
   PNG is already normalised to [0, 255] over its own object pixels, which
   removes the absolute-scale difference by construction.

2. **Robust scale alignment (this file, default ON)** — before that
   normalisation is even relied upon, ``align_scale`` optionally estimates a
   single multiplicative factor ``s`` so that the query depth distribution
   matches the reference over the object region (median-of-ratios with
   trimming, robust to the anomalous pixels that differ between the two
   views).  The aligned query is ``s * d_query``.

3. **Percentile re-normalisation (this file, default ON)** — both aligned
   depth maps are re-normalised with their joint 2–98 percentiles so the
   network always sees a comparable value range regardless of any residual
   offset/scale error.

Both modality tensors are replicated to 3 channels (grayscale -> RGB) so the
ImageNet-pretrained ResNet18 front-end (3-channel input) works unchanged and
``PTADNet`` can be used without any modification.

Batch fields (identical to PTAD_v2's data/dataset.py):
    query        [3,224,224]  DA3 query DEPTH (scale-aligned, pseudo-RGB)
    reference    [3,224,224]  3DGS reference DEPTH (pseudo-RGB)
    anomaly_mask [1,224,224]  anomalous-region GT (0 when absent)
    label        float        1 = anomaly, 0 = normal
    bbox         [4]          normalized xywh
    type_index   long         anomaly type index (-1 when unknown/normal)
    has_mask     float        1 when an anomaly GT mask exists
"""

import os
import json
import glob
import random

import cv2
import numpy as np
import torch
import albumentations as A
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

# Anomaly category vocabulary — keep in sync with model/resnet_fpn.py.
ANOMALY_TYPES = ["missing", "damaged", "rotate", "position", "swapped"]
TYPE_TO_INDEX = {t: i for i, t in enumerate(ANOMALY_TYPES)}
NUM_TYPES = len(ANOMALY_TYPES)


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """Windows-safe imread (paths may contain non-ASCII characters)."""
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def query_key(filename):
    """render_1293_13834_2.5_260_30_5_anomaly.png -> 1293_13834_..._anomaly."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    if stem.startswith("render_"):
        stem = stem[len("render_"):]
    return stem


# ---------------------------------------------------------------------------
# Depth normalisation / scale alignment
# ---------------------------------------------------------------------------
def decode_depth_u8(img_u8):
    """depth_query_*.png (uint8, 0=background) -> float in [0,1], bg=0."""
    if img_u8 is None:
        return None
    if img_u8.ndim == 3:
        img_u8 = img_u8.max(axis=-1)
    return img_u8.astype(np.float32) / 255.0


def load_reference_depth(path):
    """3DGS/Blender reference depth view -> float in [0,1].

    Reference views may be stored either as grayscale depth renders, RGB
    pseudocolour or RGBA with transparent background.  Convert any of them to
    a single-channel value map in [0, 1]; background (pure black or
    transparent) becomes 0.
    """
    img = imread_unicode(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"reference depth not found: {path}")
    if img.ndim == 3 and img.shape[-1] == 4:
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3].astype(np.float32) * alpha).astype(np.uint8)
    if img.ndim == 3:
        img = img.max(axis=-1)
    return img.astype(np.float32) / 255.0


def align_scale(d_ref, d_qry, trim=0.1):
    """Robust multiplicative scale alignment of the query depth to the ref.

    Both inputs are float maps in [0, 1] with 0 = background.  The scale
    factor is estimated from the ratio d_ref/d_qry over pixels where BOTH are
    valid (>0), using a trimmed median (default: drop the lowest 10% and the
    highest 10% of the ratios) so that the anomalous region — which really
    differs between the two views — does not skew the estimate.

    Returns (s, aligned_query) where aligned_query = s * d_qry (clipped to
    [0, 1]); s = 1.0 when too few co-valid pixels exist.
    """
    both = (d_ref > 0) & (d_qry > 0)
    n = int(both.sum())
    if n < 64:  # not enough overlap to trust the estimate
        return 1.0, d_qry.copy()
    r = d_ref[both] / np.maximum(d_qry[both], 1e-6)
    lo, hi = np.quantile(r, [trim, 1.0 - trim])
    r = r[(r >= lo) & (r <= hi)]
    if len(r) < 16:
        return 1.0, d_qry.copy()
    s = float(np.median(r))
    if not np.isfinite(s) or s <= 0:
        return 1.0, d_qry.copy()
    return s, np.clip(d_qry * s, 0.0, 1.0)


def normalize_pair(d_ref, d_qry, p_lo=2.0, p_hi=98.0):
    """Joint percentile normalisation of a (ref, query) depth pair.

    Uses the percentiles of the union of valid pixels so both maps land in a
    comparable [0,1] range even when one has a residual offset.  Background
    (0) stays 0: the clip lower bound is 0, so the background never becomes
    negative.
    """
    vals = np.concatenate([d_ref[d_ref > 0], d_qry[d_qry > 0]])
    if vals.size == 0:
        return d_ref, d_qry
    lo, hi = np.percentile(vals, [p_lo, p_hi])
    if hi <= lo:
        hi = lo + 1e-6
    def _norm(m):
        m = np.clip(m, lo, hi)          # background (0) is BELOW lo and
        m = m.copy()                    # re-map to 0 explicitly afterwards
        out = (m - lo) / (hi - lo)
        out[m <= 0] = 0.0               # keep background exactly 0
        return out
    return _norm(d_ref), _norm(d_qry)


def gray_to_rgb3(norm_map):
    """[H,W] in [0,1] (0=background) -> [3,H,W] float tensor in [-1,1].

    Background (0) is lifted to 0.5 (the middle of the [0,1] range) so after
    the (x*2-1) scaling it lands on 0.0 — the neutral point of the [-1,1]
    normalisation, NOT confused with "very close depth" (which is near 1.0
    after this function) — same spirit as PTAD_v2's black_to_white.
    """
    m = norm_map.copy()
    m[m <= 0] = 0.5                     # -> 0.0 after (x*2-1)
    t = torch.from_numpy(m).float().unsqueeze(0).repeat(3, 1, 1)
    return t * 2.0 - 1.0


# ---------------------------------------------------------------------------
# Augmentations (joint geometric + query-only photometric)
# ---------------------------------------------------------------------------
class JointGeometricAug:
    """Identical horizontal flip for (reference, query, anomaly_mask);
    the aligned pair stays aligned.  Normalized xywh bbox flips along."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, ref, query, mask, has_bbox, bbox):
        if random.random() < self.p:
            ref = np.ascontiguousarray(ref[:, ::-1])
            query = np.ascontiguousarray(query[:, ::-1])
            if mask is not None:
                mask = np.ascontiguousarray(mask[:, ::-1])
            if has_bbox:
                x_c, y_c, w, h = bbox
                bbox = (1.0 - x_c, y_c, w, h)
        return ref, query, mask, bbox


class QueryPhotometricAug:
    """Mild photometric aug on the query DEPTH image only (gamma/contrast),
    NOT colour jitter — the pseudo-RGB channels must stay identical."""

    def __init__(self, p=0.3):
        self.p = p

    def __call__(self, query):
        if random.random() < self.p:
            gamma = random.uniform(0.9, 1.1)
            query = np.clip(query, 0.0, 1.0) ** gamma
        return query


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class DualDepthDataset(Dataset):
    def __init__(self, root, mode="train", size=224, use_mask=True,
                 with_aug=True, mask_prefix="mask_new",
                 ref_subdir="reference", split_file="split.json",
                 align_query_scale=True, renormalize=True):
        """Dual-depth dataset.

        root: dataset root, e.g. /data/xje/datasets/brokenchairs180k
        mode: split key in split.json ("train" / "val" / "test")
        ref_subdir: reference depth views live at
            shapes/shape_<model>/<ref_subdir>/<query filename>
        align_query_scale: robustly rescale the DA3 query depth to the 3DGS
            reference depth before normalisation (default ON)
        renormalize: joint percentile re-normalisation of the pair (ON)
        """
        self.root = root
        self.mode = mode
        self.size = size
        self.use_mask = use_mask
        self.with_aug = with_aug
        self.mask_prefix = mask_prefix
        self.ref_subdir = ref_subdir
        self.align_query_scale = align_query_scale
        self.renormalize = renormalize

        # query images: images/<bucket>/<file>
        self.paths = sorted(glob.glob(os.path.join(root, "images", "*", "*")))
        self.paths = [p for p in self.paths
                      if os.path.basename(p).startswith("render_")]
        self.shapes_root = os.path.join(root, "shapes")
        self.anno_index = self._build_anno_index(
            os.path.join(root, "annotations"))

        split_path = os.path.join(root, split_file)
        if os.path.exists(split_path):
            with open(split_path, "r") as f:
                self.splits = json.load(f)
            keep = set(self.splits.get(mode, []))
            self.paths = [
                p for p in self.paths
                if os.path.basename(p).split("_")[1] in keep
            ]

        self.transform_box = A.Compose(
            [A.Resize(224, 224)],
            bbox_params=A.BboxParams(format="yolo",
                                     label_fields=["class_labels"]),
        )
        self.geo_aug = JointGeometricAug(p=0.5) if with_aug else None
        self.photo_aug = QueryPhotometricAug(p=0.3) if with_aug else None

    # ------------------------------------------------------------------
    @staticmethod
    def _strip_prefix(name, prefix):
        if name.startswith(prefix + "_"):
            return name[len(prefix) + 1:]
        return None

    def _build_anno_index(self, anno_root):
        """One recursive scan over annotations/; key(lowercase) -> paths."""
        index = {}
        if not os.path.isdir(anno_root):
            return index
        for p in glob.glob(os.path.join(anno_root, "**", "*"), recursive=True):
            if not os.path.isfile(p):
                continue
            name = os.path.basename(p)
            stem, ext = os.path.splitext(name)
            entry = None
            for prefix in ("depth_query", "seg_old", "seg_new",
                           "mask_new", "mask_old"):
                key = self._strip_prefix(stem, prefix)
                if key is not None:
                    entry = index.setdefault(key.lower(), {})
                    entry[prefix] = p
                    break
            if entry is None and stem.startswith("info") and ext == ".json":
                key = self._strip_prefix(stem, "info")
                if key is not None:
                    index.setdefault(key.lower(), {})["info"] = p
        return index

    def __len__(self):
        return len(self.paths)

    # ------------------------------------------------------------------
    def _load_anomaly_mask(self, key):
        """Anomaly-region GT as a binary uint8 mask (255 = anomaly)."""
        entry = self.anno_index.get(key.lower())
        if not entry:
            return None
        candidates = [self.mask_prefix] + [
            p for p in ("mask_new", "mask_old", "seg_new", "seg_old")
            if p != self.mask_prefix
        ]
        for prefix in candidates:
            p = entry.get(prefix)
            if p is None or not os.path.exists(p):
                continue
            m = imread_unicode(p, cv2.IMREAD_UNCHANGED)
            if m is None:
                continue
            if m.ndim == 3:
                m = m.max(axis=-1)
            return (m > 0).astype(np.uint8) * 255
        return None

    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        img_path = self.paths[idx]
        filename = os.path.basename(img_path)
        bucket = os.path.basename(os.path.dirname(img_path))
        model_id = filename.split("_")[1]  # render_<model>_...
        key = query_key(filename)
        is_anomaly = "anomaly" in filename.lower()

        # ---------------- reference (3DGS depth view) ---------------------
        ref_path = os.path.join(
            self.shapes_root, f"shape_{model_id}", self.ref_subdir, filename)
        d_ref_full = load_reference_depth(ref_path)

        # ---------------- query DA3 depth ---------------------------------
        qry_entry = self.anno_index.get(key.lower(), {})
        d_qry_path = qry_entry.get("depth_query")
        if d_qry_path is None or not os.path.exists(d_qry_path):
            raise FileNotFoundError(
                f"DA3 query depth not found for {key}. Run stage 1 first:\n"
                f"  python segmentation.py --data-path {self.root}\n"
                f"(expected {os.path.join(self.root, 'annotations', bucket, f'depth_query_{key}.png')})")
        d_qry_full = decode_depth_u8(
            imread_unicode(d_qry_path, cv2.IMREAD_UNCHANGED))

        # --------------- scale alignment + joint normalisation ------------
        if d_ref_full.shape != d_qry_full.shape:
            d_qry_full = cv2.resize(
                d_qry_full, (d_ref_full.shape[1], d_ref_full.shape[0]),
                interpolation=cv2.INTER_LINEAR)
        if self.align_query_scale:
            _, d_qry_full = align_scale(d_ref_full, d_qry_full)
        if self.renormalize:
            d_ref_full, d_qry_full = normalize_pair(d_ref_full, d_qry_full)

        # ---------------- annotations (bbox / type / mask) ----------------
        type_name, type_idx, bbox = "normal", -1, None
        anomaly_mask = None

        if is_anomaly:
            info_path = qry_entry.get("info")
            if info_path is None:
                info_path = os.path.join(
                    self.root, "annotations", bucket, f"info_{key}.json")
            if os.path.exists(info_path):
                with open(info_path, "r") as f:
                    info = json.load(f)
                x, y, w, h = np.asarray(
                    info["2d_bbox"], dtype=np.float32) / 512.0
                bbox = (x + w / 2, y + h / 2, w, h)  # normalized xywh
                type_name = str(info.get("config", {}).get("type", "")).lower()
                type_idx = TYPE_TO_INDEX.get(type_name, -1)
            if self.use_mask:
                anomaly_mask = self._load_anomaly_mask(key)

        # --------------- resize everything to the training size -----------
        H = W = self.size
        d_ref = cv2.resize(d_ref_full, (W, H), interpolation=cv2.INTER_LINEAR)
        d_qry = cv2.resize(d_qry_full, (W, H), interpolation=cv2.INTER_LINEAR)

        mask_np = None
        if anomaly_mask is not None:
            mask_np = cv2.resize(anomaly_mask, (W, H),
                                 interpolation=cv2.INTER_NEAREST)

        # normalized bbox stays valid under resize (relative coords)
        if bbox is not None and bbox[2] > 0 and bbox[3] > 0:
            bbox = tuple(bbox)
        else:
            bbox = (0.0, 0.0, 0.0, 0.0)

        # --------------- joint augmentation (train only) ------------------
        if self.with_aug and self.geo_aug is not None:
            has_bbox = is_anomaly and bbox[2] > 0
            d_ref, d_qry, mask_np, bbox = self.geo_aug(
                d_ref, d_qry, mask_np, has_bbox, tuple(bbox))
            d_qry = self.photo_aug(d_qry)

        # --------------- to tensors (3-channel pseudo-RGB) ----------------
        ref_tensor = gray_to_rgb3(d_ref)
        qry_tensor = gray_to_rgb3(d_qry)

        mask_tensor = torch.zeros(1, H, W, dtype=torch.float32)
        if mask_np is not None:
            mask_tensor = torch.from_numpy(
                (mask_np > 127).astype(np.float32)).unsqueeze(0)

        return {
            "query": qry_tensor,                    # [3,224,224]
            "reference": ref_tensor,                # [3,224,224]
            "anomaly_mask": mask_tensor,            # [1,224,224]
            "label": torch.tensor(
                1.0 if is_anomaly else 0.0, dtype=torch.float32),
            "type": type_name,
            "bbox": torch.tensor(bbox, dtype=torch.float32),
            "type_index": torch.tensor(type_idx, dtype=torch.long),
            "has_mask": torch.tensor(
                1.0 if mask_np is not None else 0.0, dtype=torch.float32),
        }


def collate(batch):
    """Default collate keeps strings in a list; everything else stacks."""
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], str):
            out[k] = vals
        else:
            out[k] = torch.stack(vals, dim=0)
    return out


def get_data_loader(root, batch_size=8, num_workers=4, use_mask=True,
                    mask_prefix="mask_new", ref_subdir="reference",
                    with_aug=None, align_query_scale=True, renormalize=True):
    """Returns (train, val, test) DualDepthDataset loaders."""
    loaders = []
    for mode in ("train", "val", "test"):
        aug = (with_aug or {}).get(mode, mode == "train")
        ds = DualDepthDataset(
            root, mode=mode, use_mask=use_mask, with_aug=aug,
            mask_prefix=mask_prefix, ref_subdir=ref_subdir,
            align_query_scale=align_query_scale, renormalize=renormalize)
        loaders.append(DataLoader(
            ds, batch_size=batch_size, shuffle=(mode == "train"),
            num_workers=num_workers, pin_memory=True, collate_fn=collate))
    return tuple(loaders)


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    ds = DualDepthDataset(root, mode="test", with_aug=False)
    print("dataset size:", len(ds))
    if len(ds):
        item = ds[0]
        for k, v in item.items():
            if isinstance(v, torch.Tensor):
                print(k, tuple(v.shape), float(v.flatten()[0]))
            else:
                print(k, v)
