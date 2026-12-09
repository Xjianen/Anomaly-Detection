# Anomaly-Detection

Texture- and pose-invariant 3D anomaly detection pipeline.

## Pipeline Overview

```
Step 1  SAM foreground segmentation      (this repo, current)
Step 2  Depth Anything V3 depth estimate  (planned)
Step 3  DINOv2 anomaly classification     (planned)
Step 4  Sand3D + PointLLM part-level      (future)
```

## Installation

```bash
pip install -r requirements.txt
```

Download a SAM checkpoint (choose one):

```bash
# ViT-H (best quality, 2.4 GB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# ViT-L (1.2 GB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth

# ViT-B (fastest, 375 MB)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

## Step 1 — Foreground Segmentation

Processes all `shape_xxxx/images/*.png` under `--data_root`,
writes masks to `shape_xxxx/sam_mask/` with matching filenames.
Foreground (chair) = 255, background = 0. Shadows are removed.

```bash
python -m segment.run_segmentation \
    --checkpoint /path/to/sam_vit_h_4b8939.pth \
    --data_root /data/xje/datasets/brokenchairs180k/shapes \
    --model_type vit_h \
    --device cuda
```

Debug a single shape:

```bash
python -m segment.run_segmentation \
    --checkpoint /path/to/sam_vit_h_4b8939.pth \
    --data_root /data/xje/datasets/brokenchairs180k/shapes \
    --shape_filter shape_1127
```

### Shadow removal

The segmenter removes shadows by colour analysis after SAM masking:

- **White background**: grayscale > 220 → discarded
- **Shadow**: low RGB channel difference (< 15) + mid brightness (80–210) → discarded
- **Chair**: everything else within SAM masks → kept

Parameters are adjustable in `SAMSegmenter.__init__`.

### Foreground mIoU evaluation

`data_loader.py` collects up to 100 `*_anomaly.png` images per folder under
`images_root`, maps each `render_...` name to `seg_new_...` in
`annotations_root`, and decodes the colour annotation mask (0,0,0 =
background, everything else = foreground).

`test.py` runs the same SAM segmenter on each original image, writes the
temporary prediction masks inside the repo (deleted after evaluation), and
computes binary background/foreground mIoU:

```bash
python test.py --checkpoint /path/to/sam_vit_h_4b8939.pth
```

Use `--images_root`, `--annotations_root`, `--model_type`, `--device`, and
`--num_per_folder` to override the defaults. Add `--keep_masks` to inspect
the temporary prediction masks instead of deleting them.

## Step 2 — DA3 depth and point cloud (prototype, one shape)

Install Depth Anything 3 (official repo):

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3
pip install "xformers" "torch>=2" torchvision
pip install -e .
# China mirror if Hugging Face is unreachable:
# export HF_ENDPOINT=https://hf-mirror.com
```

Then, from this repo:

```bash
python depth.py                                   # first shape, RGB-aligned depth
python depth.py --shape_filter shape_1127 --max_images 10
python depth.py --render_view bird                 # opt-in NEW viewpoint (not RGB-aligned)
python depth.py --ply /path/to/existing_points.ply  # denoise + depth PNG
```

All outputs go into `<code_dir>/tmp/` by default (`--output_dir` to override).
Each query image produces its **own** `<stem>_points.ply` plus a matching
`<stem>_depth.png`; nothing is merged into a single cloud.

`depth.py` uses `data/dataset.py` (`BrokenChairsDataset`) to load the RGB
images and SAM masks, runs DA3 on each image to get BOTH depth and the camera
pose, resizes the depth back to the original image size, drops pixels outside
the mask, back-projects with intrinsics K only (RT / RT_ from a JSON are never
input poses), then puts the points in the **world coordinate frame** with the
DA3 pose. Each PLY has XYZ and RGB columns in that world frame. Use
`--no_world` to keep the camera frame instead.

**Pose convention (fixed):** DA3's `prediction.extrinsics` is a **world-to-
camera (w2c)** matrix; the code inverts it once to c2w and uses the single
convention `p_world = R @ p_cam + t` everywhere. Earlier versions treated
w2c as c2w, which is why the rendered depth looked rotated/off.

The depth PNG is rendered **from the point cloud** through a camera pose with
K (nearest Z per pixel) — the default `--depth_source render`. `--render_view`
selects the pose. The default `original` reuses the query camera, so the PNG
is **pixel-aligned with the query RGB image**: points were back-projected from
that image with K, so projecting them back with K lands on the same grid, and
the canvas is kept at the original image size (no auto-expansion shift).
`bird` (camera above the object), `front` (along the predicted forward axis)
and `custom` (a JSON with `c2w` / optional `K` via `--render_pose_json`) are
**opt-in NEW viewpoints** — those are intentionally not RGB-aligned and do
auto-expand the canvas. Colour is near=red/far=blue.

`--depth_source model` is an alternative that colours DA3's raw predicted
depth (resampled to the RGB grid, cut by SAM mask) instead of rasterising the
point cloud; it needs no pose and is also RGB-aligned.

With `--ply`, no DA3 or GPU is needed: an existing ASCII PLY is denoised and
its depth PNG rendered. Pass `--input_c2w_json {"c2w": [[...4x4...]]}` to first
transform a camera-frame PLY into world coordinates (e.g. using a known c2w),
then it is rendered with the chosen `--render_view`. Use `--image_size WxH`
to override the default `2*cx x 2*cy` canvas. On the `original` view the
canvas stays at that size (RGB-aligned); on new viewpoints it auto-expands
so no points are cropped.

Default model is `depth-anything/DA3METRIC-LARGE`; its depth is converted to
metric scale with `focal * depth / 300` using the focal length from K. Use
`--no_metric_scale` to keep raw output, `--model` to pick another DA3
checkpoint, and `--intrinsics_json` to load a different K (RT/RT_ in the JSON
are ignored).

Each image also produces `<shape_id>_<image_stem>_depth.png`, colour-coded so
**near = red and far = blue** (masked-out pixels are black). Colouring uses
the 2nd–98th percentiles of the valid depth values. In `model` mode the kept
region is exactly the SAM mask; in `render` mode only pixels reached by the
denoised point cloud are coloured.

Isolated points are removed by default. The largest 3D connected component
(voxel grid, `--voxel_size 0.02`) is taken as the object core; any point
farther than `--max_dist_to_core` (default `0.5`, point-coordinate units) from
it is dropped — this also removes large-but-distant floating clusters that a
pure size filter misses. Small parts close to the core (thin legs, etc.) are
kept, and the core is never removed entirely. Requires `scipy`
(`pip install -r requirements.txt`). Disable with `--no_denoise`, or lower
`--max_dist_to_core` if distant specks remain.
