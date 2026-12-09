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
