"""Anomaly Detection Pipeline — entry point.

Usage:

    # Step 1: SAM foreground segmentation
    python -m segment.run_segmentation \
        --checkpoint /path/to/sam_vit_h_4b8939.pth \
        --data_root /data/xje/datasets/brokenchairs180k/shapes

    # Step 2: (future) depth alignment + DINOv2 detection
    python train.py --mode detect

    # Step 3: (future) training
    python train.py --mode train
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description="Anomaly Detection Pipeline")
    parser.add_argument(
        "--mode",type=str,default="segment",choices=["segment", "detect", "train"],help="Pipeline stage to run",
    )
    args = parser.parse_args()

    if args.mode == "segment":
        print("Segmentation mode.")
        print("Run directly:")
        print("  python -m segment.run_segmentation "
              "--checkpoint <path> --data_root <path>")
    elif args.mode == "detect":
        print("Detection mode — not yet implemented.")
        print("Planned: Depth Anything V3 + DINOv2 pipeline.")
    elif args.mode == "train":
        print("Training mode — not yet implemented.")


if __name__ == "__main__":
    main()

# CUDA_VISIBLE_DEVICES=6 python -m segment.run_segmentation --checkpoint checkpoints/sam_vit_h_4b8939.pth --data_root /data/xje/datasets/brokenchairs180k/shapes --shape_filter shape_1127
# CUDA_VISIBLE_DEVICES=6 python -m segment.run_segmentation --checkpoint checkpoints/sam_vit_h_4b8939.pth --data_root /data/xje/datasets/brokenchairs180k/shapes --shape_filter shape_1127 --overwrite
# python -m segment.run_segmentation --checkpoint checkpoints/sam_vit_h_4b8939.pth --data_root /data/xje/datasets/brokenchairs180k/shapes --model_type vit_h --device cuda