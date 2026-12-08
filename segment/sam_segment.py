import os
import cv2
import numpy as np
from typing import Optional
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator


class SAMSegmenter:
    """SAM-based foreground segmentation for chair images.

    Designed for images shot on white background with grey shadows
    cast on the white ground plane. The shadow is removed by colour
    analysis after SAM mask generation.
    """

    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = "vit_h",
        device: str = "cuda",
        shadow_channel_diff: int = 15,
        shadow_gray_low: int = 80,
        shadow_gray_high: int = 210,
        bg_gray_thresh: int = 220,
    ):
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(device=device)
        self.mask_generator = SamAutomaticMaskGenerator(
            self.sam,
            points_per_side=32,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.92,
            min_mask_region_area=100,
        )
        self.device = device
        self.shadow_channel_diff = shadow_channel_diff
        self.shadow_gray_low = shadow_gray_low
        self.shadow_gray_high = shadow_gray_high
        self.bg_gray_thresh = bg_gray_thresh

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Segment foreground (chair) from background, excluding shadows.

        Args:
            image: RGB image, shape (H, W, 3), dtype uint8.

        Returns:
            Binary mask, shape (H, W). 255 = chair foreground, 0 = background.
        """
        h, w = image.shape[:2]
        total_area = h * w

        # --- 1. SAM automatic mask generation ---
        masks = self.mask_generator.generate(image)

        if len(masks) == 0:
            return np.zeros((h, w), dtype=np.uint8)

        # --- 2. Merge candidate masks (skip tiny specks and huge blobs) ---
        combined = np.zeros((h, w), dtype=bool)
        for m in masks:
            area = m["area"]
            if area < total_area * 0.005:
                continue
            if area > total_area * 0.85:
                continue
            combined |= m["segmentation"]

        if not combined.any():
            return np.zeros((h, w), dtype=np.uint8)

        # --- 3. Remove white-background residuals ---
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        bg_mask = gray > self.bg_gray_thresh
        combined = combined & ~bg_mask

        # --- 4. Remove shadows ---
        # Shadow signature: low RGB channel difference (greyish) + mid brightness.
        r = image[:, :, 0].astype(np.int16)
        g = image[:, :, 1].astype(np.int16)
        b = image[:, :, 2].astype(np.int16)
        channel_diff = (
            np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        )
        shadow_mask = (
            (channel_diff < self.shadow_channel_diff)
            & (gray > self.shadow_gray_low)
            & (gray < self.shadow_gray_high)
        )
        final_mask = combined & ~shadow_mask

        # --- 5. Morphological cleanup ---
        kernel = np.ones((5, 5), np.uint8)
        final_mask_uint8 = (final_mask * 255).astype(np.uint8)
        final_mask_uint8 = cv2.morphologyEx(final_mask_uint8, cv2.MORPH_CLOSE, kernel)
        final_mask_uint8 = cv2.morphologyEx(final_mask_uint8, cv2.MORPH_OPEN, kernel)

        # --- 6. Drop small connected components ---
        final_mask_uint8 = self._remove_small_components(final_mask_uint8, min_area=500)

        # --- 7. Fill internal holes (chair interior may have gaps) ---
        final_mask_uint8 = self._fill_holes(final_mask_uint8)

        return final_mask_uint8

    @staticmethod
    def _remove_small_components(mask: np.ndarray, min_area: int = 500) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        result = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                result[labels == i] = 255
        return result

    @staticmethod
    def _fill_holes(mask: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        return filled

    def segment_file(self, image_path: str, output_path: str) -> bool:
        """Segment a single image file and save the mask.

        Returns True on success, False on failure.
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"  [WARN] cannot read: {image_path}")
            return False
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = self.segment(image_rgb)
        cv2.imwrite(output_path, mask)
        return True
