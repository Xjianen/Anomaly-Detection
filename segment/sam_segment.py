import cv2
import numpy as np
from segment_anything import sam_model_registry, SamPredictor


class SAMSegmenter:
    """SAM-based foreground segmentation for chair images.

    Strategy: background subtraction to locate the chair roughly,
    then SAM point + box prompt for precise segmentation.
    Shadows are removed by colour analysis.

    Designed for images on white background with grey ground shadows.
    """

    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = "vit_h",
        device: str = "cuda",
        shadow_channel_diff: int = 15,
        shadow_gray_low: int = 80,
        shadow_gray_high: int = 210,
        bg_gray_thresh: int = 240,
    ):
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(device=device)
        self.predictor = SamPredictor(self.sam)
        self.device = device
        self.shadow_channel_diff = shadow_channel_diff
        self.shadow_gray_low = shadow_gray_low
        self.shadow_gray_high = shadow_gray_high
        self.bg_gray_thresh = bg_gray_thresh

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Segment foreground (chair), excluding shadows.

        Args:
            image: RGB image (H, W, 3), uint8.

        Returns:
            Binary mask (H, W): 255 = chair, 0 = background.
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # --- 1. Background subtraction ---
        non_bg = gray < self.bg_gray_thresh
        if not non_bg.any():
            return np.zeros((h, w), dtype=np.uint8)

        # --- 2. Shadow mask ---
        shadow = self._compute_shadow_mask(image, gray)

        # --- 3. Rough chair region (non-bg minus shadow) ---
        chair_rough = non_bg & ~shadow
        if chair_rough.sum() < non_bg.sum() * 0.15:
            # Shadow filter too aggressive — fall back to non-bg only
            chair_rough = non_bg

        # --- 4. Find largest connected component → centroid + bbox ---
        chair_uint8 = (chair_rough * 255).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            chair_uint8
        )
        if num_labels <= 1:
            return np.zeros((h, w), dtype=np.uint8)

        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = 1 + int(np.argmax(areas))
        cx, cy = centroids[largest]
        x, y, bw, bh = stats[largest][:4]
        bbox = np.array([x, y, x + bw, y + bh], dtype=np.float32)

        # --- 5. SAM prompt: box + centre point ---
        self.predictor.set_image(image)
        point_coords = np.array([[cx, cy]], dtype=np.float32)
        point_labels = np.array([1])

        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=bbox[None, :],
            multimask_output=True,
        )
        best_idx = int(np.argmax(scores))
        sam_mask = masks[best_idx]

        # --- 6. Remove shadow inside SAM mask ---
        final = sam_mask & ~shadow

        # --- 7. Fallback if SAM result too small ---
        if final.sum() < chair_rough.sum() * 0.30:
            final = chair_rough.copy()

        # --- 8. Morphological cleanup ---
        final_uint8 = (final * 255).astype(np.uint8)
        final_uint8 = self._morphological_cleanup(final_uint8)

        return final_uint8

    def segment_file(self, image_path: str, output_path: str) -> bool:
        """Segment one image file and save the mask."""
        image = cv2.imread(image_path)
        if image is None:
            print(f"  [WARN] cannot read: {image_path}")
            return False
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = self.segment(image_rgb)
        cv2.imwrite(output_path, mask)
        return True

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    def _compute_shadow_mask(self, image: np.ndarray, gray: np.ndarray) -> np.ndarray:
        """Shadow = low RGB channel difference (greyish) + mid brightness."""
        r = image[:, :, 0].astype(np.int16)
        g = image[:, :, 1].astype(np.int16)
        b = image[:, :, 2].astype(np.int16)
        channel_diff = np.maximum(np.maximum(r, g), b) - np.minimum(
            np.minimum(r, g), b
        )
        shadow = (
            (channel_diff < self.shadow_channel_diff)
            & (gray > self.shadow_gray_low)
            & (gray < self.shadow_gray_high)
        )
        return shadow

    def _morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = self._remove_small_components(mask, min_area=500)
        mask = self._fill_holes(mask)
        return mask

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
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        return filled
