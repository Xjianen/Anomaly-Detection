import cv2
import numpy as np
from segment_anything import sam_model_registry, SamPredictor


class SAMSegmenter:
    """SAM-based foreground segmentation for chair images.

    Strategy:
      1. Background subtraction (white bg known).
      2. Morphological close to bridge fragmented regions.
      3. Multi-region SAM prompts: find top-N connected components
         in the non-background mask, give each a point+box prompt.
      4. For each prompt, pick the SAM mask with largest overlap to
         non-bg (not the highest score) to maximise coverage.
      5. Union all picked masks, intersect with non-bg.
      6. Shadow colour filter is used ONLY to skip pure-shadow prompt
         regions — never to delete pixels from the final mask.
      7. Morphological cleanup + hole filling.

    Designed for rendered chair images on white background with grey
    ground shadows.  Works across chair colours including grey/dark.
    """

    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = "vit_h",
        device: str = "cuda",
        bg_gray_thresh: int = 240,
        shadow_channel_diff: int = 15,
        shadow_gray_low: int = 80,
        shadow_gray_high: int = 210,
        max_prompts: int = 8,
        min_component_area: int = 500,
        close_kernel_size: int = 9,
        max_hole_area: int = 1000,
    ):
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(device=device)
        self.predictor = SamPredictor(self.sam)
        self.device = device
        self.bg_gray_thresh = bg_gray_thresh
        self.shadow_channel_diff = shadow_channel_diff
        self.shadow_gray_low = shadow_gray_low
        self.shadow_gray_high = shadow_gray_high
        self.max_prompts = max_prompts
        self.min_component_area = min_component_area
        self.close_kernel_size = close_kernel_size
        self.max_hole_area = max_hole_area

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

        # --- 2. Morphological close to bridge gaps (thin legs, slats) ---
        non_bg_u8 = (non_bg * 255).astype(np.uint8)
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.close_kernel_size, self.close_kernel_size),
        )
        non_bg_closed = cv2.morphologyEx(non_bg_u8, cv2.MORPH_CLOSE, k_close)

        # --- 3. Shadow mask (used ONLY for prompt selection) ---
        shadow = self._compute_shadow_mask(image, gray)

        # --- 4. Find connected components in closed non-bg ---
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            non_bg_closed
        )
        if n_labels <= 1:
            return np.zeros((h, w), dtype=np.uint8)

        # --- 5. Build prompt candidates ---
        # Skip components that are > 80 % shadow (likely pure shadow blobs).
        # Keep everything else, sorted by area descending.
        candidates = []
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < self.min_component_area:
                continue
            region = labels == i
            shadow_ratio = (shadow & region).sum() / max(region.sum(), 1)
            if shadow_ratio > 0.80:
                continue
            candidates.append((area, i))

        # Fallback: if everything was filtered as shadow, use all components
        if not candidates:
            for i in range(1, n_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area >= self.min_component_area:
                    candidates.append((area, i))

        candidates.sort(reverse=True)
        prompts = candidates[: self.max_prompts]

        if not prompts:
            return np.zeros((h, w), dtype=np.uint8)

        # --- 6. SAM multi-prompt segmentation ---
        self.predictor.set_image(image)

        combined = np.zeros((h, w), dtype=bool)

        for _, idx in prompts:
            cx, cy = centroids[idx]
            x, y, bw, bh = stats[idx][:4]

            # Expand bbox slightly so SAM has context
            pad = 10
            x0 = max(0, int(x) - pad)
            y0 = max(0, int(y) - pad)
            x1 = min(w, int(x + bw) + pad)
            y1 = min(h, int(y + bh) + pad)
            box = np.array([[x0, y0, x1, y1]], dtype=np.float32)

            point_coords = np.array([[cx, cy]], dtype=np.float32)
            point_labels = np.array([1])

            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                multimask_output=True,
            )

            # Pick the mask with the largest overlap with non_bg
            # (not the highest IoU score — we want coverage, not confidence)
            best_mask = None
            best_overlap = 0
            for m in masks:
                overlap = int((m & non_bg).sum())
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_mask = m

            if best_mask is not None:
                combined |= best_mask

        # --- 7. Intersect with non_bg (remove any background leakage) ---
        combined = combined & non_bg

        # --- 8. Fallback to background subtraction if SAM produced too little ---
        if combined.sum() < non_bg.sum() * 0.15:
            combined = non_bg.copy()

        # --- 9. Morphological cleanup ---
        final = (combined * 255).astype(np.uint8)
        final = self._morphological_cleanup(final)

        # --- 10. Remove disconnected shadow blobs ---
        # Only touches small components (< 30% of body area) that are
        # mostly shadow-coloured.  Chair body is never filtered.
        final = self._remove_shadow_blobs(final, image, gray)

        return final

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
        """Shadow = low RGB channel difference (greyish) + mid brightness.

        Used only to skip pure-shadow regions when selecting SAM prompt
        points.  Never applied to the final mask.
        """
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
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = self._remove_small_components(mask, min_area=500)
        mask = self._fill_small_holes(mask, max_hole_area=self.max_hole_area)
        return mask

    @staticmethod
    def _remove_small_components(mask: np.ndarray, min_area: int = 500) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        result = np.zeros_like(mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                result[labels == i] = 255
        return result

    def _remove_shadow_blobs(
        self, mask: np.ndarray, image: np.ndarray, gray: np.ndarray
    ) -> np.ndarray:
        """Remove disconnected shadow blobs, preserving the chair body.

        Finds the largest connected component (chair body) and never
        touches it.  For every other component smaller than 30% of the
        body area, checks the shadow colour ratio — if > 60% of its
        pixels match the shadow signature, the blob is removed.

        This safely removes stray shadow patches at the chair base
        without ever deleting grey/dark chair parts that belong to the
        main silhouette.
        """
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if num_labels <= 2:
            return mask

        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_area = max(areas)

        r_full = image[:, :, 0].astype(np.int16)
        g_full = image[:, :, 1].astype(np.int16)
        b_full = image[:, :, 2].astype(np.int16)
        ch_diff_full = np.maximum(np.maximum(r_full, g_full), b_full) - np.minimum(
            np.minimum(r_full, g_full), b_full
        )

        result = mask.copy()
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area == largest_area:
                continue
            if area > largest_area * 0.30:
                continue

            region = labels == i
            region_ch = ch_diff_full[region]
            region_gray = gray[region]

            shadow_ratio = (
                (
                    (region_ch < self.shadow_channel_diff)
                    & (region_gray > self.shadow_gray_low)
                    & (region_gray < self.shadow_gray_high)
                ).sum()
                / max(region.sum(), 1)
            )

            if shadow_ratio > 0.60:
                result[region] = 0

        return result

    @staticmethod
    def _fill_small_holes(mask: np.ndarray, max_hole_area: int = 1000) -> np.ndarray:
        """Fill only small holes (< max_hole_area) to preserve chair concavities.

        Uses RETR_CCOMP to find internal holes (contours with a parent).
        Large holes — e.g. gaps between folding-chair legs, backrest slots —
        are kept open; only noise-level pinholes are filled.
        """
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            return mask
        result = mask.copy()
        for i, contour in enumerate(contours):
            # hierarchy[0][i] = [next, prev, first_child, parent]
            # parent != -1 means this contour is an internal hole
            if hierarchy[0][i][3] != -1:
                area = cv2.contourArea(contour)
                if area < max_hole_area:
                    cv2.drawContours(result, [contour], -1, 255, thickness=cv2.FILLED)
        return result
