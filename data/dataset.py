"""Dataset utilities for broken-chairs anomaly detection."""

import cv2
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


class BrokenChairsDataset(Dataset):
    """Dataset for broken chairs anomaly detection.

    Directory structure::

        data_root/
            shape_0001/
                images/
                    0001.png
                    ...
                sam_mask/
                    0001.png   (255 = chair, 0 = background)
                    ...
            shape_0002/
                ...

    Each sample returns the RGB image, the foreground mask (if available),
    and the shape_id for grouping.
    """

    def __init__(self, data_root: str, transform=None):
        self.data_root = Path(data_root)
        self.transform = transform
        self.samples = self._collect_samples()

    def _collect_samples(self):
        samples = []
        for shape_dir in sorted(self.data_root.glob("shape_*")):
            images_dir = shape_dir / "images"
            if not images_dir.exists():
                continue
            masks_dir = shape_dir / "sam_mask"
            for img_file in sorted(images_dir.iterdir()):
                if img_file.suffix.lower() not in IMAGE_EXTS:
                    continue
                mask_file = masks_dir / img_file.name
                samples.append(
                    {
                        "image": str(img_file),
                        "mask": str(mask_file) if mask_file.exists() else None,
                        "shape_id": shape_dir.name,
                    }
                )
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = cv2.imread(s["image"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if s["mask"]:
            mask = cv2.imread(s["mask"], cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "mask": mask,
            "shape_id": s["shape_id"],
        }
