import os
import sys
import logging
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from typing import List, Dict, Tuple, Any, Optional
import numpy as np
import cv2
from PIL import Image

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

from src.config import AUGMENTED_DIR, CLASS_NAMES, CLASS_COLORS
from src.auto_annotator import AutoAnnotator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class VehicleDataAugmenter:
    """
    Data Augmentation Engine using Albumentations.
    Ensures robust fine-tuning on smaller custom-scraped vehicle damage datasets:
    - Preserves bounding boxes via BboxParams(format='yolo').
    - Simulates weather/lighting (HSV jitter, Brightness/Contrast).
    - Simulates handheld insurance adjuster camera effects (MotionBlur, Perspective).
    """

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or AUGMENTED_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = self._build_pipeline()

    def _build_pipeline(self):
        """Builds bounding-box-aware Albumentations pipeline."""
        if not HAS_ALBUMENTATIONS:
            logger.warning("Albumentations not installed. Run `pip install albumentations`")
            return None

        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
                A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=20, p=0.6),
                A.OneOf([
                    A.MotionBlur(blur_limit=5, p=0.5),
                    A.GaussianBlur(blur_limit=5, p=0.5),
                    A.AdditiveGaussianNoise(scale=(10.0, 40.0), p=0.5) if hasattr(A, 'AdditiveGaussianNoise') else A.GaussNoise(p=0.5)
                ], p=0.5),
                A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), translate_percent=(-0.05, 0.05), p=0.5),
                A.Perspective(scale=(0.02, 0.08), p=0.4),
                A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(10, 30), hole_width_range=(10, 30), p=0.3)
            ],
            bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.3
            )
        )

    def augment_image_and_labels(
        self,
        image_path: Path,
        yolo_bboxes: List[List[float]],
        class_labels: List[int],
        num_variations: int = 3
    ) -> List[Tuple[np.ndarray, List[List[float]], List[int]]]:
        """
        Generates N augmented variations of an input image and its bounding boxes.
        yolo_bboxes format: [[x_center, y_center, width, height], ...]
        """
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            return []

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        augmented_results = []

        if not HAS_ALBUMENTATIONS or self.pipeline is None:
            # Fallback simple flip & brightness adjustment
            for i in range(num_variations):
                mod_img = cv2.convertScaleAbs(img_rgb, alpha=1.0 + (i * 0.1), beta=(i * 10))
                augmented_results.append((mod_img, yolo_bboxes, class_labels))
            return augmented_results

        for v in range(num_variations):
            try:
                transformed = self.pipeline(
                    image=img_rgb,
                    bboxes=yolo_bboxes,
                    class_labels=class_labels
                )
                
                aug_img = transformed['image']
                aug_boxes = transformed['bboxes']
                aug_classes = transformed['class_labels']

                if len(aug_boxes) > 0: # Only keep if boxes weren't completely dropped
                    augmented_results.append((aug_img, aug_boxes, aug_classes))
            except Exception as e:
                logger.warning(f"Augmentation variation {v} failed for {image_path.name}: {e}")

        return augmented_results

    def generate_and_save_dataset(
        self,
        image_files: List[Path],
        annotations_map: Dict[str, List[Dict[str, Any]]],
        multiplier: int = 3
    ) -> Dict[str, Any]:
        """
        Augments an entire dataset of images and saves both augmented images and YOLO .txt labels.
        """
        annotator = AutoAnnotator(labels_dir=self.output_dir)
        total_created = 0

        for img_p in image_files:
            anns = annotations_map.get(img_p.stem, [])
            if not anns:
                continue

            yolo_boxes = [[a["x_center"], a["y_center"], a["width"], a["height"]] for a in anns]
            class_ids = [a["class_id"] for a in anns]

            results = self.augment_image_and_labels(img_p, yolo_boxes, class_ids, num_variations=multiplier)

            for idx, (aug_img_rgb, aug_boxes, aug_cids) in enumerate(results):
                out_stem = f"{img_p.stem}_aug_{idx+1}"
                img_out_path = self.output_dir / f"{out_stem}.jpg"
                
                # Save Image
                aug_img_bgr = cv2.cvtColor(aug_img_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(img_out_path), aug_img_bgr)

                # Save YOLO Labels
                formatted_anns = []
                for b, cid in zip(aug_boxes, aug_cids):
                    formatted_anns.append({
                        "class_id": cid,
                        "class_name": CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else "dent",
                        "x_center": b[0],
                        "y_center": b[1],
                        "width": b[2],
                        "height": b[3]
                    })
                annotator.save_yolo_annotation(img_out_path, formatted_anns)
                total_created += 1

        logger.info(f"Dataset expansion complete: Generated {total_created} augmented samples in {self.output_dir}")
        return {"total_augmented": total_created, "output_dir": str(self.output_dir)}

if __name__ == "__main__":
    augmenter = VehicleDataAugmenter()
    print("Vehicle Data Augmenter ready.")
