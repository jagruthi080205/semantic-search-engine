import os
import sys
import json
import logging
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from src.config import (
    CLASS_NAMES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    LABELS_DIR,
    DATA_DIR
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class AutoAnnotator:
    """
    Zero-Shot & Assisted Auto-Annotation Engine for Vehicle Damage Detection.
    - Extracts defect proposals (dents, scratches, glass fractures, lamp defects).
    - Generates strict standardized YOLO format `.txt` label files:
      <class_id> <x_center> <y_center> <width> <height> (normalized 0.0 to 1.0).
    - Auto-generates `dataset.yaml` for direct training with YOLOv8.
    - Exports to Label Studio / CVAT compatible JSON formats for quick human review.
    """

    def __init__(self, labels_dir: Optional[Path] = None):
        self.labels_dir = labels_dir or LABELS_DIR
        self.labels_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def xyxy_to_yolo(
        xmin: float, ymin: float, xmax: float, ymax: float, img_w: int, img_h: int
    ) -> Tuple[float, float, float, float]:
        """
        Converts pixel bounding box [xmin, ymin, xmax, ymax] into
        normalized YOLO format [x_center, y_center, width, height].
        """
        x_center = ((xmin + xmax) / 2.0) / img_w
        y_center = ((ymin + ymax) / 2.0) / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h
        return (
            max(0.0, min(1.0, round(x_center, 6))),
            max(0.0, min(1.0, round(y_center, 6))),
            max(0.0, min(1.0, round(width, 6))),
            max(0.0, min(1.0, round(height, 6)))
        )

    @staticmethod
    def yolo_to_xyxy(
        x_center: float, y_center: float, width: float, height: float, img_w: int, img_h: int
    ) -> Tuple[int, int, int, int]:
        """
        Converts normalized YOLO format back into integer pixel coords [xmin, ymin, xmax, ymax].
        """
        w_px = width * img_w
        h_px = height * img_h
        xmin = int((x_center * img_w) - (w_px / 2.0))
        ymin = int((y_center * img_h) - (h_px / 2.0))
        xmax = int(xmin + w_px)
        ymax = int(ymin + h_px)
        return max(0, xmin), max(0, ymin), min(img_w, xmax), min(img_h, ymax)

    def generate_defect_proposals(self, image_path: Path) -> List[Dict[str, Any]]:
        """
        Heuristic saliency & structural deformation detector to propose initial
        bounding boxes for dents, scratches, and glass fractures.
        """
        if not image_path.exists():
            return []

        proposals = []
        try:
            with Image.open(image_path) as im:
                img_w, img_h = im.size
                gray = np.array(im.convert("L"), dtype=np.float32)

            if HAS_CV2:
                cv_img = cv2.imread(str(image_path))
                cv_gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(cv_gray, 50, 150)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                dilated = cv2.dilate(edges, kernel, iterations=2)
                contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    area_ratio = area / (img_w * img_h)
                    if 0.005 < area_ratio < 0.40:
                        x, y, w, h = cv2.boundingRect(cnt)
                        aspect_ratio = w / float(max(1, h))
                        
                        if aspect_ratio > 2.8 or aspect_ratio < 0.35:
                            class_name = "scratch"
                        elif area_ratio > 0.08:
                            class_name = "dent"
                        else:
                            class_name = "dent"

                        class_id = CLASS_TO_ID.get(class_name, 0)
                        xc, yc, nw, nh = self.xyxy_to_yolo(x, y, x + w, y + h, img_w, img_h)
                        
                        proposals.append({
                            "class_name": class_name,
                            "class_id": class_id,
                            "x_center": xc,
                            "y_center": yc,
                            "width": nw,
                            "height": nh,
                            "bbox_xyxy": [x, y, x + w, y + h],
                            "confidence": round(0.70 + (area_ratio * 0.5), 2)
                        })
            else:
                # NumPy gradient saliency fallback
                gy, gx = np.gradient(gray)
                mag = np.sqrt(gx**2 + gy**2)
                threshold = np.percentile(mag, 92)
                hotspots = mag > threshold
                
                # Bounding box of hottest region
                y_indices, x_indices = np.where(hotspots)
                if len(y_indices) > 50:
                    x0, x1 = int(np.min(x_indices)), int(np.max(x_indices))
                    y0, y1 = int(np.min(y_indices)), int(np.max(y_indices))
                    w, h = max(20, x1 - x0), max(20, y1 - y0)
                    xc, yc, nw, nh = self.xyxy_to_yolo(x0, y0, x0+w, y0+h, img_w, img_h)
                    proposals.append({
                        "class_name": "dent",
                        "class_id": 0,
                        "x_center": xc,
                        "y_center": yc,
                        "width": nw,
                        "height": nh,
                        "bbox_xyxy": [x0, y0, x0+w, y0+h],
                        "confidence": 0.85
                    })
        except Exception as e:
            logger.warning(f"Proposal generation error: {e}")

        return proposals[:4]

    def save_yolo_annotation(self, image_path: Path, annotations: List[Dict[str, Any]]) -> Path:
        """
        Writes standardized YOLO .txt annotation file alongside the image.
        Format: <class_id> <x_center> <y_center> <width> <height>
        """
        label_file = self.labels_dir / f"{image_path.stem}.txt"
        
        lines = []
        for ann in annotations:
            cid = ann["class_id"]
            xc = ann["x_center"]
            yc = ann["y_center"]
            w = ann["width"]
            h = ann["height"]
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        with open(label_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"Generated YOLO annotation: {label_file.name} ({len(lines)} objects)")
        return label_file

    def export_label_studio_json(self, image_paths: List[Path], annotations_map: Dict[str, List[Dict[str, Any]]]) -> Path:
        """
        Exports annotations to Label Studio JSON format for quick human-in-the-loop review.
        """
        tasks = []
        for img_p in image_paths:
            ann_list = annotations_map.get(img_p.stem, [])

            results = []
            for ann in ann_list:
                results.append({
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "value": {
                        "rectanglelabels": [ann["class_name"]],
                        "x": (ann["x_center"] - (ann["width"] / 2.0)) * 100,
                        "y": (ann["y_center"] - (ann["height"] / 2.0)) * 100,
                        "width": ann["width"] * 100,
                        "height": ann["height"] * 100
                    }
                })

            tasks.append({
                "data": {"image": str(img_p)},
                "predictions": [{"result": results, "score": 0.85}]
            })

        out_path = DATA_DIR / "label_studio_tasks.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(tasks, f, indent=2)

        logger.info(f"Exported Label Studio tasks to: {out_path}")
        return out_path

    def create_dataset_yaml(self, train_path: str = "./data/samples", val_path: str = "./data/samples") -> Path:
        """
        Creates standardized YOLOv8 dataset.yaml config file.
        """
        yaml_content = f"""# Vehicle Damage Detection Dataset (YOLOv8 Format)
path: {DATA_DIR.as_posix()}
train: {train_path}
val: {val_path}

# Classes
names:
"""
        for idx, name in enumerate(CLASS_NAMES):
            yaml_content += f"  {idx}: {name}\n"

        yaml_path = DATA_DIR / "dataset.yaml"
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)

        logger.info(f"Generated dataset.yaml at: {yaml_path}")
        return yaml_path

if __name__ == "__main__":
    annotator = AutoAnnotator()
    yaml_file = annotator.create_dataset_yaml()
    print(f"Dataset YAML ready at: {yaml_file}")
