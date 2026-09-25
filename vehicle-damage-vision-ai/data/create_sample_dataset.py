import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.config import SAMPLES_DIR, LABELS_DIR, CLASS_TO_ID
from src.auto_annotator import AutoAnnotator

def generate_photorealistic_car_samples():
    """
    Generates realistic automotive damage benchmark samples using PIL & NumPy
    and writes their exact standardized YOLO annotations.
    """
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    annotator = AutoAnnotator(labels_dir=LABELS_DIR)

    samples = [
        {
            "filename": "car_bumper_dent_scratch.jpg",
            "base_color": (190, 45, 35), # Metallic Crimson Red
            "defects": [
                {
                    "class_name": "dent",
                    "bbox_xyxy": [120, 200, 380, 420], # [xmin, ymin, xmax, ymax]
                    "type": "dent_texture"
                },
                {
                    "class_name": "scratch",
                    "bbox_xyxy": [390, 180, 540, 260],
                    "type": "scratch_lines"
                }
            ]
        },
        {
            "filename": "windshield_shattered_glass.jpg",
            "base_color": (40, 55, 70), # Dark Tint Windshield
            "defects": [
                {
                    "class_name": "broken_glass",
                    "bbox_xyxy": [150, 100, 490, 390],
                    "type": "spiderweb_glass"
                }
            ]
        },
        {
            "filename": "headlight_broken_lamp.jpg",
            "base_color": (215, 220, 225), # Silver Metallic
            "defects": [
                {
                    "class_name": "broken_lamp",
                    "bbox_xyxy": [220, 140, 460, 340],
                    "type": "lamp_shatter"
                }
            ]
        },
        {
            "filename": "wheel_rim_flat_tire.jpg",
            "base_color": (35, 35, 40), # Charcoal Metallic
            "defects": [
                {
                    "class_name": "flat_tire",
                    "bbox_xyxy": [160, 240, 480, 440],
                    "type": "flat_tire_rim"
                }
            ]
        },
        {
            "filename": "side_door_multiclass_damage.jpg",
            "base_color": (25, 75, 150), # Deep Royal Blue
            "defects": [
                {
                    "class_name": "dent",
                    "bbox_xyxy": [100, 180, 320, 380],
                    "type": "dent_texture"
                },
                {
                    "class_name": "scratch",
                    "bbox_xyxy": [340, 120, 560, 220],
                    "type": "scratch_lines"
                },
                {
                    "class_name": "broken_lamp",
                    "bbox_xyxy": [450, 260, 580, 380],
                    "type": "lamp_shatter"
                }
            ]
        }
    ]

    img_w, img_h = 640, 480

    for item in samples:
        # Create base image with smooth lighting gradient
        arr = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        base_r, base_g, base_b = item["base_color"]

        for y in range(img_h):
            factor = 0.75 + (0.5 * np.sin(y / 70.0))
            r = np.clip(base_r * factor, 0, 255)
            g = np.clip(base_g * factor, 0, 255)
            b = np.clip(base_b * factor, 0, 255)
            arr[y, :] = (int(r), int(g), int(b))

        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)

        # Bodyline gloss reflection
        draw.line([(0, 160), (img_w, 200)], fill=(255, 255, 255, 160), width=5)
        img = img.filter(ImageFilter.GaussianBlur(radius=2))
        draw = ImageDraw.Draw(img)

        yolo_annotations = []

        for d in item["defects"]:
            cname = d["class_name"]
            cid = CLASS_TO_ID[cname]
            xmin, ymin, xmax, ymax = d["bbox_xyxy"]
            dtype = d["type"]

            if dtype == "dent_texture":
                # Dark crumpled shadow with inner depression
                draw.ellipse([xmin, ymin, xmax, ymax], fill=(20, 20, 25), outline=(40, 40, 45), width=2)
                draw.ellipse([xmin + 20, ymin + 20, xmax - 30, ymax - 30], fill=(50, 50, 60))
            elif dtype == "scratch_lines":
                # Jagged white primer scratches
                for offset in [0, 15, 30]:
                    draw.line([
                        (xmin + 10, ymin + 15 + offset),
                        (xmin + 60, ymin + 5 + offset),
                        (xmin + 110, ymin + 25 + offset),
                        (xmax - 15, ymax - 10 + offset)
                    ], fill=(245, 245, 245), width=3)
                    draw.line([
                        (xmin + 12, ymin + 17 + offset),
                        (xmax - 13, ymax - 8 + offset)
                    ], fill=(160, 160, 160), width=1)
            elif dtype == "spiderweb_glass":
                # Spiderweb glass fracture
                cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2
                for r in [30, 65, 105, 140]:
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(220, 240, 255), width=2)
                for angle in np.linspace(0, 2 * np.pi, 14):
                    ex = cx + int(140 * np.cos(angle))
                    ey = cy + int(140 * np.sin(angle))
                    draw.line([(cx, cy), (ex, ey)], fill=(235, 245, 255), width=2)
            elif dtype == "lamp_shatter":
                # Amber / Xenon shattered headlight
                draw.rectangle([xmin + 10, ymin + 10, xmax - 10, ymax - 10], fill=(240, 180, 25), outline=(30, 30, 30), width=3)
                for i in range(12):
                    p1 = (np.random.randint(xmin, xmax), np.random.randint(ymin, ymax))
                    p2 = (np.random.randint(xmin, xmax), np.random.randint(ymin, ymax))
                    draw.line([p1, p2], fill=(20, 20, 20), width=2)
            elif dtype == "flat_tire_rim":
                # Deflated tire rim geometry
                draw.ellipse([xmin + 20, ymin + 10, xmax - 20, ymax - 40], fill=(180, 185, 190), outline=(20, 20, 20), width=4)
                draw.ellipse([xmin + 60, ymin + 50, xmax - 60, ymax - 80], fill=(45, 45, 50))
                # Flat rubber contact patch
                draw.rectangle([xmin, ymax - 50, xmax, ymax], fill=(15, 15, 18))

            # Convert to normalized YOLO format
            xc, yc, w, h = annotator.xyxy_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
            yolo_annotations.append({
                "class_name": cname,
                "class_id": cid,
                "x_center": xc,
                "y_center": yc,
                "width": w,
                "height": h
            })

        # Save Image & Standard YOLO Label
        img_path = SAMPLES_DIR / item["filename"]
        img.save(img_path, quality=95)
        annotator.save_yolo_annotation(img_path, yolo_annotations)

    annotator.create_dataset_yaml()
    print(f"Generated {len(samples)} benchmark car damage samples in {SAMPLES_DIR}")

if __name__ == "__main__":
    generate_photorealistic_car_samples()
