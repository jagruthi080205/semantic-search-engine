import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLES_DIR = DATA_DIR / "samples"
LABELS_DIR = DATA_DIR / "labels"
AUGMENTED_DIR = DATA_DIR / "augmented"
MODELS_DIR = PROJECT_ROOT / "models"

# Create directories if they don't exist
for d in [RAW_DATA_DIR, SAMPLES_DIR, LABELS_DIR, AUGMENTED_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Defect Classes & YOLO Class ID Mapping
CLASS_NAMES = [
    "dent",
    "scratch",
    "broken_glass",
    "broken_lamp",
    "flat_tire"
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Class Palette for Bounding Box Annotations (RGB)
CLASS_COLORS = {
    "dent": (245, 158, 11),          # Amber / Orange
    "scratch": (239, 68, 68),        # Crimson Red
    "broken_glass": (59, 130, 246),   # Sky Blue
    "broken_lamp": (168, 85, 247),   # Purple
    "flat_tire": (16, 185, 129)      # Emerald Green
}

# Mathematical Insurance Cost Estimator Constants
BASE_REPAIR_RATES = {
    "dent": 250.0,         # Base paintless dent repair or panel reshaping ($)
    "scratch": 150.0,      # Base buffing / clearcoat repaint ($)
    "broken_glass": 550.0,  # Windshield / side glass replacement ($)
    "broken_lamp": 380.0,  # OEM LED / Xenon headlight replacement ($)
    "flat_tire": 190.0     # Tire replacement and wheel alignment ($)
}

# Damage Area Ratio Multipliers
# Damage Area Ratio = (BBox Width * BBox Height) / (Image Width * Image Height)
SEVERITY_THRESHOLDS = {
    "minor": {"max_ratio": 0.05, "multiplier": 1.0, "label": "Minor Damage"},
    "moderate": {"max_ratio": 0.15, "multiplier": 1.8, "label": "Moderate Damage"},
    "severe": {"max_ratio": 1.00, "multiplier": 3.0, "label": "Severe Damage"}
}

# YOLO Model Defaults
DEFAULT_MODEL_NAME = "yolov8n.pt"
ONNX_EXPORT_PATH = MODELS_DIR / "vehicle_damage_yolov8n.onnx"
DEFAULT_CONF_THRESHOLD = 0.35
DEFAULT_IOU_THRESHOLD = 0.45
