"""
Configuration file for Aerial Object Classification & Detection project.
Contains project paths, image settings, and class definitions.
"""
import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data root - configurable via AERIAL_DATA env var (for Colab vs local)
DATA_ROOT = Path(os.environ.get("AERIAL_DATA", PROJECT_ROOT))

# Data directories
CLASSIFICATION_DATA_DIR = DATA_ROOT / "classification_dataset"
DETECTION_DATA_DIR = DATA_ROOT / "object_detection_Dataset"

# Model and output directories
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"
APP_DIR = PROJECT_ROOT / "app"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Image settings
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Class names: bird=0, drone=1
CLASS_NAMES = ["bird", "drone"]
NUM_CLASSES = len(CLASS_NAMES)

# YOLOv8 Detection settings
YOLO_MODEL = "yolov8n.pt"
YOLO_IMGSZ = 640
YOLO_EPOCHS = 50
YOLO_BATCH = 16
YOLO_PATIENCE = 15
YOLO_SEED = 42
YOLO_CONF_DEFAULT = 0.35
YOLO_CONF_MIN = 0.05
YOLO_CONF_MAX = 0.90

# Uncertainty band settings (fixed, not tuned on data)
UNCERTAIN_LOW = 0.20
UNCERTAIN_HIGH = 0.80

# Ensure directories exist
for dir_path in [MODELS_DIR, REPORTS_DIR, FIGURES_DIR, LOGS_DIR, APP_DIR, NOTEBOOKS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)