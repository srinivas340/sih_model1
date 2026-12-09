"""
Central configuration for the OnionGrade AI ML pipeline.
Runs entirely on your laptop — no Colab needed.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RUNS_DIR = BASE_DIR / "runs"
MODEL_DIR = BASE_DIR / "model"

FINAL_WEIGHTS = MODEL_DIR / "onion_grader.pt"

MERGED_DIR = DATA_DIR / "merged"
MERGED_YAML = MERGED_DIR / "data.yaml"
SYNTHETIC_DIR = DATA_DIR / "synthetic"

for _d in (DATA_DIR, RUNS_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Roboflow (optional — for downloading real datasets)
# ---------------------------------------------------------------------------
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")

PRIMARY_WORKSPACE = "edward-csxhu"
PRIMARY_PROJECT = "onion-grading"
PRIMARY_VERSION = 7

SECONDARY_WORKSPACE = "anas-kadiri-ffnxr"
SECONDARY_PROJECT = "onion-disease"
SECONDARY_VERSION = 3

PRIMARY_LOCAL = DATA_DIR / "onion_grading"
SECONDARY_LOCAL = DATA_DIR / "onion_disease"

# ---------------------------------------------------------------------------
# Unified class set
# ---------------------------------------------------------------------------
UNIFIED_CLASSES = ["healthy", "rotten", "sprouted", "damaged", "undersized"]
CLASS_COLORS = {
    "healthy": (0, 200, 0),
    "rotten": (0, 0, 200),
    "sprouted": (200, 200, 0),
    "damaged": (200, 100, 0),
    "undersized": (100, 0, 200),
}

# ---------------------------------------------------------------------------
# Training (optimized for CPU — smaller model, fewer epochs)
# ---------------------------------------------------------------------------
TRAIN_ARGS = dict(
    epochs=50,          # CPU-friendly; increase to 100 if training overnight
    imgsz=640,
    batch=8,            # smaller batch for CPU memory
    patience=10,
    project=str(RUNS_DIR),
    name="onion_grading",
    augment=True,
    mosaic=1.0,         # forces multi-object learning
    mixup=0.15,
    copy_paste=0.3,
    degrees=15,
    hsv_h=0.02,
    hsv_v=0.4,
    save_period=10,
)

MODEL_WEIGHTS = "yolov8s.pt"  # small model — fast on CPU

# Inference defaults
CONF_THRESHOLD = 0.4
IMSIZE = 640

# ---------------------------------------------------------------------------
# Grading rules (configurable)
# ---------------------------------------------------------------------------
GRADE_A_MIN_DIAMETER_CM = 5.0
GRADE_A_MAX_DIAMETER_CM = 10.0
UNDERSIZED_THRESHOLD_CM = 4.0
REVIEW_CONFIDENCE_THRESHOLD = 0.5
ARUCO_MARKER_LENGTH_CM = 4.0  # physical size of the ArUco marker side
