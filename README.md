# OnionGrade AI (SIH Problem #26031)

Automated onion defect detection, physical size calibration, and quality grading pipeline powered by **YOLOv8** and **OpenCV**.

## Features

- **Multi-class Onion Detection (`YOLOv8`)**: Classifies onions into 5 categories: `healthy`, `rotten`, `sprouted`, `damaged`, and `undersized`.
- **ArUco Size Calibration**: Detects a `4x4_50` ArUco reference marker (default 4.0 cm side length) to compute `pixels_per_cm` and estimate physical onion diameter in centimeters.
- **Image Quality Pre-checks**: Checks Laplacian blur, mean brightness, and minimum image resolution before inference.
- **Configurable Grading Engine**: Categorizes each onion into `GRADE_A`, `URS` (Under-sized / Rejected Stock), or `REVIEW_REQUIRED` (low confidence).
- **Dataset Tooling**: Supports Roboflow dataset downloading, class-remapped dataset merging, class-balance inspection, and synthetic ArUco dataset generation.

## Project Structure

```text
sih/
├── demo/
│   ├── inputs/                  # Sample input onion images
│   └── outputs/                 # Annotated grading outputs
├── ml/
│   ├── __init__.py
│   ├── aruco_calibration.py     # ArUco marker detection & cm diameter estimation
│   ├── check_balance.py         # Class-instance distribution check
│   ├── config.py                # Central paths, classes, and grading thresholds
│   ├── configs/
│   │   └── training.yaml        # Reference YOLOv8 training hyperparameters
│   ├── download_dataset.py      # Download onion datasets from Roboflow
│   ├── evaluate.py              # Detection, per-class mAP50, and grading risk metrics
│   ├── generate_synthetic_data.py # Generate synthetic balanced dataset with ArUco markers
│   ├── grading_engine.py        # Configurable grading rules and batch summary helper
│   ├── image_quality.py         # Blur, brightness, resolution, and candidate checks
│   ├── inference.py             # End-to-end detection, calibration, grading & annotation CLI
│   ├── merge_datasets.py        # Remap & merge YOLO datasets into 5 unified classes
│   ├── onion_grader.ipynb       # Google Colab GPU training notebook
│   └── train.py                 # Local/GPU YOLOv8 training script
├── model/
│   └── onion_grader.pt          # Pre-trained 5-class YOLOv8 weights
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
# source venv/bin/activate

pip install -r requirements.txt
```

## Usage

### 1. Run Inference on an Image

```bash
python ml/inference.py demo/inputs/batch_mixed_onions.png --output demo/outputs
```

Optional flags:
- `--model <path>`: Override model weights (default: `model/onion_grader.pt`)
- `--conf <float>`: Confidence threshold (default: `0.4`)
- `--output <dir>`: Directory to save the annotated image
- `--json`: Print the full JSON analysis result

### 2. Prepare Training Data

Option A — **Download & merge Roboflow datasets** (requires `ROBOFLOW_API_KEY`):

```bash
export ROBOFLOW_API_KEY="your_api_key"
python ml/download_dataset.py --secondary
python ml/merge_datasets.py
python ml/check_balance.py
```

Option B — **Generate a synthetic test dataset** (includes ArUco markers):

```bash
python ml/generate_synthetic_data.py
```

### 3. Train & Evaluate

```bash
python ml/train.py --model yolov8s.pt --epochs 50
python ml/evaluate.py --output metrics.json
```

For GPU training on Google Colab, open `ml/onion_grader.ipynb`.

## Grading Rules (`ml/config.py`)

| Category | Condition |
| :--- | :--- |
| **GRADE_A** | `healthy`, confidence ≥ `0.5`, and diameter ≥ `4.0 cm` (when calibrated) |
| **URS** | `rotten`, `damaged`, `sprouted`, `undersized`, or calibrated diameter < `4.0 cm` |
| **REVIEW_REQUIRED** | Detection confidence < `0.5` |

## Demo Examples

| Single Healthy Onion | Multi-Onion Batch | Rotten Batch |
| :---: | :---: | :---: |
| ![Single Healthy](demo/outputs/single_healthy_yellow_analyzed.jpg) | ![Batch Mixed](demo/outputs/batch_mixed_onions_analyzed.jpg) | ![Batch Rotten](demo/outputs/batch_rotten_onions_analyzed.jpg) |
