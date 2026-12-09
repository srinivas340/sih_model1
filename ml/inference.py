"""
Full inference pipeline: detect -> classify -> calibrate -> measure -> grade.

This is the REAL AI pipeline that processes an onion image end-to-end.

Usage:
    python ml/inference.py path/to/image.jpg
    python ml/inference.py path/to/image.jpg --model model/onion_grader.pt
    python ml/inference.py path/to/image.jpg --conf 0.3 --output results/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from aruco_calibration import detect_calibration, estimate_diameter_cm
from image_quality import check_image_quality


@dataclass
class OnionResult:
    onion_id: str
    bbox: list[float]  # [x1, y1, x2, y2]
    condition: str
    condition_confidence: float
    estimated_diameter_cm: float | None = None
    undersized: bool = False
    size_available: bool = False
    final_category: str = "REVIEW_REQUIRED"
    requires_review: bool = False


@dataclass
class ImageAnalysis:
    image_path: str
    width: int = 0
    height: int = 0
    calibration: dict = field(default_factory=dict)
    quality_check: dict = field(default_factory=dict)
    onions: list[OnionResult] = field(default_factory=list)
    total_onions: int = 0
    grade_a_count: int = 0
    grade_a_percentage: float = 0.0
    urs_count: int = 0
    urs_percentage: float = 0.0
    condition_counts: dict = field(default_factory=dict)
    review_required_count: int = 0
    processing_time_ms: float = 0.0
    model_name: str = ""
    model_version: str = ""
    error: str = ""


def grade_onion(
    condition: str,
    confidence: float,
    diameter_cm: float | None,
    size_available: bool,
) -> tuple[str, bool]:
    """
    Determine if an onion is GRADE_A, URS, or REVIEW_REQUIRED.

    Grade A: healthy condition + correct size + high confidence
    URS: damaged/rotten/sprouted/undersized
    REVIEW_REQUIRED: low confidence
    """
    review_threshold = config.REVIEW_CONFIDENCE_THRESHOLD

    if confidence < review_threshold:
        return "REVIEW_REQUIRED", True

    if condition == "healthy":
        if size_available and diameter_cm is not None:
            if diameter_cm < config.UNDERSIZED_THRESHOLD_CM:
                return "URS", False  # healthy but undersized
            elif config.GRADE_A_MIN_DIAMETER_CM <= diameter_cm <= config.GRADE_A_MAX_DIAMETER_CM:
                return "GRADE_A", False
            else:
                return "GRADE_A", False  # healthy but unusual size - still Grade A
        else:
            # No size info — grade as Grade A based on condition alone
            return "GRADE_A", False
    else:
        # damaged, rotten, sprouted → URS
        if condition == "undersized" or (size_available and diameter_cm is not None and diameter_cm < config.UNDERSIZED_THRESHOLD_CM):
            return "URS", False
        return "URS", False


def analyze_image(
    image_path: str | Path,
    model_path: str | Path | None = None,
    conf_threshold: float | None = None,
    marker_length_cm: float | None = None,
) -> ImageAnalysis:
    """
    Run full analysis on a single onion image.

    Steps:
    1. Image quality check
    2. ArUco calibration detection
    3. YOLO object detection (all onions)
    4. Per-onion classification
    5. Size estimation using calibration
    6. Grading (Grade A / URS / REVIEW)
    """
    start_time = time.time()
    image_path = Path(image_path)
    model_path = Path(model_path) if model_path else config.FINAL_WEIGHTS
    conf = conf_threshold or config.CONF_THRESHOLD
    marker_cm = marker_length_cm or config.ARUCO_MARKER_LENGTH_CM

    result = ImageAnalysis(image_path=str(image_path))

    # Validate image
    image = cv2.imread(str(image_path))
    if image is None:
        result.error = f"Could not read image: {image_path}"
        return result

    result.height, result.width = image.shape[:2]

    # Step 1: Quality check
    print("  [1/5] Checking image quality...")
    result.quality_check = check_image_quality(image_path, marker_cm)
    if not result.quality_check.get("valid", True):
        warnings = result.quality_check.get("warnings", [])
        print(f"    WARNING: {'; '.join(warnings)}")

    # Step 2: Calibration
    print("  [2/5] Detecting calibration marker...")
    if result.quality_check.get("calibration_detected"):
        result.calibration = {
            "detected": True,
            "pixels_per_cm": result.quality_check.get("pixels_per_cm"),
            "method": result.quality_check.get("calibration_method", "ARUCO"),
        }
    else:
        result.calibration = {
            "detected": False,
            "pixels_per_cm": None,
            "method": "NONE",
        }
    print(f"    Calibration: {'detected' if result.calibration['detected'] else 'NOT detected'}")

    # Step 3: Load model and run inference
    print("  [3/5] Running onion detection...")
    if not model_path.exists():
        result.error = (
            f"Model not found at {model_path}.\n"
            "Train first: python ml/train.py\n"
            "Or place weights in model/onion_grader.pt"
        )
        return result

    from ultralytics import YOLO
    model = YOLO(str(model_path))
    result.model_name = model_path.stem
    result.model_version = "1.0"

    yolo_results = model.predict(
        str(image_path),
        conf=conf,
        imgsz=config.IMSIZE,
        verbose=False,
        agnostic_nms=True,
        iou=0.3,
    )
    yolo_result = yolo_results[0]
    boxes = yolo_result.boxes

    if boxes is None or len(boxes) == 0:
        print("    No onions detected.")
        result.total_onions = 0
        result.processing_time_ms = (time.time() - start_time) * 1000
        return result

    n_detected = len(boxes)
    print(f"    Detected {n_detected} onion(s)")

    # Step 4 & 5: Per-onion analysis
    print("  [4/5] Classifying and measuring each onion...")
    pixels_per_cm = result.calibration.get("pixels_per_cm")

    for i in range(n_detected):
        cls_id = int(boxes.cls[i])
        conf_score = float(boxes.conf[i])
        xyxy = boxes.xyxy[i].tolist()
        condition = model.names.get(cls_id, config.UNIFIED_CLASSES[cls_id]
                                     if cls_id < len(config.UNIFIED_CLASSES)
                                     else "unknown")

        # Size estimation
        diameter_cm = None
        size_available = False
        undersized = False

        if pixels_per_cm:
            diameter_cm = estimate_diameter_cm(tuple(xyxy), pixels_per_cm)
            size_available = True
            undersized = diameter_cm < config.UNDERSIZED_THRESHOLD_CM

        # Grading
        final_category, requires_review = grade_onion(
            condition, conf_score, diameter_cm, size_available,
        )

        onion = OnionResult(
            onion_id=f"ONION_{i + 1:03d}",
            bbox=[round(v, 1) for v in xyxy],
            condition=condition,
            condition_confidence=round(conf_score, 4),
            estimated_diameter_cm=round(diameter_cm, 2) if diameter_cm else None,
            undersized=undersized,
            size_available=size_available,
            final_category=final_category,
            requires_review=requires_review,
        )
        result.onions.append(onion)

    # Step 6: Summary statistics
    print("  [5/5] Computing grades and summary...")
    result.total_onions = len(result.onions)

    # Condition counts
    condition_counts = {}
    for onion in result.onions:
        condition_counts[onion.condition] = condition_counts.get(onion.condition, 0) + 1
    result.condition_counts = condition_counts

    # Grade counts
    result.grade_a_count = sum(1 for o in result.onions if o.final_category == "GRADE_A")
    result.urs_count = sum(1 for o in result.onions if o.final_category == "URS")
    result.review_required_count = sum(1 for o in result.onions if o.final_category == "REVIEW_REQUIRED")

    # Percentages
    total = result.total_onions
    result.grade_a_percentage = round((result.grade_a_count / total * 100), 1) if total > 0 else 0.0
    result.urs_percentage = round((result.urs_count / total * 100), 1) if total > 0 else 0.0

    result.processing_time_ms = round((time.time() - start_time) * 1000, 1)

    return result


def draw_results(image_path: str | Path, analysis: ImageAnalysis, output_path: str | Path | None = None) -> str:
    """Draw bounding boxes and labels on the image."""
    image = cv2.imread(str(image_path))
    if image is None:
        return ""

    colors = config.CLASS_COLORS

    for onion in analysis.onions:
        x1, y1, x2, y2 = [int(v) for v in onion.bbox]
        color = colors.get(onion.condition, (200, 200, 200))

        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # Label
        label = f"{onion.onion_id}: {onion.condition} ({onion.condition_confidence:.0%})"
        if onion.estimated_diameter_cm:
            label += f" {onion.estimated_diameter_cm:.1f}cm"
        label += f" [{onion.final_category}]"

        # Background for text
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(image, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Summary at top
    summary = (
        f"Total: {analysis.total_onions} | "
        f"Grade A: {analysis.grade_a_count} ({analysis.grade_a_percentage}%) | "
        f"URS: {analysis.urs_count} ({analysis.urs_percentage}%) | "
        f"Review: {analysis.review_required_count}"
    )
    cv2.rectangle(image, (0, 0), (len(summary) * 11, 30), (0, 0, 0), -1)
    cv2.putText(image, summary, (5, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Save
    if output_path is None:
        p = Path(image_path)
        output_path = p.parent / f"{p.stem}_analyzed{p.suffix}"
    else:
        output_path = Path(output_path)

    cv2.imwrite(str(output_path), image)
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", help="path to onion image")
    parser.add_argument("--model", default=None, help="model weights path")
    parser.add_argument("--conf", type=float, default=None, help="confidence threshold")
    parser.add_argument("--output", default=None, help="output directory for annotated image")
    parser.add_argument("--json", action="store_true", help="print full JSON result")
    args = parser.parse_args()

    print(f"\nAnalyzing: {args.image}\n")
    analysis = analyze_image(args.image, model_path=args.model, conf_threshold=args.conf)

    if analysis.error:
        print(f"ERROR: {analysis.error}")
        sys.exit(1)

    # Draw annotated image
    out_dir = Path(args.output) if args.output else Path(args.image).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = draw_results(args.image, analysis, out_dir / f"{Path(args.image).stem}_analyzed.jpg")
    if annotated:
        print(f"\nAnnotated image saved -> {annotated}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"  RESULTS for {Path(args.image).name}")
    print(f"{'='*60}")
    print(f"  Total onions      : {analysis.total_onions}")
    print(f"  Grade A           : {analysis.grade_a_count} ({analysis.grade_a_percentage}%)")
    print(f"  URS               : {analysis.urs_count} ({analysis.urs_percentage}%)")
    print(f"  Review required   : {analysis.review_required_count}")
    print(f"  Calibration       : {'Yes (' + str(round(analysis.calibration['pixels_per_cm'], 1)) + ' px/cm)' if analysis.calibration['detected'] else 'No'}")
    print(f"  Processing time   : {analysis.processing_time_ms:.0f}ms")
    print(f"\n  Condition breakdown:")
    for cond, count in sorted(analysis.condition_counts.items()):
        print(f"    {cond:>12}: {count}")
    print(f"\n  Per-onion details:")
    for onion in analysis.onions:
        size_str = f"{onion.estimated_diameter_cm:.1f}cm" if onion.estimated_diameter_cm else "N/A"
        print(f"    {onion.onion_id}: {onion.condition} ({onion.condition_confidence:.0%}) "
              f"size={size_str} -> {onion.final_category}")
    print(f"{'='*60}")

    if args.json:
        print("\nFull JSON:")
        print(json.dumps(asdict(analysis), indent=2, default=str))


if __name__ == "__main__":
    main()
