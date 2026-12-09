"""
Image quality checks before sending for AI analysis.

Performs blur detection, brightness check, resolution check,
and calibration marker detection.

Usage:
    from ml.image_quality import check_image_quality
    result = check_image_quality(image_path)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    from ml.aruco_calibration import detect_calibration
except ImportError:
    from aruco_calibration import detect_calibration


def check_blur(image: np.ndarray, threshold: float = 100.0) -> dict:
    """Laplacian variance blur detection. Lower = blurrier."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return {
        "is_blurry": laplacian_var < threshold,
        "blur_score": float(laplacian_var),
        "threshold": threshold,
    }


def check_brightness(image: np.ndarray, min_brightness: int = 40, max_brightness: int = 220) -> dict:
    """Check if image is too dark or too bright."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    mean_brightness = float(np.mean(gray))
    return {
        "brightness_ok": min_brightness <= mean_brightness <= max_brightness,
        "brightness": mean_brightness,
        "too_dark": mean_brightness < min_brightness,
        "too_bright": mean_brightness > max_brightness,
    }


def check_resolution(image: np.ndarray, min_dim: int = 300) -> dict:
    """Check if image meets minimum resolution."""
    h, w = image.shape[:2]
    return {
        "resolution_ok": min(h, w) >= min_dim,
        "width": w,
        "height": h,
        "min_dimension": min(h, w),
    }


def count_onion_candidates(image: np.ndarray) -> dict:
    """Rough count of circular blobs (onion candidates) in the image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
        param1=50, param2=30, minRadius=15, maxRadius=150,
    )
    count = 0 if circles is None else len(circles[0])
    return {
        "estimated_onion_count": count,
        "warning": "Too few onions detected. Add more onions for better batch analysis." if count < 2 else "",
    }


def check_image_quality(
    image_path: str | Path,
    marker_length_cm: float = 4.0,
) -> dict:
    """
    Run all quality checks on an image.

    Returns a dict with all check results and an overall quality status.
    """
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        return {
            "valid": False,
            "error": f"Could not read image: {image_path}",
        }

    blur = check_blur(image)
    brightness = check_brightness(image)
    resolution = check_resolution(image)
    calibration = detect_calibration(image, marker_length_cm)
    onion_count = count_onion_candidates(image)

    # Build warnings
    warnings = []
    if blur["is_blurry"]:
        warnings.append("Image is too blurry. Please capture again with steady hands.")
    if brightness["too_dark"]:
        warnings.append("Image is too dark. Increase lighting or move to a brighter area.")
    if brightness["too_bright"]:
        warnings.append("Image is overexposed. Reduce lighting or avoid direct sunlight.")
    if not resolution["resolution_ok"]:
        warnings.append(f"Image resolution too low ({resolution['width']}x{resolution['height']}). Use higher quality camera settings.")
    if not calibration["detected"]:
        warnings.append("Calibration marker not detected. Onion size cannot be accurately estimated.")
    if onion_count["warning"]:
        warnings.append(onion_count["warning"])

    is_critical = blur["is_blurry"] or not resolution["resolution_ok"]

    return {
        "valid": not is_critical,
        "is_blurry": blur["is_blurry"],
        "blur_score": blur["blur_score"],
        "brightness_ok": brightness["brightness_ok"],
        "brightness": brightness["brightness"],
        "resolution_ok": resolution["resolution_ok"],
        "width": resolution["width"],
        "height": resolution["height"],
        "calibration_detected": calibration["detected"],
        "pixels_per_cm": calibration["pixels_per_cm"],
        "calibration_method": calibration["method"],
        "estimated_onion_count": onion_count["estimated_onion_count"],
        "warnings": warnings,
    }
