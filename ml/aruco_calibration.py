"""
ArUco marker detection and pixel-to-cm calibration.

Detects a known-size ArUco marker in an image and computes pixels-per-cm
for accurate physical size estimation.

Usage:
    from ml.aruco_calibration import detect_calibration
    result = detect_calibration(image)
"""

from __future__ import annotations

import cv2
import numpy as np

# OpenCV 4.10+ ArUco API
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)


def detect_calibration(
    image: np.ndarray,
    marker_length_cm: float = 4.0,
) -> dict:
    """
    Detect ArUco marker and compute pixels-per-cm.

    Returns:
        {
            "detected": bool,
            "pixels_per_cm": float | None,
            "marker_corners": list | None,
            "method": str,
        }
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    corners, ids, rejected = ARUCO_DETECTOR.detectMarkers(gray)

    if ids is None or len(corners) == 0:
        return {
            "detected": False,
            "pixels_per_cm": None,
            "marker_corners": None,
            "method": "NONE",
        }

    # Use the first detected marker
    marker_corners = corners[0][0]  # shape: (4, 2)
    corner_list = marker_corners.tolist()

    # Compute the side length in pixels (average of two sides)
    side1 = np.linalg.norm(marker_corners[0] - marker_corners[1])
    side2 = np.linalg.norm(marker_corners[1] - marker_corners[2])
    side3 = np.linalg.norm(marker_corners[2] - marker_corners[3])
    side4 = np.linalg.norm(marker_corners[3] - marker_corners[0])
    avg_side_px = (side1 + side2 + side3 + side4) / 4.0

    pixels_per_cm = avg_side_px / marker_length_cm

    return {
        "detected": True,
        "pixels_per_cm": float(pixels_per_cm),
        "marker_corners": corner_list,
        "method": "ARUCO",
    }


def estimate_diameter_cm(
    bbox: tuple[float, float, float, float],
    pixels_per_cm: float,
) -> float:
    """Estimate onion diameter in cm from bounding box and calibration."""
    x1, y1, x2, y2 = bbox
    width_px = x2 - x1
    height_px = y2 - y1
    diameter_px = max(width_px, height_px)
    return diameter_px / pixels_per_cm


def draw_calibration_overlay(
    image: np.ndarray,
    cal_result: dict,
) -> np.ndarray:
    """Draw calibration marker detection on the image."""
    overlay = image.copy()
    if cal_result["detected"] and cal_result["marker_corners"]:
        corners = np.array(cal_result["marker_corners"], dtype=np.int32)
        cv2.polylines(overlay, [corners], True, (0, 255, 0), 3)
        cx = int(np.mean(corners[:, 0]))
        cy = int(np.mean(corners[:, 1]))
        text = f"px/cm: {cal_result['pixels_per_cm']:.1f}"
        cv2.putText(overlay, text, (cx - 40, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.putText(overlay, "No calibration marker", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return overlay
