"""
Grading engine — centralizes all grading logic in one configurable place.

Rules are loaded from config and can be changed without touching code.
Every report records which grading rule version was used.
"""

from __future__ import annotations

from dataclasses import dataclass

from ml import config


@dataclass
class GradingResult:
    category: str       # GRADE_A | URS | REVIEW_REQUIRED
    reason: str
    rule_version: str = "1.0"


def classify_onion(
    condition: str,
    confidence: float,
    diameter_cm: float | None = None,
    size_available: bool = False,
) -> GradingResult:
    """
    Apply grading rules to a single detected onion.

    Rules (configurable via config.py):
    - GRADE_A: condition=healthy AND (no size info OR diameter in valid range) AND confidence >= threshold
    - URS: condition in [damaged, rotten, sprouted, undersized] OR diameter < undersized threshold
    - REVIEW_REQUIRED: confidence < threshold
    """
    review_threshold = config.REVIEW_CONFIDENCE_THRESHOLD

    # Low confidence → always review
    if confidence < review_threshold:
        return GradingResult(
            category="REVIEW_REQUIRED",
            reason=f"Low confidence ({confidence:.2f} < {review_threshold}). Requires human review.",
        )

    # Healthy onions
    if condition == "healthy":
        if size_available and diameter_cm is not None:
            if diameter_cm < config.UNDERSIZED_THRESHOLD_CM:
                return GradingResult(
                    category="URS",
                    reason=f"Healthy but undersized ({diameter_cm:.1f}cm < {config.UNDERSIZED_THRESHOLD_CM}cm threshold).",
                )
        return GradingResult(
            category="GRADE_A",
            reason=f"Healthy onion with {confidence:.0%} confidence.",
        )

    # Undersized condition from model
    if condition == "undersized":
        return GradingResult(
            category="URS",
            reason=f"Detected as undersized.",
        )

    # Damaged, rotten, sprouted → URS
    if condition in ("damaged", "rotten", "sprouted"):
        return GradingResult(
            category="URS",
            reason=f"Condition '{condition}' — classified as URS.",
        )

    # Unknown condition
    return GradingResult(
        category="REVIEW_REQUIRED",
        reason=f"Unknown condition '{condition}'. Requires human review.",
    )


def compute_summary(onions: list[dict]) -> dict:
    """
    Compute batch-level grading summary from a list of per-onion results.

    Each onion dict should have: condition, confidence, diameter_cm (optional), size_available.
    """
    total = len(onions)
    if total == 0:
        return {
            "total_onions": 0,
            "grade_a_count": 0, "grade_a_percentage": 0.0,
            "urs_count": 0, "urs_percentage": 0.0,
            "review_required_count": 0,
            "condition_counts": {},
        }

    grade_a = urs = review = 0
    conditions = {}

    for onion in onions:
        result = classify_onion(
            condition=onion["condition"],
            confidence=onion["confidence"],
            diameter_cm=onion.get("diameter_cm"),
            size_available=onion.get("size_available", False),
        )

        if result.category == "GRADE_A":
            grade_a += 1
        elif result.category == "URS":
            urs += 1
        else:
            review += 1

        cond = onion["condition"]
        conditions[cond] = conditions.get(cond, 0) + 1

    return {
        "total_onions": total,
        "grade_a_count": grade_a,
        "grade_a_percentage": round(grade_a / total * 100, 1),
        "urs_count": urs,
        "urs_percentage": round(urs / total * 100, 1),
        "review_required_count": review,
        "condition_counts": conditions,
    }
