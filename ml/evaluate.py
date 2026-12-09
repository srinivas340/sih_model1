"""
Evaluate a trained YOLOv8 model with per-class metrics, confusion matrix,
and business metrics (Grade A accuracy, URS accuracy).

Checks only mAP50 can hide a badly underperforming single class.
Always inspect per-class, especially "undersized" which is hardest.

Usage:
    python ml/evaluate.py                           # uses model/onion_grader.pt
    python ml/evaluate.py --model runs/onion_grading/weights/best.pt
    python ml/evaluate.py --data data/synthetic/data.yaml
    python ml/evaluate.py --output metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", default=str(config.FINAL_WEIGHTS),
        help="path to trained .pt weights",
    )
    parser.add_argument(
        "--data", default=None, type=str,
        help="override the evaluation dataset (default: embedded in model)",
    )
    parser.add_argument(
        "--output", default=None, type=str,
        help="save metrics to JSON file",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}\n"
                 "Train first (python ml/train.py) or pass --model with a path.")

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(data=args.data) if args.data else model.val()

    # ── Detection Metrics ──
    print(f"\n{'='*60}")
    print(f"  EVALUATION: {model_path.name}")
    print(f"{'='*60}")
    print(f"  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")

    # ── Per-Class mAP50 ──
    print(f"\n{'='*60}")
    print("  PER-CLASS mAP50")
    print(f"{'='*60}")
    names = model.names
    per_class = {}
    for idx, m in enumerate(metrics.box.maps):
        name = names.get(idx, str(idx))
        bar = "#" * int(round(m * 40))
        print(f"  {name:<14} {m:.4f}  {bar}")
        per_class[name] = round(float(m), 4)

    # ── Weak Class Warning ──
    weak = [name for name, m in per_class.items() if m < 0.5]
    if weak:
        print(f"\n  WARNING: Classes with mAP50 < 0.5: {weak}")
        print("  Add more training data for these classes.")
    else:
        print("\n  All classes >= 0.5 mAP50 -- solid result.")

    # ── Business Metrics ──
    # These matter because the app must correctly GRADE onions:
    # - A false Grade A = bad onion passes quality check (dangerous)
    # - A false URS = good onion is rejected (wasteful)
    print(f"\n{'='*60}")
    print("  BUSINESS METRICS (Grading Accuracy)")
    print(f"{'='*60}")

    healthy_map = per_class.get("healthy", 0)
    urs_conditions = ["damaged", "rotten", "sprouted", "undersized"]
    avg_urs_map = sum(per_class.get(c, 0) for c in urs_conditions) / max(len(urs_conditions), 1)

    false_grade_a_risk = 1.0 - healthy_map
    false_urs_risk = 1.0 - avg_urs_map

    print(f"  Healthy (Grade A target) mAP50 : {healthy_map:.4f}")
    print(f"  Avg URS conditions mAP50       : {avg_urs_map:.4f}")
    print(f"  False Grade A risk (bad passes): {false_grade_a_risk:.1%}")
    print(f"  False URS risk (good rejected) : {false_urs_risk:.1%}")

    if false_grade_a_risk > 0.3:
        print("  WARNING: High false Grade A risk. Add more healthy class data.")
    if false_urs_risk > 0.3:
        print("  WARNING: High false URS risk. Model may reject good onions.")
    if false_grade_a_risk <= 0.2 and false_urs_risk <= 0.2:
        print("  Good grading accuracy -- both risks are below 20%.")

    # ── Build results dict ──
    results = {
        "model": str(model_path),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_mAP50": per_class,
        "healthy_grade_a_map50": healthy_map,
        "avg_urs_map50": round(avg_urs_map, 4),
        "false_grade_a_risk": round(false_grade_a_risk, 4),
        "false_urs_risk": round(false_urs_risk, 4),
    }

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nMetrics saved -> {out_path}")

    print(f"\n{'='*60}")
    print("Next: python ml/inference.py path/to/image.jpg")


if __name__ == "__main__":
    main()
