"""
Check class-instance balance of a merged YOLO dataset (guide Section 7.2).

Run this BEFORE training. If any class is under ~10% of the largest class's
count, that class needs either more images (own photos) or YOLOv8's
class-weighting options -- otherwise the model will default toward the
majority class when uncertain.

Usage:
    python ml/check_balance.py                                  # merged set
    python ml/check_balance.py --yaml data/onion_grading_v4/data.yaml
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml  # noqa: E402
import config  # noqa: E402


def count_class_instances(labels_dir: Path, class_names: list[str]) -> Counter:
    counts: Counter = Counter()
    if not labels_dir.is_dir():
        print(f"  !! labels dir not found: {labels_dir}")
        return counts
    for label_file in labels_dir.glob("*.txt"):
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                continue
            name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
            counts[name] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaml", default=str(config.MERGED_YAML),
        help="path to the dataset's data.yaml",
    )
    args = parser.parse_args()

    data_yaml = Path(args.yaml)
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base = Path(cfg.get("path", str(data_yaml.parent))) / cfg.get("train", "train/images")
    # Location-independent: the sibling "labels" folder of the images dir.
    labels_dir = base.parent / "labels" if base.name == "images" else base

    names = cfg["names"]
    counts = count_class_instances(labels_dir, names)

    print(f"Dataset: {data_yaml}")
    print(f"Labels : {labels_dir}\n")
    if not counts:
        sys.exit("No class instances found -- check the data.yaml path/split.")

    total = sum(counts.values())
    largest = max(counts.values())
    print(f"{'class':<14} {'instances':>10} {'% of total':>12}   flag")
    print("-" * 46)
    for name in names:
        c = counts.get(name, 0)
        pct = c / total * 100
        flag = "UNDER-REPRESENTED" if c > 0 and c / largest < 0.10 else ""
        print(f"{name:<14} {c:>10} {pct:>11.1f}%   {flag}")
    print(f"{'TOTAL':<14} {total:>10}")


if __name__ == "__main__":
    main()