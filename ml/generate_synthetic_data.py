"""
Generate a synthetic balanced onion dataset for training.
Creates 5 classes x 200 images each = 1000 total.
Images include ArUco markers for calibration training.

Usage:
    python ml/generate_synthetic_data.py
    python ml/generate_synthetic_data.py --output data/synthetic --per-class 300
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

# ArUco dictionary for calibration markers
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def draw_aruco_marker(size: int = 200) -> np.ndarray:
    """Draw a single ArUco marker (works with OpenCV 4.10+)."""
    marker = cv2.aruco.generateImageMarker(ARUCO_DICT, 0, size)
    return cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)


def random_onion_color(condition: str) -> tuple[int, int, int]:
    """Return BGR color based on onion condition."""
    if condition == "healthy":
        base = random.choice([(200, 180, 140), (190, 175, 135), (210, 185, 150)])
    elif condition == "rotten":
        base = random.choice([(80, 60, 40), (100, 70, 50), (60, 50, 30)])
    elif condition == "sprouted":
        base = random.choice([(180, 170, 130), (170, 165, 125)])
    elif condition == "damaged":
        base = random.choice([(150, 130, 100), (140, 120, 90), (160, 140, 110)])
    else:  # undersized
        base = random.choice([(180, 170, 150), (170, 160, 140)])
    return base


def draw_onion(
    bg: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    condition: str,
) -> list[str]:
    """Draw a simulated onion on the background. Returns YOLO label lines."""
    color = random_onion_color(condition)
    noise = np.random.randint(-10, 10, 3, dtype=np.int16)
    color = tuple(max(0, min(255, int(c + n))) for c, n in zip(color, noise))

    # Main ellipse
    wobble = random.randint(-5, 5)
    cv2.ellipse(bg, (cx, cy), (radius + wobble, radius - wobble + 2), 0, 0, 360, color, -1)
    # Border
    darker = tuple(max(0, c - 30) for c in color)
    cv2.ellipse(bg, (cx, cy), (radius + wobble, radius - wobble + 2), 0, 0, 360, darker, 2)

    # Condition-specific details
    if condition == "rotten":
        # Dark spots
        for _ in range(random.randint(2, 5)):
            sx = cx + random.randint(-radius // 2, radius // 2)
            sy = cy + random.randint(-radius // 2, radius // 2)
            cv2.circle(bg, (sx, sy), random.randint(3, 8), (30, 20, 10), -1)

    elif condition == "sprouted":
        # Green sprout on top
        sprout_top = (cx + random.randint(-5, 5), cy - radius - random.randint(5, 15))
        cv2.line(bg, (cx, cy - radius), sprout_top, (50, 180, 50), 3)
        cv2.circle(bg, sprout_top, 4, (60, 200, 60), -1)

    elif condition == "damaged":
        # Scratch/cut marks
        for _ in range(random.randint(1, 3)):
            x1 = cx + random.randint(-radius // 2, radius // 2)
            y1 = cy + random.randint(-radius // 2, radius // 2)
            x2 = x1 + random.randint(-15, 15)
            y2 = y1 + random.randint(-15, 15)
            cv2.line(bg, (x1, y1), (x2, y2), (60, 40, 30), 2)

    # YOLO label (class_id, x_center, y_center, width, height) normalized
    class_id = config.UNIFIED_CLASSES.index(condition)
    img_h, img_w = bg.shape[:2]
    label = f"{class_id} {cx/img_w:.6f} {cy/img_h:.6f} {(radius*2)/img_w:.6f} {(radius*2)/img_h:.6f}"
    return [label]


def create_single_onion_image(
    out_img: Path,
    out_lbl: Path,
    condition: str,
    img_size: int = 640,
    include_marker: bool = True,
) -> None:
    """Create one image with 1-3 onions of the same condition."""
    bg = np.ones((img_size, img_size, 3), dtype=np.uint8) * random.randint(220, 250)

    # Place ArUco marker
    labels = []
    if include_marker and random.random() < 0.8:
        marker = draw_aruco_marker(120)
        mx, my = random.randint(10, 30), random.randint(10, 30)
        bg[my:my + 120, mx:mx + 120] = marker

    # Place 1-3 onions
    n_onions = random.choices([1, 2, 3], weights=[0.5, 0.3, 0.2])[0]
    placed = []
    for _ in range(n_onions):
        for attempt in range(20):
            radius = random.randint(25, 55) if condition != "undersized" else random.randint(15, 30)
            cx = random.randint(radius + 20, img_size - radius - 20)
            cy = random.randint(radius + 20, img_size - radius - 20)
            # Check overlap
            overlap = False
            for px, py, pr in placed:
                dist = np.sqrt((cx - px) ** 2 + (cy - py) ** 2)
                if dist < radius + pr + 10:
                    overlap = True
                    break
            if not overlap:
                placed.append((cx, cy, radius))
                labels.extend(draw_onion(bg, cx, cy, radius, condition))
                break

    cv2.imwrite(str(out_img), bg)
    out_lbl.write_text("\n".join(labels), encoding="utf-8")


def create_multi_onion_image(
    out_img: Path,
    out_lbl: Path,
    img_size: int = 640,
) -> None:
    """Create a multi-condition image with 4-8 onions."""
    bg = np.ones((img_size, img_size, 3), dtype=np.uint8) * random.randint(230, 250)

    # ArUco marker
    marker = draw_aruco_marker(120)
    bg[15:135, 15:135] = marker

    n_onions = random.randint(4, 8)
    labels = []
    placed = []

    for _ in range(n_onions):
        condition = random.choice(config.UNIFIED_CLASSES)
        for attempt in range(30):
            radius = random.randint(25, 50) if condition != "undersized" else random.randint(15, 28)
            cx = random.randint(radius + 20, img_size - radius - 20)
            cy = random.randint(radius + 20, img_size - radius - 20)
            overlap = False
            for px, py, pr in placed:
                dist = np.sqrt((cx - px) ** 2 + (cy - py) ** 2)
                if dist < radius + pr + 8:
                    overlap = True
                    break
            if not overlap:
                placed.append((cx, cy, radius))
                labels.extend(draw_onion(bg, cx, cy, radius, condition))
                break

    cv2.imwrite(str(out_img), bg)
    out_lbl.write_text("\n".join(labels), encoding="utf-8")


def generate_dataset(output_dir: Path, per_class: int = 200, multi_count: int = 200) -> None:
    """Generate the complete synthetic dataset."""
    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    idx = 0

    # Per-class single-condition images
    for condition in config.UNIFIED_CLASSES:
        print(f"  Generating {per_class} '{condition}' images...")
        for i in range(per_class):
            img_path = img_dir / f"{condition}_{idx:05d}.jpg"
            lbl_path = lbl_dir / f"{condition}_{idx:05d}.txt"
            create_single_onion_image(img_path, lbl_path, condition, include_marker=(i % 5 != 0))
            idx += 1

    # Multi-condition images (for multi-onion detection)
    print(f"  Generating {multi_count} multi-condition images...")
    for i in range(multi_count):
        img_path = img_dir / f"multi_{idx:05d}.jpg"
        lbl_path = lbl_dir / f"multi_{idx:05d}.txt"
        create_multi_onion_image(img_path, lbl_path)
        idx += 1

    print(f"  Total: {idx} images in {output_dir}")


def split_dataset(source: Path, output_root: Path, train_ratio: float = 0.8, val_ratio: float = 0.15) -> None:
    """Split images into train/val/test."""
    images = sorted((source / "images").glob("*.jpg"))
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split_name, split_images in splits.items():
        out_img = output_root / split_name / "images"
        out_lbl = output_root / split_name / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        for img_path in split_images:
            lbl_path = source / "labels" / (img_path.stem + ".txt")
            if lbl_path.exists():
                import shutil
                shutil.copy2(img_path, out_img / img_path.name)
                shutil.copy2(lbl_path, out_lbl / lbl_path.name)

        print(f"  {split_name}: {len(split_images)} images")


def write_data_yaml(output_root: Path) -> None:
    """Write YOLO data.yaml."""
    import yaml
    data_yaml = {
        "path": str(output_root),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(config.UNIFIED_CLASSES),
        "names": config.UNIFIED_CLASSES,
    }
    (output_root / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(config.SYNTHETIC_DIR),
                        help="output directory for synthetic data")
    parser.add_argument("--per-class", type=int, default=200,
                        help="images per class (default: 200)")
    parser.add_argument("--multi", type=int, default=200,
                        help="multi-onion composite images (default: 200)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    output = Path(args.output)
    raw_dir = output / "raw"

    print("Step 1: Generating synthetic images...")
    generate_dataset(raw_dir, per_class=args.per_class, multi_count=args.multi)

    print("\nStep 2: Splitting into train/val/test...")
    split_dataset(raw_dir, output)

    print("\nStep 3: Writing data.yaml...")
    write_data_yaml(output)

    print(f"\nDataset ready at: {output}")
    print(f"  data.yaml: {output / 'data.yaml'}")
    print("Next: python ml/train.py")


if __name__ == "__main__":
    main()
