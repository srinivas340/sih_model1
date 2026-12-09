"""
Merge multiple YOLO-format onion datasets into one unified 5-class set.

The datasets use different class vocabularies, so every label file is
remapped by CLASS NAME into the unified set:

    healthy, rotten, sprouted, damaged, undersized

Label indexes are looked up from each dataset's own data.yaml 'names'
list, so this is robust to class-ordering differences. Images are copied
along with their remapped labels into data/merged/{train,val,test} and a
single data.yaml (with the unified class list) is written.

Usage:
    python ml/merge_datasets.py                  # merge both datasets
    python ml/merge_datasets.py --skip-secondary

Adjust PRIMARY_CLASS_MAP / SECONDARY_CLASS_MAP below if a different
semantic mapping matches your data better.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402

# ---------------------------------------------------------------------------
# Class-name -> unified-class-name mappings (edit if needed)
# ---------------------------------------------------------------------------
PRIMARY_CLASS_MAP: dict[str, str] = {
    "onion": "healthy",
    "Black smut": "damaged",
    "double_split": "damaged",
    "Spoiled": "rotten",
    "sprouted": "sprouted",
    "Staining": "damaged",
}

SECONDARY_CLASS_MAP: dict[str, str] = {
    "onion": "healthy",
    "blackmutinfected": "damaged",
    "cuts": "damaged",
    "discoloured": "damaged",
    "rooted": "damaged",
    "rotten": "rotten",
    "sprouted": "sprouted",
    "stem": "damaged",
}


# ---------------------------------------------------------------------------
# Core logic (testable without network)
# ---------------------------------------------------------------------------

def load_names(data_yaml: Path) -> list[str] | None:
    """Return the class-name list from a dataset's data.yaml, or None."""
    if not data_yaml.exists():
        return None
    with data_yaml.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    names = cfg.get("names")
    if isinstance(names, list):
        return [str(n) for n in names]
    if isinstance(names, dict):
        return [str(names[i]) for i in range(len(names))]
    return None


def remap_label_text(
    text: str,
    names: list[str],
    class_map: dict[str, str],
    target_to_id: dict[str, int],
) -> tuple[list[str], Counter]:
    """Remap a single YOLO label file's text; returns lines and class counts."""
    out_lines: list[str] = []
    counts: Counter = Counter()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            orig_id = int(parts[0])
        except ValueError:
            continue
        orig_name = names[orig_id] if 0 <= orig_id < len(names) else parts[0]
        target = class_map.get(orig_name)
        if target is None or target not in target_to_id:
            continue  # unmapped class -> drop the box
        counts[target] += 1
        out_lines.append(" ".join([str(target_to_id[target]), *parts[1:]]))
    return out_lines, counts


def remap_and_merge(
    dataset_dir: Path,
    class_map: dict[str, str],
    merged_dir: Path,
    target_to_id: dict[str, int],
) -> Counter:
    """Merge one YOLO-format dataset into `merged_dir` under the unified set."""
    names = load_names(dataset_dir / "data.yaml")
    if names is None:
        print(f"  !! No data.yaml in {dataset_dir} -- skipping")
        return Counter()

    # Warn early: source classes the mapping does not handle.
    mapped = set(class_map)
    unmapped = [n for n in names if n not in mapped]
    if unmapped:
        print(f"  !! Unmapped source classes (their boxes will be dropped): "
              f"{unmapped}")

    overall: Counter = Counter()
    for split, img_dir, lbl_dir in _split_dirs(dataset_dir):
        counts = _merge_split(split, img_dir, lbl_dir, names, class_map,
                              target_to_id, merged_dir)
        overall.update(counts)
    return overall


def _split_dirs(dataset_dir: Path):
    # Roboflow exports use 'valid' for validation; ultralytics expects 'val'.
    for split in ("train", "val", "valid", "test"):
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        if img_dir.is_dir() and lbl_dir.is_dir():
            yield ("val" if split == "valid" else split), img_dir, lbl_dir


def _merge_split(split, img_dir, lbl_dir, names, class_map, target_to_id,
                 merged_dir) -> Counter:
    out_img = merged_dir / split / "images"
    out_lbl = merged_dir / split / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    counts: Counter = Counter()
    missing_images = 0
    for lbl_file in sorted(lbl_dir.glob("*.txt")):
        stem = lbl_file.stem
        src_img = next(
            (img_dir / f"{stem}{ext}" for ext in (".jpg", ".png", ".jpeg")
             if (img_dir / f"{stem}{ext}").exists()),
            None,
        )
        if src_img is None:
            missing_images += 1
            continue

        out_lines, split_counts = remap_label_text(
            lbl_file.read_text(encoding="utf-8"), names, class_map,
            target_to_id,
        )
        if not out_lines:
            continue  # everything was unmapped -> nothing usable
        counts.update(split_counts)
        shutil.copy2(src_img, out_img / src_img.name)
        (out_lbl / f"{stem}.txt").write_text(
            "\n".join(out_lines), encoding="utf-8"
        )

    if missing_images:
        print(f"  !! {split}: skipped {missing_images} label(s) without images")
    return counts


def write_merged_yaml(merged_dir: Path, class_names: list[str]) -> None:
    merged_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = {
        "path": str(merged_dir),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(class_names),
        "names": class_names,
    }
    (merged_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-secondary", action="store_true",
        help="merge only the primary dataset",
    )
    args = parser.parse_args()

    sources = [(config.PRIMARY_LOCAL, PRIMARY_CLASS_MAP, "primary (Onion Grading)")]
    if not args.skip_secondary:
        sources.append(
            (config.SECONDARY_LOCAL, SECONDARY_CLASS_MAP,
             "secondary (Onion Disease)")
        )

    target_to_id = {name: i for i, name in enumerate(config.UNIFIED_CLASSES)}
    merged = config.MERGED_DIR
    overall: Counter = Counter()

    for dataset_dir, class_map, label in sources:
        if not dataset_dir.is_dir():
            print(f"!! {label} dataset not found at {dataset_dir}")
            print("   Run: python ml/download_dataset.py" +
                  ("" if args.skip_secondary else " --secondary"))
            continue
        print(f"Merging {label} -> {merged}")
        overall.update(
            remap_and_merge(dataset_dir, class_map, merged, target_to_id)
        )

    if not overall:
        sys.exit("No datasets were merged -- check dataset paths above.")

    write_merged_yaml(merged, config.UNIFIED_CLASSES)

    print("\n--- Unified dataset class-instance counts (all splits) ---")
    total = sum(overall.values()) or 1
    largest = max(overall.values())
    for name in config.UNIFIED_CLASSES:
        c = overall.get(name, 0)
        pct = c / total * 100
        flag = "  <-- <10%% of largest class: needs more data" if (
            c > 0 and c / largest < 0.10) else ""
        print(f"  {name:>12}: {c:>6}  ({pct:5.1f}%){flag}")

    print(f"\nMerged data.yaml -> {config.MERGED_YAML}")
    print("Next step: python ml/check_balance.py  (then)  python ml/train.py")


if __name__ == "__main__":
    main()