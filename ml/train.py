"""
Train YOLOv8 on the onion dataset.

Auto-detects GPU/CPU. Finds the best available dataset automatically.
Uses yolov8s by default for fast CPU training.

Usage:
    python ml/train.py                         # defaults from config.py
    python ml/train.py --model yolov8n.pt      # nano model (fastest on CPU)
    python ml/train.py --epochs 100 --batch 4  # overnight training
    python ml/train.py --data path/to/data.yaml # custom dataset
    python ml/train.py --resume                # resume from checkpoint
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import config  # noqa: E402


def find_dataset() -> Path:
    """Find the best available dataset (synthetic or merged)."""
    candidates = [
        config.SYNTHETIC_DIR / "data.yaml",
        config.MERGED_YAML,
        config.DATA_DIR / "onion_balanced" / "data.yaml",
    ]
    for p in candidates:
        if p.exists():
            return p
    sys.exit(
        "No dataset found. Create one first:\n"
        "  python ml/generate_synthetic_data.py          # quick synthetic dataset\n"
        "  python ml/download_dataset.py --secondary     # download from Roboflow\n"
        "  python ml/merge_datasets.py                   # merge downloaded datasets"
    )
    return Path()  # unreachable


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", default=config.MODEL_WEIGHTS,
                        help="backbone weights (default: yolov8s.pt)")
    parser.add_argument("--data", default=None,
                        help="path to data.yaml (auto-detected if not given)")
    parser.add_argument("--epochs", type=int, default=config.TRAIN_ARGS["epochs"])
    parser.add_argument("--batch", type=int, default=config.TRAIN_ARGS["batch"])
    parser.add_argument("--imgsz", type=int, default=config.TRAIN_ARGS["imgsz"])
    parser.add_argument("--device", default=None,
                        help="torch device: '0' for GPU, 'cpu' for CPU (default: auto)")
    parser.add_argument("--resume", action="store_true",
                        help="resume from last checkpoint")
    args = parser.parse_args()

    data_yaml = Path(args.data) if args.data else find_dataset()
    if not data_yaml.exists():
        sys.exit(f"Dataset not found: {data_yaml}")

    # Detect device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "0"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU detected: {gpu_name}")
    else:
        device = "cpu"
        print("WARNING: No GPU. Training on CPU will be slow (~5-10 min for 50 epochs).")
        print("  Tip: Use --model yolov8n.pt for faster training, or train overnight.")

    from ultralytics import YOLO

    # Build training args (only pass valid YOLO kwargs)
    train_args = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "project": str(config.RUNS_DIR),
        "name": "onion_grading",
        "patience": config.TRAIN_ARGS["patience"],
        "augment": True,
        "mosaic": 1.0,
        "mixup": 0.15,
        "copy_paste": 0.3,
        "degrees": 15,
        "hsv_h": 0.02,
        "hsv_v": 0.4,
        "save_period": 10,
        "exist_ok": False,
        "seed": 42,
    }

    print(f"\n{'='*60}")
    print(f"  Model    : {args.model}")
    print(f"  Dataset  : {data_yaml}")
    print(f"  Device   : {device}")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Batch    : {args.batch}")
    print(f"  Image sz : {args.imgsz}")
    print(f"{'='*60}\n")

    model = YOLO(args.model)

    if args.resume:
        last = config.RUNS_DIR / "onion_grading" / "weights" / "last.pt"
        if last.exists():
            model = YOLO(str(last))
            print(f"Resuming from: {last}")
        else:
            print("No checkpoint found. Starting fresh.")

    results = model.train(**train_args)

    # Copy best weights to model/ directory
    best = config.RUNS_DIR / "onion_grading" / "weights" / "best.pt"
    if best.exists():
        shutil.copy2(best, config.FINAL_WEIGHTS)
        print(f"\nBest model saved -> {config.FINAL_WEIGHTS}")
    else:
        print(f"\nbest.pt not found at {best} -- check runs/ output.")

    print("\nNext steps:")
    print("  python ml/evaluate.py                # evaluate the model")
    print("  python ml/inference.py image.jpg     # run inference on an image")


if __name__ == "__main__":
    main()
