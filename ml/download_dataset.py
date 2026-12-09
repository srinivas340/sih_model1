"""
Pull onion datasets from Roboflow Universe in YOLOv8 format.

Usage:
    python ml/download_dataset.py                 # primary dataset only
    python ml/download_dataset.py --secondary     # also pull the 2nd dataset
    python ml/download_dataset.py --list          # print current config only

Requires config.ROBOFLOW_API_KEY (or the ROBOFLOW_API_KEY env var).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402


def ensure_api_key() -> str:
    if not config.ROBOFLOW_API_KEY:
        sys.exit(
            "No Roboflow API key found.\n"
            "Get a free key at https://roboflow.com -> Settings -> API Key\n"
            "then either set the ROBOFLOW_API_KEY environment variable or "
            "fill config.py."
        )
    return config.ROBOFLOW_API_KEY


def download(workspace: str, project: str, version: int) -> Path:
    from roboflow import Roboflow

    rf = Roboflow(api_key=config.ROBOFLOW_API_KEY)
    proj = rf.workspace(workspace).project(project)
    ds = proj.version(version).download("yolov8")
    return Path(ds.location)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--secondary", action="store_true",
        help="also download the second (Onion Disease) dataset",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="print config and exit without downloading",
    )
    args = parser.parse_args()

    if args.list:
        print("Primary  :", config.PRIMARY_WORKSPACE, "/",
              config.PRIMARY_PROJECT, "v", config.PRIMARY_VERSION)
        print("Secondary:", config.SECONDARY_WORKSPACE, "/",
              config.SECONDARY_PROJECT, "v", config.SECONDARY_VERSION)
        print("Target unified classes:", config.UNIFIED_CLASSES)
        return

    ensure_api_key()

    print("Downloading primary dataset (Onion Grading)...")
    loc = download(config.PRIMARY_WORKSPACE, config.PRIMARY_PROJECT,
                   config.PRIMARY_VERSION)
    print(f"Primary dataset -> {loc}")

    if args.secondary:
        print("Downloading secondary dataset (Onion Disease)...")
        loc2 = download(config.SECONDARY_WORKSPACE, config.SECONDARY_PROJECT,
                        config.SECONDARY_VERSION)
        print(f"Secondary dataset -> {loc2}")

    print("\nNext step: python ml/merge_datasets.py")


if __name__ == "__main__":
    main()