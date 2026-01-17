from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALPHABET_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download an ISL alphabet dataset from Kaggle."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Kaggle dataset slug, e.g. username/dataset-name",
    )
    parser.add_argument(
        "--out",
        default=str(ALPHABET_DIR),
        help="Output directory for the dataset",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "Kaggle CLI not found. Install it and set your API token:\n"
            "pip install kaggle\n"
            "Place kaggle.json in ~/.kaggle/"
        )

    zip_path = out_dir / "alphabet_dataset.zip"
    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            args.dataset,
            "-p",
            str(out_dir),
            "--force",
        ],
        check=True,
    )

    if zip_path.exists():
        shutil.unpack_archive(str(zip_path), str(out_dir))
        zip_path.unlink()

    print(f"Dataset downloaded and extracted to: {out_dir}")


if __name__ == "__main__":
    main()
