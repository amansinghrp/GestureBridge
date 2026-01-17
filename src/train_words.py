from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import WORDS_DIR, WORDS_MODEL_PATH, WORDS_LABELS_PATH
from src.training import train_image_classifier


def resolve_dataset_root(dataset_dir: Path) -> Path:
    if not dataset_dir.exists():
        return dataset_dir

    subdirs = [p for p in dataset_dir.iterdir() if p.is_dir()]
    if len(subdirs) == 1:
        nested = subdirs[0]
        nested_subdirs = [p for p in nested.iterdir() if p.is_dir()]
        if nested_subdirs:
            return nested
    return dataset_dir


def main() -> None:
    dataset_root = resolve_dataset_root(WORDS_DIR)
    train_image_classifier(
        dataset_dir=dataset_root,
        model_out=WORDS_MODEL_PATH,
        labels_out=WORDS_LABELS_PATH,
        batch_size=8,
        epochs=30,
        validation_split=0.0,
        use_strong_augmentation=True,
    )


if __name__ == "__main__":
    main()
