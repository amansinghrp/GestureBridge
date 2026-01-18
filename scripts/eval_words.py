from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import WORDS_DIR, WORDS_YOLO_MODEL_PATH
from src.train_words import resolve_dataset_root
from src.word_yolo import load_yolo_model, predict_word_from_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate word model quickly.")
    parser.add_argument("--samples", type=int, default=1000, help="Max samples to check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_dataset_root(WORDS_DIR)
    model_path = "./models/best.pt"
    yolo = load_yolo_model(Path(WORDS_YOLO_MODEL_PATH))

    class_names = sorted([p.name for p in dataset_root.iterdir() if p.is_dir()])

    image_paths = []
    for class_name in class_names:
        class_dir = dataset_root / class_name
        image_paths.extend(list(class_dir.glob("*.jpg")))
        image_paths.extend(list(class_dir.glob("*.jpeg")))
        image_paths.extend(list(class_dir.glob("*.png")))

    np.random.seed(1337)
    np.random.shuffle(image_paths)
    image_paths = image_paths[: args.samples]

    checked = 0
    correct = 0
    samples = []

    for path in image_paths:
        true_label = path.parent.name
        image = Image.open(path)
        pred_label, confidence, _ = predict_word_from_image(yolo, image)
        checked += 1
        if pred_label == true_label:
            correct += 1
        if len(samples) < 5:
            samples.append((true_label, pred_label, confidence))

    accuracy = correct / checked if checked else 0.0
    print(f"Checked {checked} samples. Accuracy: {accuracy:.2%}")

    for true_label, pred_label, confidence in samples:
        print(f"True: {true_label} | Pred: {pred_label} ({confidence:.2%})")


if __name__ == "__main__":
    main()
