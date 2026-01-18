from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALPHABET_LABELS_PATH,
    ALPHABET_MODEL_PATH,
    WORDS_LABELS_PATH,
    WORDS_MODEL_PATH,
    WORDS_YOLO_MODEL_PATH,
)
from src.predict import load_model_and_labels, predict_topk
from src.word_yolo import load_yolo_model, predict_word_from_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quick prediction on an image.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument(
        "--model",
        choices=["alphabets", "words"],
        default="alphabets",
        help="Which model to use",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if args.model == "alphabets":
        model_path = ALPHABET_MODEL_PATH
        labels_path = ALPHABET_LABELS_PATH
    else:
        model_path = WORDS_YOLO_MODEL_PATH

    image = Image.open(image_path)

    if args.model == "alphabets":
        model, labels = load_model_and_labels(model_path, labels_path)
        topk = predict_topk(model, labels, image, k=5)
        print("Top-5 predictions:")
        for label, confidence in topk:
            print(f"{label}: {confidence:.2%}")
    else:
        yolo = load_yolo_model(model_path)
        label, confidence, _ = predict_word_from_image(yolo, image)
        print(f"Prediction: {label} ({confidence:.2%})")


if __name__ == "__main__":
    main()
