from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALPHABET_DIR, ALPHABET_MODEL_PATH
from src.train_alphabet import resolve_dataset_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate alphabet model quickly.")
    parser.add_argument("--samples", type=int, default=2000, help="Max samples to check")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = resolve_dataset_root(ALPHABET_DIR)

    model = tf.keras.models.load_model(ALPHABET_MODEL_PATH, compile=False)

    ds = tf.keras.utils.image_dataset_from_directory(
        dataset_root,
        image_size=(224, 224),
        batch_size=64,
        shuffle=True,
        seed=1337,
    )
    class_names = ds.class_names

    checked = 0
    correct = 0
    for batch_x, batch_y in ds:
        preds = model.predict(batch_x, verbose=0)
        pred_idx = np.argmax(preds, axis=1)
        correct += int(np.sum(pred_idx == batch_y.numpy()))
        checked += batch_y.shape[0]
        if checked >= args.samples:
            break

    accuracy = correct / checked if checked else 0.0
    print(f"Checked {checked} samples. Accuracy: {accuracy:.2%}")

    # Show a few sample predictions for sanity.
    sample_x, sample_y = next(iter(ds))
    sample_preds = model.predict(sample_x, verbose=0)
    for i in range(min(5, sample_x.shape[0])):
        true_label = class_names[int(sample_y[i])]
        pred_label = class_names[int(np.argmax(sample_preds[i]))]
        confidence = float(np.max(sample_preds[i]))
        print(f"True: {true_label} | Pred: {pred_label} ({confidence:.2%})")


if __name__ == "__main__":
    main()
