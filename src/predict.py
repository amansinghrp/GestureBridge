from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image


def load_model_and_labels(model_path: Path, labels_path: Path) -> Tuple[tf.keras.Model, list[str]]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels not found: {labels_path}")

    model = tf.keras.models.load_model(model_path, compile=False)
    with labels_path.open("r", encoding="utf-8") as f:
        labels_payload = json.load(f)
    labels = labels_payload.get("labels", [])
    return model, labels


def predict_image(model: tf.keras.Model, labels: list[str], image: Image.Image) -> Tuple[str, float]:
    img = image.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)[0]

    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    label = labels[idx] if idx < len(labels) else "unknown"
    return label, confidence


def predict_topk(
    model: tf.keras.Model,
    labels: list[str],
    image: Image.Image,
    k: int = 5,
) -> List[Tuple[str, float]]:
    img = image.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)[0]

    top_indices = np.argsort(preds)[-k:][::-1]
    results: List[Tuple[str, float]] = []
    for idx in top_indices:
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        results.append((label, float(preds[idx])))
    return results
