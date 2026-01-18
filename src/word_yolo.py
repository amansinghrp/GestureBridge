from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from ultralytics import YOLO


def load_yolo_model(model_path: Path) -> YOLO:
    if not model_path.exists():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")
    return YOLO(str(model_path))


def predict_word_from_frame(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf: float = 0.4,
    iou: float = 0.45,
    max_det: int = 5,
) -> Tuple[str, float, np.ndarray]:
    results = model.predict(
        frame_bgr, conf=conf, iou=iou, max_det=max_det, verbose=False
    )

    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return "no_detection", 0.0, results[0].plot()

    boxes = results[0].boxes
    confidences = boxes.conf.cpu().numpy()
    best_idx = int(np.argmax(confidences))
    class_id = int(boxes.cls[best_idx].item())
    label = model.names.get(class_id, f"class_{class_id}")
    confidence = float(confidences[best_idx])
    annotated = results[0].plot()
    return label, confidence, annotated


def predict_word_from_image(
    model: YOLO,
    image: Image.Image,
    conf: float = 0.4,
    iou: float = 0.45,
    max_det: int = 5,
) -> Tuple[str, float, np.ndarray]:
    rgb = np.array(image.convert("RGB"))
    bgr = rgb[:, :, ::-1].copy()
    return predict_word_from_frame(model, bgr, conf=conf, iou=iou, max_det=max_det)
