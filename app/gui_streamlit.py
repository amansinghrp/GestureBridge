from __future__ import annotations

from pathlib import Path
import sys
import time

import streamlit as st
import cv2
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
from src.predict import load_model_and_labels, predict_image
from src.word_yolo import load_yolo_model, predict_word_from_frame, predict_word_from_image


st.set_page_config(page_title="ISL Detector", layout="centered")
st.title("GestureBridge")

st.write(
    "Choose a model, capture a hand sign, and get the prediction with confidence."
)

model_choice = st.selectbox("Model", ["Alphabets", "Words"])

if model_choice == "Alphabets":
    model_path = ALPHABET_MODEL_PATH
    labels_path = ALPHABET_LABELS_PATH
else:
    model_path = WORDS_MODEL_PATH
    labels_path = WORDS_LABELS_PATH



@st.cache_resource
def get_model(model_path: Path, labels_path: Path):
    return load_model_and_labels(model_path, labels_path)


@st.cache_resource
def get_yolo_model(model_path: Path):
    return load_yolo_model(model_path)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
camera_image = st.camera_input("Or capture from webcam")
live_enabled = st.checkbox("Live prediction (webcam)", value=True)
mirror_webcam = st.checkbox("Mirror webcam", value=True)
crop_scale = st.slider(
    "Live crop size (center square)",
    min_value=0.4,
    max_value=1.0,
    value=0.7,
    step=0.05,
)

image_source = uploaded_file if uploaded_file is not None else camera_image

if image_source is not None:
    image = Image.open(image_source)
    st.image(image, caption="Input image", use_column_width=True)

    try:
        if model_choice == "Words":
            yolo_model = get_yolo_model(Path(WORDS_YOLO_MODEL_PATH))
            label, confidence, annotated = predict_word_from_image(yolo_model, image)
            st.image(annotated[:, :, ::-1], caption="Detections", use_column_width=True)
            st.success(f"Prediction: {label} ({confidence:.2%})")
        else:
            model, labels = get_model(Path(model_path), Path(labels_path))
            label, confidence = predict_image(model, labels, image)
            st.success(f"Prediction: {label} ({confidence:.2%})")
    except FileNotFoundError:
        st.error("Model files not found. Train the model first.")
elif live_enabled:
    try:
        if model_choice == "Words":
            yolo_model = get_yolo_model(Path(WORDS_YOLO_MODEL_PATH))
        else:
            model, labels = get_model(Path(model_path), Path(labels_path))
    except FileNotFoundError:
        st.error("Model files not found. Train the model first.")
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Could not open webcam.")
        else:
            ret, frame = cap.read()
            cap.release()
            if ret:
                if mirror_webcam:
                    frame = cv2.flip(frame, 1)

                if model_choice == "Words":
                    label, confidence, annotated = predict_word_from_frame(yolo_model, frame)
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    st.image(rgb, caption="Live detections", use_column_width=True)
                    st.success(f"Prediction: {label} ({confidence:.2%})")
                else:
                    h, w = frame.shape[:2]
                    side = int(min(h, w) * crop_scale)
                    x0 = max((w - side) // 2, 0)
                    y0 = max((h - side) // 2, 0)
                    cropped = frame[y0 : y0 + side, x0 : x0 + side]

                    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
                    image = Image.fromarray(rgb)
                    label, confidence = predict_image(model, labels, image)
                    st.image(rgb, caption="Live frame", use_column_width=True)
                    st.success(f"Prediction: {label} ({confidence:.2%})")

                time.sleep(0.15)
                st.rerun()
            else:
                st.error("Could not read from webcam.")
else:
    st.info("Enable live prediction or upload an image.")
