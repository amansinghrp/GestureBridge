from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALPHABET_LABELS_PATH,
    ALPHABET_MODEL_PATH,
    WORDS_LABELS_PATH,
    WORDS_MODEL_PATH,
)
from src.predict import load_model_and_labels, predict_image


st.set_page_config(page_title="ISL Detector", layout="centered")
st.title("ISL Sign Language Detection")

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

st.caption(f"Model path: {model_path}")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
camera_image = st.camera_input("Or capture from webcam")

image_source = uploaded_file if uploaded_file is not None else camera_image

if image_source is not None:
    image = Image.open(image_source)
    st.image(image, caption="Input image", use_column_width=True)

    try:
        model, labels = load_model_and_labels(Path(model_path), Path(labels_path))
        label, confidence = predict_image(model, labels, image)
        st.success(f"Prediction: {label} ({confidence:.2%})")
    except FileNotFoundError:
        st.error("Model files not found. Train the model first.")
else:
    st.info("Provide an image to run prediction.")
