from __future__ import annotations

from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ALPHABET_DIR = DATA_DIR / "alphabets"
WORDS_DIR = DATA_DIR / "words"
MODELS_DIR = PROJECT_ROOT / "models"

ALPHABET_MODEL_PATH = MODELS_DIR / "alphabet_model.keras"
ALPHABET_LABELS_PATH = MODELS_DIR / "alphabet_labels.json"

WORDS_MODEL_PATH = MODELS_DIR / "words_model.keras"
WORDS_LABELS_PATH = MODELS_DIR / "words_labels.json"
WORDS_YOLO_MODEL_PATH = MODELS_DIR / "best.pt"

DEFAULT_WORD_LIST = ["hello", "thanks", "sorry", "yes", "no"]


def load_word_list() -> list[str]:
    word_list_path = WORDS_DIR / "word_list.json"
    if not word_list_path.exists():
        return DEFAULT_WORD_LIST
    with word_list_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("words", DEFAULT_WORD_LIST)
