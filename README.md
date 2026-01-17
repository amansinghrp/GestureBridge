ISL Sign Language Detection System (Alphabets + Words)
======================================================

College-level project for Indian Sign Language (ISL) detection. It supports:
- Alphabet recognition using a public dataset from the internet.
- Word recognition using a custom dataset (5 starter words).
- A simple interactive GUI for prediction.
- A clear expansion path toward a gesture-controlled computer system.

Project Highlights
------------------
1) Alphabets: download a public ISL alphabet dataset (Kaggle or other source).
2) Words: capture your own dataset for 5 words (e.g., hello, thanks, sorry, yes, no).
3) GUI: Streamlit app that accepts a webcam snapshot or image upload.
4) Expansion scope: architecture notes in `docs/roadmap.md`.

Requirements and Version Compatibility
--------------------------------------
This project pins library versions to avoid known conflicts:
- `tensorflow-macos==2.13.1` expects `numpy<=1.24.3`.
- `mediapipe` (optional for expansion) needs `protobuf<4`.
- Streamlit is pinned to avoid breaking API changes.

See `requirements.txt` for the full, compatible set of versions.

Project Structure
-----------------
```
isl-sign-language-system/
  app/                   # Streamlit GUI
  data/
    alphabets/            # Public dataset location
    words/                # Custom word dataset
  docs/                   # Expansion roadmap
  models/                 # Trained model artifacts
  scripts/                # Data download and capture helpers
  src/                    # Training + inference code
  requirements.txt
```

Setup
-----
1) Create and activate a virtual environment.
2) Install dependencies:
   `pip install -r requirements.txt`

Alphabet Dataset (Public)
-------------------------
Use a public ISL alphabet dataset (e.g., Kaggle).
Example (Kaggle):
- Download the dataset using the script:
  `python scripts/download_alphabet_dataset.py --dataset <KAGGLE_DATASET_SLUG>`
- Unzip into `data/alphabets/`.
- If the dataset extracts into a single nested folder (e.g., `data/alphabets/Indian/`),
  the training script will auto-detect and use it.

Word Dataset (Custom, 5 Words)
------------------------------
Default word list is in `data/words/word_list.json`.
Collect images with your webcam:
```
python scripts/collect_words.py --word hello --samples 200
python scripts/collect_words.py --word thanks --samples 200
python scripts/collect_words.py --word sorry --samples 200
python scripts/collect_words.py --word yes --samples 200
python scripts/collect_words.py --word no --samples 200
```
If you only have a few samples per word (e.g., 5), the training script will
use strong augmentation and no validation split, but accuracy will still be
limited. Try to add more samples when possible.

Training
--------
Alphabet model:
`python src/train_alphabet.py`

Word model:
`python src/train_words.py`

Models will be saved under `models/`.
Note: the first run will download MobileNetV2 weights from the internet.

GUI (Interactive)
-----------------
Run the Streamlit app:
`streamlit run app/gui_streamlit.py`

It lets the user capture a snapshot from the webcam or upload an image
and see the predicted class with confidence.

Debugging Predictions
---------------------
If the GUI always predicts the same class, first verify the model on a known
dataset image:
```
python3 scripts/quick_predict.py --image data/alphabets/Indian/A/your_image.jpg --model alphabets
```
If that works but webcam images fail, your live images are likely out of
distribution (lighting, background, hand crop). Try:
- A plain background similar to the dataset.
- Centering the hand and filling most of the frame.
- Consistent lighting.

Expansion: Gesture-Controlled Computer System
----------------------------------------------
See `docs/roadmap.md` for a step-by-step plan to expand this project
to control basic computer tasks using gestures.
