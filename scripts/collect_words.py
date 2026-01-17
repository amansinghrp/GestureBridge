from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import WORDS_DIR, load_word_list


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect custom word images using a webcam."
    )
    parser.add_argument("--word", required=True, help="Word label to collect")
    parser.add_argument("--samples", type=int, default=200, help="Number of images")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    word = args.word.lower().strip()
    valid_words = [w.lower() for w in load_word_list()]
    if word not in valid_words:
        raise ValueError(f"Word '{word}' not in word_list.json: {valid_words}")

    output_dir = WORDS_DIR / word
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Press SPACE to capture, Q to quit.")
    captured = 0
    last_capture_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        overlay = frame.copy()
        cv2.putText(
            overlay,
            f"Word: {word} | Captured: {captured}/{args.samples}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            overlay,
            "SPACE: capture  Q: quit",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.imshow("ISL Word Capture", overlay)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            now = time.time()
            if now - last_capture_time < 0.2:
                continue
            filename = f"{int(now)}_{captured:04d}.jpg"
            cv2.imwrite(str(output_dir / filename), frame)
            captured += 1
            last_capture_time = now
            if captured >= args.samples:
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {captured} images to {output_dir}")


if __name__ == "__main__":
    main()
