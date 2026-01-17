Gesture-Controlled Computer System Roadmap
==========================================

Goal
----
Extend ISL recognition into a gesture-controlled system for basic tasks
like play/pause, volume control, window navigation, and pointer movement.

Phase 1: Stable Hand Tracking
-----------------------------
- Integrate MediaPipe Hands for robust landmark extraction.
- Add a `gesture_tracking.py` module to track landmarks over time.
- Store short sequences of landmarks for temporal gestures.

Phase 2: Gesture Vocabulary
---------------------------
- Define a small gesture set for computer control.
- Collect labeled sequences (5-10 gestures).
- Train a temporal model (LSTM/1D CNN/Transformer).

Phase 3: Action Mapping
-----------------------
- Map recognized gestures to OS actions (play/pause, volume, switch tabs).
- Add a safety layer (debounce + confidence thresholds).

Phase 4: Continuous Mode
------------------------
- Combine alphabets/words/gestures into a unified pipeline.
- Add a UI toggle to switch modes.
- Provide a calibration flow per user for accuracy.
