"""Show live hand landmarks and predict one sign after Space."""

from pathlib import Path
from time import monotonic

import cv2
import joblib
import mediapipe as mp
import numpy as np

from main import IMAGE_SIZE, NUM_FRAMES, WORDS, build_feature_extractor, extract_features
from train_ensemble import blend, hand_features_from_frames, probabilities

ROOT = Path(__file__).resolve().parent
WINDOW = "ASL Webcam"
RECORD_SECONDS = 2


def predict_clip(frames, tracker, extractor, bundle):
    indices = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=int)
    rgb_frames = [
        cv2.cvtColor(
            cv2.resize(frames[i], (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2RGB
        )
        for i in indices
    ]
    video_features = extract_features([np.stack(rgb_frames)], extractor).mean(axis=1)
    video_scores = probabilities(bundle["video_model"], video_features)
    hand_features, found = hand_features_from_frames(frames, tracker)
    if not found:
        return bundle["words"][int(video_scores[0].argmax())], "video only"

    hand_scores = probabilities(bundle["hand_model"], hand_features[None, :])
    scores = blend(video_scores, hand_scores, np.array([found]), bundle["hand_weight"])
    return bundle["words"][int(scores[0].argmax())], "ensemble"


def main():
    model_path = ROOT / "sign_ensemble.joblib"
    tracker_path = ROOT / "hand_landmarker.task"
    if not model_path.is_file():
        raise SystemExit("Run python train_ensemble.py to create sign_ensemble.joblib.")
    if not tracker_path.is_file():
        raise SystemExit("Put hand_landmarker.task next to webcam.py.")

    bundle = joblib.load(model_path)
    if list(bundle["words"]) != list(WORDS):
        raise SystemExit("The saved sign list has changed. Rerun train_ensemble.py.")

    extractor = build_feature_extractor()
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(tracker_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )

    camera = cv2.VideoCapture(0)
    frames = []
    deadline = None
    message = "SPACE to record | Q to quit"

    try:
        if not camera.isOpened():
            raise SystemExit("Could not open the webcam. Close other camera apps and try again.")

        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read a frame from the webcam.")
                    break

                if deadline is not None:
                    # Keep the original frame. Draw dots only on the preview.
                    frames.append(frame.copy())
                    if monotonic() >= deadline:
                        word, source = predict_clip(frames, tracker, extractor, bundle)
                        message = f"Guess: {word} ({source}) | SPACE to retry"
                        frames.clear()
                        deadline = None

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                preview = frame.copy()
                height, width = preview.shape[:2]
                for hand in result.hand_landmarks:
                    for point in hand:
                        center = (int(point.x * width), int(point.y * height))
                        cv2.circle(preview, center, 4, (0, 255, 0), -1)

                preview = cv2.flip(preview, 1)
                cv2.putText(
                    preview, message, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 0), 2,
                )
                cv2.imshow(WINDOW, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" ") and deadline is None:
                    frames.clear()
                    deadline = monotonic() + RECORD_SECONDS
                    message = "Recording... sign now"
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
