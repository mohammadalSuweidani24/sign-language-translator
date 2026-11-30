from pathlib import Path
from time import monotonic

import cv2
import joblib
import numpy as np

from main import IMAGE_SIZE, NUM_FRAMES, WORDS
from main import build_feature_extractor, extract_features


def main():
    model_path = Path(__file__).resolve().parent / "sign_model.joblib"
    if not model_path.is_file():
        print("Run python main.py first to save sign_model.joblib.")
        return

    model = joblib.load(model_path)
    extractor = build_feature_extractor()

    camera = cv2.VideoCapture(0)
    frames = []
    recording_until = None
    message = "SPACE to record | Q to quit"

    try:
        if not camera.isOpened():
            print("Could not open the webcam. Check camera permissions.")
            return

        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break

            if recording_until is not None:
                small = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
                frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

                if monotonic() >= recording_until:
                    indices = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=int)
                    clip = np.stack([frames[i] for i in indices])
                    features = extract_features([clip], extractor).mean(axis=1)
                    sign_id = int(model.predict(features)[0])
                    message = f"Guess: {WORDS[sign_id]} | SPACE to try again"
                    recording_until = None

            preview = cv2.flip(frame, 1)
            cv2.putText(
                preview, message, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )
            cv2.imshow("ASL Webcam", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and recording_until is None:
                frames.clear()
                message = "Recording... sign now"
                recording_until = monotonic() + 2

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()