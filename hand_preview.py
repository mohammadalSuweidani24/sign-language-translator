from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp


def main():
    model_path = Path(__file__).with_name("hand_landmarker.task")
    if not model_path.is_file():
        print("Put hand_landmarker.task next to hand_preview.py.")
        return

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    camera = cv2.VideoCapture(0)
    last_timestamp = -1

    try:
        if not camera.isOpened():
            print("Could not open the webcam.")
            return

        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Could not read a webcam frame.")
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp = max(last_timestamp + 1, monotonic_ns() // 1_000_000)
                result = tracker.detect_for_video(image, timestamp)
                last_timestamp = timestamp

                height, width = frame.shape[:2]
                for hand in result.hand_landmarks:
                    for point in hand:
                        position = (int(point.x * width), int(point.y * height))
                        cv2.circle(frame, position, 4, (0, 255, 0), -1)

                preview = cv2.flip(frame, 1)
                cv2.putText(
                    preview, f"Hands: {len(result.hand_landmarks)} | Q to quit",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.imshow("ASL Hand Tracking", preview)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()