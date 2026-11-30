"""Open the webcam and draw green dots on the hands it detects."""

from pathlib import Path       # Helps us find the model file.
from time import monotonic_ns  # Gives us a clock that always moves forward.

import cv2              # Opens the camera, draws dots, and shows the video.
import mediapipe as mp  # Finds points on the fingers and wrists.


def main():
    # Look for the tracker model in the same folder as hand_preview.py.
    # __file__ is the path to this Python file.
    model_path = Path(__file__).with_name("hand_landmarker.task")

    if not model_path.is_file():
        print("Put hand_landmarker.task next to hand_preview.py.")
        return  # Stop here because MediaPipe needs that file to find hands.

    # Tell MediaPipe which model file to use, that frames will arrive
    # in order, and that it can look for up to two hands in each frame.
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    # Camera 0 is usually the computer's default webcam.
    camera = cv2.VideoCapture(0)
    last_timestamp = -1  # We haven't sent any frames to the tracker yet.

    try:
        if not camera.isOpened():
            print("Could not open the webcam.")
            return

        # Create the tracker once. The `with` block closes it when we leave.
        with vision.HandLandmarker.create_from_options(options) as tracker:
            while True:
                # A frame is one picture from the webcam.
                # `ok` tells us whether the camera delivered a picture.
                ok, frame = camera.read()
                if not ok:
                    print("Could not read a webcam frame.")
                    break

                # OpenCV stores colors as blue, green, red (BGR).
                # MediaPipe expects red, green, blue (RGB).
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # Divide by one million to convert nanoseconds to milliseconds.
                # Each frame needs a timestamp greater than the last one.
                # max() handles two frames arriving in the same millisecond.
                timestamp = max(last_timestamp + 1, monotonic_ns() // 1_000_000)
                result = tracker.detect_for_video(image, timestamp)
                last_timestamp = timestamp

                # The tracker gives us locations relative to the image size.
                # For example, x = 0.5 means halfway across the picture.
                # Multiply by width and height to find where to draw in pixels.
                height, width = frame.shape[:2]
                for hand in result.hand_landmarks:
                    for point in hand:
                        position = (int(point.x * width), int(point.y * height))
                        cv2.circle(frame, position, 4, (0, 255, 0), -1)

                # Flip the display like a mirror so it feels natural to use.
                # Flip after drawing so the green dots move with your hands.
                preview = cv2.flip(frame, 1)

                # Write the number of hands detected and show the frame.
                cv2.putText(
                    preview, f"Hands: {len(result.hand_landmarks)} | Q to quit",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.imshow("ASL Hand Tracking", preview)

                # waitKey lets the window refresh and checks for a key press.
                # Click the preview window first so it receives your keys.
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        # Give the webcam back to the computer and close the preview window.
        # This runs even if the program stops because of an error.
        camera.release()
        cv2.destroyAllWindows()


# Start the preview when someone runs `python hand_preview.py`.
if __name__ == "__main__":
    main()