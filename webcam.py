"""Use the webcam to guess one of the 10 ASL signs the model knows."""

# Path helps us find files. monotonic is a clock we use to measure two seconds.
from pathlib import Path
from time import monotonic

import cv2       # Opens the camera, edits images, and shows the preview.
import joblib    # Loads the model we already trained and saved.
import numpy as np  # Helps us select frames and put them into one array.

# Reuse the settings and functions from main.py so webcam clips are
# prepared the same way as the videos we used to train the model.
from main import IMAGE_SIZE, NUM_FRAMES, WORDS
from main import build_feature_extractor, extract_features


def main():
    # Look for the saved model in the same folder as this webcam.py file.
    # That way, the script can find it even if you run it from another folder.
    model_path = Path(__file__).resolve().parent / "sign_model.joblib"
    if not model_path.is_file():
        print("Run python main.py first to save sign_model.joblib.")
        return  # Stop here because we need the saved model to make a guess.

    # We use two pieces. The feature extractor turns pictures into numbers.
    # The saved logistic regression model uses those numbers to guess a sign.
    model = joblib.load(model_path)
    extractor = build_feature_extractor()

    # Camera 0 is usually the computer's default webcam.
    camera = cv2.VideoCapture(0)
    frames = []  # A frame is one picture from the video.
    recording_until = None  # None means we are waiting for Space.
    message = "SPACE to record | Q to quit"

    # The finally block at the bottom frees the camera when we finish,
    # even if something goes wrong while the program is running.
    try:
        if not camera.isOpened():
            print("Could not open the webcam. Check camera permissions.")
            return

        # Keep reading and showing one camera frame at a time.
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break

            # The live preview runs the whole time. We only collect frames
            # for the model during the two seconds after you press Space.
            if recording_until is not None:
                # Resize each picture to the size used during training.
                small = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))

                # OpenCV gives us colors in blue-green-red order.
                # Our feature extractor expects red-green-blue order.
                frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

                # Once two seconds have passed, turn the recording into
                # a clip the model can use.
                if monotonic() >= recording_until:
                    # Find 16 evenly spaced positions from the first frame
                    # to the last so we sample the whole recording.
                    indices = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=int)
                    clip = np.stack([frames[i] for i in indices])

                    # Extract features for each frame, then average them
                    # into one summary for the whole clip. [clip] means
                    # we are giving the extractor a list with one video.
                    features = extract_features([clip], extractor).mean(axis=1)

                    # The model gives us a number, such as 3. WORDS[3]
                    # gives us the sign name for that number, which is "go".
                    sign_id = int(model.predict(features)[0])
                    message = f"Guess: {WORDS[sign_id]} | SPACE to try again"

                    # Go back to waiting for Space after making a guess.
                    recording_until = None

            # Flip the preview left to right so it looks like a mirror.
            # The model already received its frames before this flip.
            preview = cv2.flip(frame, 1)

            # Draw the current message in green near the top of the preview.
            cv2.putText(
                preview, message, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )
            cv2.imshow("ASL Webcam", preview)

            # Give OpenCV time to refresh the window and read a key press.
            # Click the camera window so it can receive your keys.
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break  # Leave the loop and close the camera.

            # Space starts a new recording when the camera is ready.
            if key == ord(" ") and recording_until is None:
                frames.clear()  # Remove pictures from the previous attempt.
                message = "Recording... sign now"
                recording_until = monotonic() + 2  # Stop two seconds from now.

    finally:
        # Free the camera so another app can use it, then close the window.
        camera.release()
        cv2.destroyAllWindows()


# Start the webcam when someone runs `python webcam.py`.
if __name__ == "__main__":
    main()