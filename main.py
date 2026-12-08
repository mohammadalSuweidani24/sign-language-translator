"""Train and evaluate models that recognize 10 individual ASL signs.

Dataset: WLASL Processed
https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed

Expected files:
    data/WLASL_v0.3.json
    data/videos/<video_id>.mp4

This script compares a Keras LSTM, a most-common-class baseline, and
scikit-learn logistic regression pipelines. All use the training split
for five-fold cross-validation. The LSTM also gets a test score and a
confusion matrix using the dataset's separate test split.

Each clip is classified as one of the 10 signs in WORDS.
"""

import json
from pathlib import Path
import joblib

import cv2
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers


# The model predicts one of these 10 words. The order determines the
# numeric label: "before" is 0, "cool" is 1, and so on.
WORDS = [
    "before", "cool", "drink", "go", "thin",
    "bowling", "computer", "corn", "help", "tall",
]
WORD_TO_ID = {word: i for i, word in enumerate(WORDS)}

# Every clip becomes 16 RGB frames, each 96 pixels wide and tall.
NUM_FRAMES = 16
IMAGE_SIZE = 96

# An epoch is one pass through the training clips.
# The model updates its weights after each batch of up to 4 clips.
EPOCHS = 8
BATCH_SIZE = 4


def load_video(video_path):
    """Read a video and return 16 RGB frames in chronological order.

    The resulting array has shape (16, 96, 96, 3): frames, height,
    width, and color channels. Return None if no frame can be read.
    """
    capture = cv2.VideoCapture(str(video_path))
    frames = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            # Resize so the feature extractor receives a fixed input size.
            frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))

            # OpenCV reads colors in BGR order; MobileNetV2 expects RGB.
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    finally:
        capture.release()

    if not frames:
        return None

    # Sample across the entire clip so it includes the start, middle,
    # and end of the sign. Short clips can repeat some frames.
    indices = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=int)
    return np.stack([frames[i] for i in indices])


def load_split(signs, videos_dir, split):
    """Load readable clips and numeric labels for one dataset split.

    Use the split recorded in the JSON file. Skip words outside WORDS
    and skip missing or unreadable videos, since they have no usable
    frames. Each returned label matches the video at the same position.
    """
    videos = []
    labels = []

    for sign in signs:
        word = sign["gloss"]
        if word not in WORD_TO_ID:
            continue

        for example in sign["instances"]:
            if example["split"] != split:
                continue

            path = videos_dir / f"{example['video_id']}.mp4"
            if not path.is_file():
                continue

            frames = load_video(path)
            if frames is None:
                print(f"Could not read {split} clip: {path.name}")
                continue

            videos.append(frames)
            labels.append(WORD_TO_ID[word])

    return videos, np.array(labels, dtype=np.int64)


def build_feature_extractor():
    """Build a frozen MobileNetV2 that turns frames into numeric features.

    The pretrained network summarizes each frame as 1,280 numbers.
    Its weights stay fixed, so this step does not learn from WLASL.
    """
    cnn = keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    cnn.trainable = False

    # Convert pixels from [0, 255] to [-1, 1], the range expected
    # by this pretrained MobileNetV2.
    return keras.Sequential([
        keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype="uint8"),
        layers.Rescaling(1.0 / 127.5, offset=-1),
        cnn,
    ])


def extract_features(videos, extractor):
    """Return one ordered sequence of frame features for each clip.

    MobileNetV2 processes individual frames. We combine all the frames
    for prediction, then group the results back into their original clips.
    The output shape is (number of clips, 16, 1280).
    """
    frames = np.stack(videos).reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 3)
    features = extractor.predict(frames, batch_size=32, verbose=1)
    return features.reshape(len(videos), NUM_FRAMES, -1)


def build_model(num_features):
    """Build a fresh LSTM classifier for the 10 signs."""
    model = keras.Sequential([
        keras.Input(shape=(NUM_FRAMES, num_features)),

        # Read the frame features in order so the model can learn how
        # the appearance of a sign changes from start to finish.
        layers.LSTM(32),

        # During training, randomly drop some outputs to help reduce
        # overfitting on the small training set.
        layers.Dropout(0.3),

        # Return one probability per sign.
        layers.Dense(len(WORDS), activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        # This loss accepts integer class IDs such as 0, 1, and 2.
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model



def main():
    """Load the data, run cross-validation, and print evaluation results."""
    # Build paths relative to main.py so everyone can use the same code
    # even if they cloned the project into different folders.
    data = Path(__file__).resolve().parent / "data"
    labels_path = data / "WLASL_v0.3.json"
    videos_dir = data / "videos"

    if not labels_path.is_file() or not videos_dir.is_dir():
        print("Put WLASL_v0.3.json and the videos folder inside data/.")
        return

    # The JSON connects each sign word to its video IDs and dataset splits.
    with labels_path.open(encoding="utf-8") as file:
        signs = json.load(file)

    train_videos, y_train = load_split(signs, videos_dir, "train")

    extra_videos, extra_labels = load_split(signs, videos_dir, "val")
    train_videos.extend(extra_videos)
    y_train = np.concatenate([y_train, extra_labels])
    print(f"Added {len(extra_videos)} extra clips. Total: {len(y_train)}")

    counts = np.bincount(y_train, minlength=len(WORDS))
    counts = np.bincount(y_train, minlength=len(WORDS))

    for word, count in zip(WORDS, counts):
        print(f"{word}: {count} training clips")

    # Five-fold validation needs at least five clips per sign so each
    # validation fold can contain an example of each class.
    if np.any(counts < 5):
        print("Each sign needs at least 5 readable training clips.")
        return

    print("\nExtracting training features with MobileNetV2...", flush=True)
    X_train = extract_features(train_videos, build_feature_extractor())
    print("Training feature shape:", X_train.shape)

    # Divide the training clips into five groups with similar class
    # proportions. Each group takes one turn as the validation set.
    # The dataset's separate test clips are outside these folds.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lstm_scores = []

    for fold, (fit_idx, val_idx) in enumerate(folds.split(X_train, y_train), 1):
        # Start with a fresh model each time so learning from a previous
        # fold cannot carry over into this fold.
        keras.backend.clear_session()
        keras.utils.set_random_seed(42 + fold)
        model = build_model(X_train.shape[-1])

        print(f"\nTraining fold {fold}/5...", flush=True)
        model.fit(
            X_train[fit_idx],
            y_train[fit_idx],
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=2,
        )

        _, accuracy = model.evaluate(
            X_train[val_idx], y_train[val_idx], verbose=0
        )
        lstm_scores.append(accuracy)
        print(f"Fold {fold} validation accuracy: {accuracy:.1%}")

    print(f"\nAverage validation accuracy: {np.mean(lstm_scores):.1%}")

    # This number came from a previous model run. The script computes
    # the actual most-common-class baseline below.
    print("Previous model validation accuracy (historical): 12.3%")

    # After measuring validation performance, train a fresh LSTM using
    # all of the training clips.
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    final_model = build_model(X_train.shape[-1])

    print("\nTraining the final model on all training clips...", flush=True)
    final_model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2,
    )

    # Use the dataset's test split to measure this final LSTM.
    test_videos, y_test = load_split(signs, videos_dir, "test")
    if not test_videos:
        print("No readable test clips found.")
        return

    print("\nExtracting test features...", flush=True)
    X_test = extract_features(test_videos, build_feature_extractor())

    # argmax picks the class with the highest predicted probability.
    predictions = final_model.predict(X_test, verbose=0).argmax(axis=1)
    correct = np.count_nonzero(predictions == y_test)

    print(
        f"\nFinal test accuracy: {correct}/{len(y_test)} "
        f"({correct / len(y_test):.1%})"
    )

    # Each row is the true sign; each column is the predicted sign.
    # Numbers on the diagonal are correct predictions.
    matrix = confusion_matrix(y_test, predictions, labels=range(len(WORDS)))
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(f"{'Actual':>10}" + "".join(f"{word:>10}" for word in WORDS))
    for word, row in zip(WORDS, matrix):
        print(f"{word:>10}" + "".join(f"{count:>10}" for count in row))

    # Logistic regression needs one flat row of numbers per clip.
    # Try two ways of summarizing the frame features.

    # Option 1: Average all 16 frames into one summary. This loses
    # information about when a movement happens within the clip.
    one_average = X_train.mean(axis=1)

    # Option 2: Average frames in four consecutive groups of four, then
    # join the summaries. This keeps some information about timing.
    groups = X_train.reshape(len(X_train), 4, 4, -1)
    four_averages = groups.mean(axis=2).reshape(len(X_train), -1)

    # The dummy model ignores the video features. In each validation
    # fold, it always predicts the most common class in that fold's
    # training portion. This gives us a basic score to beat.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline_scores = cross_val_score(
        baseline, one_average, y_train, cv=folds, scoring="accuracy"
    )
    print(f"\nMost-common-class baseline: {baseline_scores.mean():.1%}")

    # Try all six combinations: two feature summaries × three C values.
    # Smaller C means stronger regularization, which keeps the model's
    # weights smaller. Compare settings using mean five-fold accuracy.
    for name, features in [
        ("One average", one_average),
        ("Four averages", four_averages),
    ]:
        for c in [0.01, 0.1, 1.0]:
            # The pipeline fits the scaler using only the training
            # portion of each fold. This keeps validation clips from
            # influencing the scaling statistics.
            pipeline = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, max_iter=2000),
            )
            scores = cross_val_score(
                pipeline, features, y_train, cv=folds, scoring="accuracy"
            )
            print(f"{name}, C={c}: {scores.mean():.1%} mean 5-fold accuracy")

        # Train the chosen logistic regression pipeline on all training clips.
    logistic_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )
    logistic_model.fit(one_average, y_train)

    # Use the same frame averaging for the test clips.
    logistic_predictions = logistic_model.predict(X_test.mean(axis=1))
    logistic_correct = np.count_nonzero(logistic_predictions == y_test)

    print(
        f"\nLogistic regression test accuracy: "
        f"{logistic_correct}/{len(y_test)} "
        f"({logistic_correct / len(y_test):.1%})"
    )

    logistic_matrix = confusion_matrix(
        y_test, logistic_predictions, labels=range(len(WORDS))
    )
    print("\nLogistic regression confusion matrix (rows = actual, columns = predicted):")
    print(f"{'Actual':>10}" + "".join(f"{word:>10}" for word in WORDS))
    for word, row in zip(WORDS, logistic_matrix):
        print(f"{word:>10}" + "".join(f"{count:>10}" for count in row))
    model_path = Path(__file__).resolve().parent / "sign_model.joblib"
    joblib.dump(logistic_model, model_path)
    print(f"Saved model to {model_path}")

    


# Run main() when you type python main.py in the VS Code terminal.
if __name__ == "__main__":
    main()
