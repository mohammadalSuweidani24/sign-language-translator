import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from tensorflow import keras
from tensorflow.keras import layers


WORDS = [
    "before", "cool", "drink", "go", "thin",
    "bowling", "computer", "corn", "help", "tall",
]
WORD_TO_ID = {word: i for i, word in enumerate(WORDS)}

NUM_FRAMES = 16
IMAGE_SIZE = 96
EPOCHS = 8
BATCH_SIZE = 4


def load_video(video_path):
    capture = cv2.VideoCapture(str(video_path))
    frames = []

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    finally:
        capture.release()

    if not frames:
        return None

    # Pick 16 frames in order across the clip.
    indices = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=int)
    return np.stack([frames[i] for i in indices])


def load_split(signs, videos_dir, split):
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
    cnn = keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    cnn.trainable = False

    return keras.Sequential([
        keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype="uint8"),
        layers.Rescaling(1.0 / 127.5, offset=-1),
        cnn,
    ])


def extract_features(videos, extractor):
    frames = np.stack(videos).reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 3)
    features = extractor.predict(frames, batch_size=32, verbose=1)
    return features.reshape(len(videos), NUM_FRAMES, -1)


def build_model(num_features):
    model = keras.Sequential([
        keras.Input(shape=(NUM_FRAMES, num_features)),
        layers.LSTM(32),
        layers.Dropout(0.3),
        layers.Dense(len(WORDS), activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    data = Path(__file__).resolve().parent / "data"
    labels_path = data / "WLASL_v0.3.json"
    videos_dir = data / "videos"

    if not labels_path.is_file() or not videos_dir.is_dir():
        print("Put WLASL_v0.3.json and the videos folder inside data/.")
        return

    with labels_path.open(encoding="utf-8") as file:
        signs = json.load(file)

    train_videos, y_train = load_split(signs, videos_dir, "train")
    counts = np.bincount(y_train, minlength=len(WORDS))

    for word, count in zip(WORDS, counts):
        print(f"{word}: {count} training clips")

    if np.any(counts < 5):
        print("Each sign needs at least 5 readable training clips.")
        return

    print("\nExtracting training features with MobileNetV2...", flush=True)
    X_train = extract_features(train_videos, build_feature_extractor())
    print("Training feature shape:", X_train.shape)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []

    for fold, (fit_idx, val_idx) in enumerate(folds.split(X_train, y_train), 1):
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
        scores.append(accuracy)
        print(f"Fold {fold} validation accuracy: {accuracy:.1%}")

    print(f"\nAverage validation accuracy: {np.mean(scores):.1%}")
    print("Previous model baseline: 12.3%")

    # Train a fresh model on all training clips.
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    final_model = build_model(X_train.shape[-1])

    print("\nTraining the final model on all training clips...", flush=True)
    final_model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=2,
    )

    # Use the separate test clips only for the final evaluation.
    test_videos, y_test = load_split(signs, videos_dir, "test")
    if not test_videos:
        print("No readable test clips found.")
        return

    print("\nExtracting test features...", flush=True)
    X_test = extract_features(test_videos, build_feature_extractor())
    predictions = final_model.predict(X_test, verbose=0).argmax(axis=1)
    correct = np.count_nonzero(predictions == y_test)

    print(f"\nFinal test accuracy: {correct}/{len(y_test)} "
          f"({correct / len(y_test):.1%})")

    matrix = confusion_matrix(y_test, predictions, labels=range(len(WORDS)))
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(f"{'Actual':>10}" + "".join(f"{word:>10}" for word in WORDS))
    for word, row in zip(WORDS, matrix):
        print(f"{word:>10}" + "".join(f"{count:>10}" for count in row))

    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # One summary for the whole video.
    one_average = X_train.mean(axis=1)

    # Four summaries: frames 1–4, 5–8, 9–12, and 13–16.
    groups = X_train.reshape(len(X_train), 4, 4, -1)
    four_averages = groups.mean(axis=2).reshape(len(X_train), -1)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline_scores = cross_val_score(
        baseline, one_average, y_train, cv=folds, scoring="accuracy"
    )
    print(f"\nMost-common-class baseline: {baseline_scores.mean():.1%}")

    for name, features in [
        ("One average", one_average),
        ("Four averages", four_averages),
    ]:
        for c in [0.01, 0.1, 1.0]:
            pipeline = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, max_iter=2000),
            )
            scores = cross_val_score(
                pipeline, features, y_train, cv=folds, scoring="accuracy"
            )
            print(f"{name}, C={c}: {scores.mean():.1%} mean 5-fold accuracy")
            
if __name__ == "__main__":
    main()
