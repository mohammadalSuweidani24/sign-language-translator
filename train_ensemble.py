"""Compare image features, hand movement, and a blend on the same clips."""

import json
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

from main import NUM_FRAMES, WORDS, build_feature_extractor, extract_features, load_video

ROOT = Path(__file__).resolve().parent
# Each value is the share of the prediction that comes from the hand model.
HAND_WEIGHTS = (0.25, 0.5, 0.75)

def plot_confusion(named_scores, y_true, path):
    fig, axes = plt.subplots(1, len(named_scores), figsize=(6 * len(named_scores), 5))
    for ax, (name, scores) in zip(axes, named_scores):
        matrix = confusion_matrix(y_true, scores.argmax(axis=1), labels=range(len(WORDS)))
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(WORDS)), WORDS, rotation=45, ha="right")
        ax.set_yticks(range(len(WORDS)), WORDS)
        ax.set_xlabel("Predicted word")
        ax.set_ylabel("Actual word")
        ax.set_title(name)
        for r in range(len(WORDS)):
            for c in range(len(WORDS)):
                ax.text(c, r, matrix[r, c], ha="center", va="center", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_average_probabilities(y_true, named_scores, path):
    fig, axes = plt.subplots(
        1, len(named_scores), figsize=(6 * len(named_scores), 5),
        sharey=True, constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for ax, (name, scores) in zip(axes, named_scores):
        avg = np.array([
            scores[y_true == i].mean(axis=0) if np.any(y_true == i) else np.zeros(len(WORDS))
            for i in range(len(WORDS))
        ])
        image = ax.imshow(avg, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(WORDS)), WORDS, rotation=45, ha="right")
        ax.set_xlabel("Predicted word")
        ax.set_title(name)
        if ax is axes[0]:  # rows are the same in every chart, so label them once
            ax.set_yticks(range(len(WORDS)), WORDS)
            ax.set_ylabel("Actual word")
        for r in range(len(WORDS)):
            for c in range(len(WORDS)):
                ax.text(c, r, f"{avg[r, c]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axes, shrink=0.8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def hand_features(path, tracker):
    """Read original-size frames so the tracker can see small hand details."""
    camera = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        camera.release()

    return hand_features_from_frames(frames, tracker)


def hand_features_from_frames(frames, tracker):
    """Build the same landmark features for training and webcam clips."""
    # Each hand has 21 points with x, y, z, plus one flag for visibility.
    points = np.zeros((NUM_FRAMES, 2, 64), dtype=np.float32)
    if frames:
        indices = np.linspace(0, len(frames) - 1, NUM_FRAMES, dtype=int)
        for i, index in enumerate(indices):
            rgb = cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB)
            result = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            for hand, labels in zip(result.hand_landmarks, result.handedness):
                side = {"Left": 0, "Right": 1}.get(labels[0].category_name) if labels else None
                if side is not None:
                    points[i, side, :63] = [v for p in hand for v in (p.x, p.y, p.z)]
                    points[i, side, 63] = 1

    # Include movement between consecutive frames when the hand is visible in both.
    motion = np.diff(points[:, :, :63], axis=0)
    visible = points[:, :, 63].astype(bool)
    motion *= (visible[1:] & visible[:-1])[:, :, None]
    features = np.concatenate([points.ravel(), motion.ravel()])
    return features, visible.any()


def load_clips(metadata, splits, tracker):
    clips, hands, labels, detected = [], [], [], []
    # Match main.py's ordering: all train clips first, then any val clips.
    for split in splits:
        for sign in metadata:
            word = sign["gloss"]
            if word not in WORDS:
                continue
            for example in sign["instances"]:
                if example["split"] != split:
                    continue
                path = ROOT / "data" / "videos" / f"{example['video_id']}.mp4"
                if not path.is_file():
                    continue
                frames = load_video(path)
                if frames is None:
                    continue
                hand, found = hand_features(path, tracker)
                clips.append(frames)
                hands.append(hand)
                labels.append(WORDS.index(word))
                detected.append(found)
    return clips, np.asarray(hands), np.asarray(labels, dtype=int), np.asarray(detected, dtype=bool)


def train_classifier(features, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    return model.fit(features, labels)


def probabilities(model, features):
    # Put both models' scores in the same order as WORDS.
    aligned = np.zeros((len(features), len(WORDS)))
    aligned[:, model.classes_] = model.predict_proba(features)
    return aligned


def blend(video, hands, detected, weight):
    combined = (1 - weight) * video + weight * hands
    combined[~detected] = video[~detected]
    return combined

def print_confusion(name, scores, y_true):
    """Print a confusion matrix (rows = actual, columns = predicted)."""
    predictions = scores.argmax(axis=1)
    matrix = confusion_matrix(y_true, predictions, labels=range(len(WORDS)))
    print(f"\n{name} confusion matrix (rows = actual, columns = predicted):")
    print(f"{'Actual':>10}" + "".join(f"{word:>10}" for word in WORDS))
    for word, row in zip(WORDS, matrix):
        print(f"{word:>10}" + "".join(f"{count:>10}" for count in row))


def main():
    labels_path = ROOT / "data" / "WLASL_v0.3.json"
    tracker_path = ROOT / "hand_landmarker.task"
    if not labels_path.is_file() or not tracker_path.is_file():
        raise SystemExit("Put hand_landmarker.task next to this script and check data/WLASL_v0.3.json.")

    metadata = json.loads(labels_path.read_text(encoding="utf-8"))
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(tracker_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )

    with vision.HandLandmarker.create_from_options(options) as tracker:
        print("Extracting training hand landmarks...", flush=True)
        clips, hands, y, detected = load_clips(metadata, ("train", "val"), tracker)
        if np.any(np.bincount(y, minlength=len(WORDS)) < 5):
            raise SystemExit("Each sign needs at least five readable training videos.")
        print(f"Hands detected in {detected.sum()}/{len(y)} training clips.")
        extractor = build_feature_extractor()
        video = extract_features(clips, extractor).mean(axis=1)

        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        video_scores, hand_scores = [], []
        blend_scores = {weight: [] for weight in HAND_WEIGHTS}

        for train, val in folds.split(video, y):
            video_prob = probabilities(train_classifier(video[train], y[train]), video[val])
            hand_prob = probabilities(train_classifier(hands[train], y[train]), hands[val])
            video_scores.append(np.mean(video_prob.argmax(axis=1) == y[val]))
            hand_scores.append(np.mean(hand_prob.argmax(axis=1) == y[val]))
            for weight, scores in blend_scores.items():
                combined = blend(video_prob, hand_prob, detected[val], weight)
                scores.append(np.mean(combined.argmax(axis=1) == y[val]))

        print(f"Video only (5-fold): {np.mean(video_scores):.1%}")
        print(f"Hands only (5-fold): {np.mean(hand_scores):.1%}")
        for weight, scores in blend_scores.items():
            print(f"Blend with {weight:.0%} hands (5-fold): {np.mean(scores):.1%}")
        best = max(HAND_WEIGHTS, key=lambda weight: np.mean(blend_scores[weight]))
        print(f"Best blend uses {best:.0%} hand scores.")

        print("Extracting test hand landmarks...", flush=True)
        clips_test, hands_test, y_test, detected_test = load_clips(metadata, ("test",), tracker)
        if not clips_test:
            raise SystemExit("No readable test clips found.")
        video_test = extract_features(clips_test, extractor).mean(axis=1)
        video_model = train_classifier(video, y)
        hand_model = train_classifier(hands, y)

        model_path = ROOT / "sign_ensemble.joblib"
        joblib.dump(
            {
                "video_model": video_model,
                "hand_model": hand_model,
                "hand_weight": best,
                "words": list(WORDS),
            },
            model_path,
        )
        print(f"Saved both classifiers to {model_path}")

        video_prob = probabilities(video_model, video_test)
        hand_prob = probabilities(hand_model, hands_test)
        combined = blend(video_prob, hand_prob, detected_test, best)
        print(f"Hands detected in {detected_test.sum()}/{len(y_test)} test clips.")
        for name, scores in (("Video only", video_prob), ("Hands only", hand_prob), ("Best blend", combined)):
            correct = np.count_nonzero(scores.argmax(axis=1) == y_test)
            print(f"{name} test: {correct}/{len(y_test)} ({correct / len(y_test):.1%})")
            print_confusion(name, scores, y_test)
        plot_average_probabilities(y_test,[("Video only", video_prob), ("Hands only", hand_prob), ("Best blend", combined)],ROOT / "average_probabilities.png",)
        plot_confusion([("Video only", video_prob), ("Hands only", hand_prob), ("Best blend", combined)],y_test,ROOT / "confusion_matrices.png",)
        

if __name__ == "__main__":
    main()
