"""Count how many videos each word has at every stage."""

import json
from pathlib import Path

import cv2

from main import WORDS

ROOT = Path(__file__).resolve().parent
metadata = json.loads((ROOT / "data" / "WLASL_v0.3.json").read_text(encoding="utf-8"))


def readable(path):
    """Same test load_video uses: at least one frame can be read."""
    capture = cv2.VideoCapture(str(path))
    try:
        ok, _ = capture.read()
    finally:
        capture.release()
    return ok


# counts[word][split] = [listed in JSON, file on disk, readable (used)]
counts = {word: {s: [0, 0, 0] for s in ("train", "val", "test")} for word in WORDS}

for sign in metadata:
    word = sign["gloss"]
    if word not in counts:
        continue
    for example in sign["instances"]:
        row = counts[word][example["split"]]
        row[0] += 1
        path = ROOT / "data" / "videos" / f"{example['video_id']}.mp4"
        if path.is_file():
            row[1] += 1
            if readable(path):
                row[2] += 1

print(f"{'word':>10} {'in JSON':>8} {'on disk':>8} {'train+val used':>15} {'test used':>10}")
used_train, used_test = [], []
for word in WORDS:
    c = counts[word]
    listed = sum(v[0] for v in c.values())
    on_disk = sum(v[1] for v in c.values())
    train_val = c["train"][2] + c["val"][2]
    test = c["test"][2]
    used_train.append(train_val)
    used_test.append(test)
    print(f"{word:>10} {listed:>8} {on_disk:>8} {train_val:>15} {test:>10}")

print(f"\nTrain+val used per word: min {min(used_train)}, max {max(used_train)}, total {sum(used_train)}")
print(f"Test used per word:      min {min(used_test)}, max {max(used_test)}, total {sum(used_test)}")

# Whole dataset (all words, not just the 10 in WORDS)
all_listed = 0
all_by_split = {"train": 0, "val": 0, "test": 0}
ids_listed = set()
for sign in metadata:
    for example in sign["instances"]:
        all_listed += 1
        all_by_split[example["split"]] += 1
        ids_listed.add(example["video_id"])

videos_dir = ROOT / "data" / "videos"
files_on_disk = sum(1 for _ in videos_dir.glob("*.mp4"))
listed_on_disk = sum(1 for v in ids_listed if (videos_dir / f"{v}.mp4").is_file())

print(f"\nWhole dataset: {len(metadata)} words, {all_listed} videos listed in the JSON")
print(f"  by split: train {all_by_split['train']}, val {all_by_split['val']}, test {all_by_split['test']}")
print(f"  .mp4 files in data/videos: {files_on_disk} ({listed_on_disk} of them match a JSON entry)")

subset_listed = sum(sum(v[0] for v in counts[w].values()) for w in WORDS)
subset_used = sum(totals)
print(f"\nYour 10 words: {subset_listed} listed in the JSON, {subset_used} actually used")
print(f"That is {subset_used / all_listed:.1%} of the videos listed for the whole dataset.")