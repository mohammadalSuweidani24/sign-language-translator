import json
from pathlib import Path

data = Path(__file__).resolve().parent / "data"

with (data / "WLASL_v0.3.json").open(encoding="utf-8") as file:
    signs = json.load(file)

videos = list((data / "videos").glob("*.mp4"))

print("Sign labels:", len(signs))
print("Video files:", len(videos))


book = next(sign for sign in signs if sign["gloss"] == "book")

for example in book["instances"]:
    video_path = data / "videos" / f"{example['video_id']}.mp4"

    if video_path.is_file():
        print("Sign: book")
        print("Video:", video_path)
        break
else:
    print("No matching video found for 'book'.")