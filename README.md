# Sign Language Translator

This class project recognizes 10 individual American Sign Language (ASL) signs
from short videos. It uses MobileNetV2 to analyze video frames and an LSTM to
learn how the signs move.

## Setup on Windows

1. Install Python 3.11 and Git.
2. Clone this repository and open the project folder in VS Code.
3. Open the PowerShell terminal in VS Code and run:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
   ```

The setup script installs the Python packages and downloads the
[WLASL dataset](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed)
into the `data/` folder. You don't need to download, unzip, or move the videos
manually. The first setup needs internet access.

## Run the project

```powershell
.\.venv\Scripts\python.exe main.py
```

The script trains the model and prints the validation scores, final test
accuracy, and confusion matrix.

## Results

| Model | Evaluation | Accuracy |
| --- | --- | ---: |
| Original CNN + LSTM | 5-fold validation average | 12.3% |
| MobileNetV2 + LSTM | 5-fold validation average | 24.5% |
| MobileNetV2 + LSTM | Separate test set | 18.8% (3 of 16) |

The pretrained model did better in validation. The test set was small, so
these results are preliminary.

## Learn a sign before trying the webcam

The WLASL dataset includes labeled videos you can watch and practice with. From the project folder, open the VS Code PowerShell terminal and paste this block:

```powershell
$word = 'go'
$signs = Get-Content .\data\WLASL_v0.3.json -Raw | ConvertFrom-Json
$examples = ($signs | Where-Object { $_.gloss -eq $word }).instances
$video = $examples | ForEach-Object { ".\data\videos\$($_.video_id).mp4" } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
    Select-Object -First 1

if ($video) {
    Invoke-Item -LiteralPath $video
} else {
    Write-Host "No local video found for '$word'. Check the spelling and run the dataset setup if needed."
}
```

Change `$word = 'go'` to try another supported sign: `before`, `cool`, `drink`, `go`, `thin`, `bowling`, `computer`, `corn`, `help`, or `tall`.

Watch how the signer shapes and moves their hands. Then click the webcam window, press **Space** once, and perform the sign when you see **“Recording... sign now.”** Keep your hands and upper body in view and look for the **Guess** on screen.