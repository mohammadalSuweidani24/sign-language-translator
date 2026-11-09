$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Install Python 3.11 and try again." }
}

& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Package installation failed." }

@'
from pathlib import Path
import shutil

import kagglehub

data = Path("data")
labels = data / "WLASL_v0.3.json"
videos = data / "videos"

if labels.is_file() and videos.is_dir() and any(videos.glob("*.mp4")):
    print("WLASL is already in data/. Skipping the download.")
else:
    print("Downloading WLASL. This can take a while.", flush=True)
    source = Path(kagglehub.dataset_download("risangbaskoro/wlasl-processed"))

    data.mkdir(exist_ok=True)
    shutil.copytree(source / "videos", videos, dirs_exist_ok=True)
    shutil.copy2(source / "WLASL_v0.3.json", labels)
    print("WLASL is ready in data/.")
'@ | & $python -

if ($LASTEXITCODE -ne 0) { throw "Dataset setup failed. Check the error above." }

Write-Host "Setup complete. Run: .\.venv\Scripts\python.exe main.py"