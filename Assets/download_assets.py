"""Download the evaluation data and pre-trained model used in the project.

    python Assets/download_assets.py

1. Middlebury 2014 stereo, MiddEval3 quarter resolution training set
   (left/right images + calibration, ~29.5 MB, and ground-truth disparity, ~12.9 MB)
   from https://vision.middlebury.edu/stereo/submit3/
   Citation: D. Scharstein et al., "High-resolution stereo datasets with
   subpixel-accurate ground truth," GCPR 2014. Not redistributed here;
   please respect the dataset's terms of use.
2. Depth Anything V2 Small (Apache-2.0) from the Hugging Face Hub
   (depth-anything/Depth-Anything-V2-Small-hf), cached by `transformers`.
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://vision.middlebury.edu/stereo/submit3/zip/"
FILES = ["MiddEval3-data-Q.zip", "MiddEval3-GT0-Q.zip"]


def download_middlebury() -> None:
    dl = HERE / "downloads"
    dl.mkdir(exist_ok=True)
    for name in FILES:
        target = dl / name
        if not target.exists():
            print(f"Downloading {BASE + name} ...")
            # the server rejects urllib's default User-Agent, so send a generic browser one
            req = urllib.request.Request(BASE + name, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(target, "wb") as f:
                f.write(r.read())
        with zipfile.ZipFile(target) as z:
            z.extractall(HERE)  # creates Assets/MiddEval3/trainingQ/<scene>/...
    scenes = sorted(p.name for p in (HERE / "MiddEval3" / "trainingQ").iterdir() if p.is_dir())
    print(f"Middlebury trainingQ scenes ({len(scenes)}): {', '.join(scenes)}")


def download_model() -> None:
    from huggingface_hub import snapshot_download
    path = snapshot_download("depth-anything/Depth-Anything-V2-Small-hf")
    print(f"Depth Anything V2 Small cached at {path}")


if __name__ == "__main__":
    download_middlebury()
    download_model()
