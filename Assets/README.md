# Assets: what is included and how to get the rest

| Asset | Included? | How to obtain | License / terms |
|---|---|---|---|
| `samples/` (4 photos) | yes | taken by the author, see `samples/CREDITS.md` | MIT |
| Middlebury 2014 stereo, MiddEval3 quarter-resolution training set (15 scenes) | **no**, not redistributed | `python Assets/download_assets.py`, or download manually from https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip (~29.5 MB) and https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip (~12.9 MB), then unzip both into `Assets/` (gives `Assets/MiddEval3/trainingQ/<scene>/`) | research use; cite D. Scharstein et al., GCPR 2014 |
| Depth Anything V2 Small weights (~100 MB) | **no** | downloaded automatically by Hugging Face `transformers` on first use (`depth-anything/Depth-Anything-V2-Small-hf`, https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf); `download_assets.py` pre-fetches it | Apache-2.0 |
| AlexNet weights for the LPIPS metric (~233 MB) | **no** | downloaded automatically by `lpips`/`torchvision` the first time the metrics run | BSD |

Run from the repository root:
```powershell
python Assets/download_assets.py
```
