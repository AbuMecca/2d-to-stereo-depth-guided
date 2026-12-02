# Depth-Guided 2D-to-Stereoscopic Conversion with Occlusion-Aware Disocclusion Filling

Multimedia & Virtual Reality, Mini Project (Topic 01: *AI-Based 2D-to-Stereoscopic Image Conversion*).
Author: **Amro Hossameldin Zakaria (222004065)**. The full method and results are in [`Paper.pdf`](Paper.pdf).
Repository: https://github.com/AbuMecca/2d-to-stereo-depth-guided
This README covers how to install, run, and reproduce the project.

Takes **one ordinary photo** and produces a **stereo pair** (anaglyph, side-by-side, wiggle GIF) that
can be viewed without a VR headset. The pipeline: Depth Anything V2, then disparity mapping, then depth-edge
snapping, then a z-buffered DIBR forward warp, then **depth-aware disocclusion filling**. The method is evaluated
against the *real* right views of the Middlebury 2014 stereo dataset.

---

## 1. Repository structure
```
README.md                 this file
Paper.pdf                 IEEE-format report
Demo.mp4                  1–3 min demo video (in the submission zip; not in git)
Source_Code/
  requirements.txt        pinned dependencies
  stereo3d/               the method (our code)
    depth.py              Depth Anything V2 wrapper (relative inverse depth)
    disparity.py          inverse depth -> pixel disparity, least-squares GT alignment
    edges.py              depth-edge snapping (flying-pixel removal)
    warp.py               z-buffered forward warping (DIBR) + hole mask
    holefill.py           baselines (stretch, Telea, Navier-Stokes) + ours (depth-aware)
    render.py             anaglyph / side-by-side / wiggle GIF
    metrics.py            PSNR, SSIM, LPIPS (full + hole region), SGBM stereo consistency
    pipeline.py           end-to-end conversion
    io_utils.py           PFM reader, image I/O, colour maps
  run_single.py           CLI: one photo -> all stereo outputs
  app.py                  interactive Gradio demo
  experiments/
    run_middlebury.py     runs all experiments (E1–E5) -> Results/middlebury/*.csv
    make_figures.py       tables + figures for the paper -> Results/tables, Results/figures
  tests/test_core.py      unit tests on a hand-derivable synthetic scene
Assets/
  download_assets.py      fetches the Middlebury data + model weights
  samples/                in-the-wild test photos (see Assets/samples/CREDITS.md)
Results/                  experiment outputs, tables, figures (regenerable)
paper/                    LaTeX source (IEEEtran): main.tex, refs.bib, main_table.tex, figures/
                          (upload the whole folder to Overleaf and compile -> Paper.pdf)
docs/STUDY_GUIDE.md       concept explanations + discussion Q&A
```

## 2. Prerequisites
| Item | Version used | Notes |
|---|---|---|
| OS | Windows 11 (also works on Linux/macOS) | |
| Python | 3.11.9 | |
| GPU (optional) | NVIDIA RTX 5060 Laptop 8 GB, CUDA 12.8 build of PyTorch | CPU works, depth inference is just slower |
| Disk | ~4 GB | PyTorch + model weights + data |

## 3. Installation
```powershell
# 1. virtual environment (kept outside cloud-synced folders)
python -m venv $env:USERPROFILE\.venvs\stereo3d
& $env:USERPROFILE\.venvs\stereo3d\Scripts\Activate.ps1

# 2. PyTorch: pick the build for your hardware (https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA RTX 50xx / CUDA 12.8
# pip install torch torchvision                                                    # CPU-only alternative

# 3. everything else
pip install -r Source_Code/requirements.txt

# 4. data + model weights (~42 MB Middlebury + ~100 MB model)
python Assets/download_assets.py
```
LPIPS downloads AlexNet weights (~233 MB) from `download.pytorch.org` the first time it runs.

## 4. Usage
All commands are run from the repository root.

**Interactive demo**
```powershell
python Source_Code/app.py
```
Open http://127.0.0.1:7860, upload a photo (or click an example), then adjust *stereo strength*,
*screen plane*, *hole filling* method, and *edge snapping*. The **Method comparison** tab renders every
hole filler side by side.

**Single image (CLI)**
```powershell
python Source_Code/run_single.py --image Assets/samples/<photo>.jpg --max-disp-pct 3 --method depth_aware
```
Writes `left/right/depth/anaglyph/sbs/wiggle.gif/info.json` to `Results/single/<photo>/`.
Run `python Source_Code/run_single.py -h` to list all options.

**Unit tests**
```powershell
python -m pytest Source_Code/tests -q
```

## 5. Reproducing the experiments
```powershell
python Source_Code/experiments/run_middlebury.py     # ~5 min on the GPU above; writes Results/middlebury/
python Source_Code/experiments/make_figures.py       # writes Results/tables/ and Results/figures/
```
| Paper item | File |
|---|---|
| Main table (hole-filling comparison) | `Results/tables/main_table.csv` / `.tex` |
| All configurations (depth source × edge snap × method) | `Results/tables/summary_all_configs.csv` |
| Per-scene raw numbers | `Results/middlebury/e1_e2_e3_rows.csv` |
| Depth-alignment errors (E1) | `Results/middlebury/e1_depth_alignment.csv` |
| SGBM on the real pair (E3 reference) | `Results/middlebury/e3_real_pair_reference.csv` |
| Disparity sweep (E4) | `Results/middlebury/e4_sweep.csv`, `Results/figures/fig_sweep.png` |
| Qualitative figures | `Results/figures/fig_qualitative_*.png` |
| Software versions used | `Results/middlebury/environment.json` |

Everything is deterministic (no random sampling). Depth inference timings depend on the GPU.

## 6. External components and licenses
| Component | Use | License / terms |
|---|---|---|
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`) | pre-trained monocular depth | Apache-2.0 |
| Middlebury 2014 stereo (MiddEval3, quarter resolution) | evaluation data (not redistributed) | research use, cite Scharstein et al. 2014 |
| PyTorch, torchvision | DL runtime | BSD-3 |
| Hugging Face Transformers | model loading | Apache-2.0 |
| OpenCV | image ops, Telea/NS inpainting baselines, SGBM | Apache-2.0 |
| scikit-image | PSNR/SSIM | BSD-3 |
| lpips | LPIPS metric | BSD-2 |
| Gradio | demo UI | Apache-2.0 |
| NumPy, pandas, matplotlib, Pillow | numerics, tables, plots, GIF | BSD / PSF / HPND |

Our own code is released under the MIT License (see [`LICENSE`](LICENSE)). The third-party
components above keep their own licenses.
| Sample photos | in-the-wild tests | see `Assets/samples/CREDITS.md` |

## 7. AI usage disclosure
- **Claude (Anthropic), via Claude Code**: assisted with code scaffolding, literature search, and drafting of the
  documentation and the report. Every reference was checked against its source. All code was run and its
  results inspected by the author.
- **Depth Anything V2**: the only pre-trained model used (inference only; no training or fine-tuning).
- **Author's own contribution:** <FILL IN: e.g. choosing the topic and the design of the depth-aware
  filling, running and tuning experiments, interpreting results, editing the report, recording the demo>.

## 8. Known limitations
- Monocular depth is relative. In-the-wild stereo strength is a user choice, not metric geometry.
- Single-image disocclusions are filled from local background only. Large holes over complex textures
  get smeared or repeated texture (no generative inpainting).
- Transparent/reflective surfaces and thin structures get wrong depth, which propagates into the stereo pair.
- Middlebury scenes `MotorcycleE` (exposure change) and `PianoL` (lighting change) have photometric
  differences between the two real views, which lowers absolute PSNR for every method equally.
- Evaluated on 15 indoor scenes at quarter resolution only.
