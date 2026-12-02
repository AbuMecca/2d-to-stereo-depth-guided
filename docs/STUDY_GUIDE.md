# Study Guide: Depth-Guided 2D-to-Stereoscopic Conversion

This guide is for the live demo and the technical discussion. Each part covers **the concept**, then
**where it lives in our code**, then **questions the instructor/TA may ask** (with answers).
Read it top to bottom once, then use the Q&A lists to rehearse.

---

## Part 1: The big picture

**Problem.** We have ONE ordinary photo. A stereoscopic display needs TWO views, one per eye, taken
from horizontally shifted positions. We must *invent* the second (right-eye) view.

**Pipeline (one sentence per box):**
```
photo (left view)
  └─► Depth Anything V2 ─► relative inverse depth  (how near is every pixel?)
        └─► disparity mapping ─► pixel shift per pixel  (how far must it move?)
              └─► depth-edge snapping ─► clean object boundaries  (our contribution)
                    └─► forward warp + z-buffer ─► right view with HOLES  (our implementation)
                          └─► depth-aware hole filling ─► final right view  (our contribution)
                                └─► anaglyph / side-by-side / wiggle GIF  (view without a headset)
```

**What is ours vs. borrowed?**
- Borrowed: the depth network (Depth Anything V2 Small, pre-trained), OpenCV's Telea/Navier-Stokes
  inpainting *as baselines*, OpenCV's SGBM *as a measuring instrument*, and the metrics libraries.
- Ours: the warper with z-buffering, the edge snapping, the depth-aware hole filler, the evaluation
  protocol (real right view as ground truth, hole-region metrics, the stereo-consistency check), and the demo app.

---

## Part 2: Stereo geometry: why depth becomes a horizontal shift

Two cameras with focal length `f` (in pixels), side by side, separated by baseline `B`. A point at depth
`Z` lands at column `x_L` in the left image and `x_R` in the right image. Similar triangles give

```
disparity  d = x_L − x_R = f · B / Z
```

- **Near objects (small Z) have large disparity**; far objects have disparity near 0.
- The shift is **purely horizontal** because the images are *rectified* (rows aligned).
- So, to create the right view, move every pixel **left** by `d`: `x_R = x_L − d`.

Code: `Source_Code/stereo3d/warp.py` (`xt = x + direction*d`, direction = −1 for right view).

**Middlebury check:** `Assets/MiddEval3/trainingQ/Adirondack/calib.txt` lists `f = 1038 px`,
`baseline = 176 mm`, disparities 8–65 px. That is real stereo geometry, which is why it is our ground truth.

### Likely questions
- *Why is disparity proportional to inverse depth and not depth?* Because `d = fB/Z`, from similar
  triangles. Doubling the distance halves the shift.
- *Why only horizontal?* Rectified stereo: both image planes are coplanar and rows aligned, so epipolar lines are horizontal.
- *What does "convergence" (screen plane) mean?* We subtract a constant from all disparities. Pixels with
  zero disparity appear ON the screen, positive ones in front, negative ones behind it. This mimics where the eyes converge.

---

## Part 3: Monocular depth estimation (Depth Anything V2)

- A single image has no true scale (a toy car close up looks like a real car far away), so monocular
  networks predict **relative** depth, correct only up to **scale and shift** ("affine-invariant").
- Depth Anything V2 [Yang et al., NeurIPS 2024] is a DPT-style network (ViT encoder + dense prediction
  head). It is trained with a large teacher on synthetic data, which pseudo-labels millions of real images
  for the student models. We use the **Small** student (~25M params, Apache-2.0).
- Output: relative **inverse** depth (bigger = nearer), which is exactly the shape of disparity.

Code: `stereo3d/depth.py`. Inference is GPU-timed with `torch.cuda.synchronize()` for honest timings.

**Turning it into disparity** (`stereo3d/disparity.py`):
- In-the-wild: robust-normalise to [0,1] using the 1st/99th percentiles (ignores outliers), then
  `d = max_disp · (n − convergence)`. `max_disp` ≈ 3% of image width is a common comfort guideline.
- For evaluation: least-squares fit `a·pred + b ≈ GT disparity`. This is the standard protocol for
  affine-invariant models (MiDaS paper). It removes the *unknowable* scale so we measure everything else.

### Likely questions
- *Isn't aligning to GT cheating?* It removes only 2 numbers (scale, shift), which no monocular method can know.
  We ALSO report GT-disparity (oracle) results, so the depth error and the view-synthesis error are separated.
- *Why the Small model?* Real-time-ish speed on a laptop GPU, permissive license, and good enough to
  show the effect. Larger variants are CC-BY-NC and slower.
- *Did you train anything?* No. The guidelines say training from scratch is not required. Our
  contribution is the geometry and artifact handling around the model.

---

## Part 4: Forward warping (DIBR) and the z-buffer

**DIBR = Depth-Image-Based Rendering** [Fehn 2004]: render a new view from an image plus its depth.

**Forward warping:** each *source* pixel is pushed to its *target* position `x − d` (rounded to the
nearest column).

**Collision problem:** two source pixels can land on the same target pixel, e.g. a foreground
object sliding over the background. The **nearer** one must be visible, the same visibility rule as
the z-buffer in rasterisation (Lecture: graphics pipeline).

**Our implementation (vectorised, deterministic):** sort all (target, disparity) pairs with
`np.lexsort`, primarily by target and secondarily by disparity ascending, then keep the **last** entry of
each target group, which has the largest disparity and is therefore the nearest surface.
Code: `stereo3d/warp.py`. Verified by `tests/test_core.py::test_zbuffer_nearest_wins`.

### Likely questions
- *Why forward and not backward warping?* Backward warping needs the disparity of the TARGET view,
  which we don't have. Forward warping uses the source disparity directly, at the cost of holes and collisions.
- *Why not just let numpy overwrite in arbitrary order?* With duplicate indices numpy does not
  guarantee which write wins. Sorting makes the z-test explicit and reproducible.

---

## Part 5: Where holes come from

After warping, some target pixels receive nothing:
1. **Disocclusions:** background that the foreground hid in the left view. They always appear on the
   **right side of foreground objects** (the object moved left further than the background behind it).
   Width = `d_foreground − d_background`.
2. **Cracks:** 1–2 px gaps from rounding when surfaces stretch.
3. **Right image border:** no left pixel maps there. We exclude it from evaluation because it is
   unobservable for every method.

Hand-derived example in `tests/test_core.py`: square at d=8 on background at d=2 means a hole exactly
6 px wide at columns 12–17. The test checks the warper produces exactly this mask.

---

## Part 6: Depth-edge snapping (contribution #1)

**Problem:** the network predicts a smooth *ramp* across object boundaries; real depth *jumps*.
Ramp pixels get in-between disparities, so after warping they land in the middle of the
disocclusion as a smeared ghost ("flying pixels" / halo).

**Fix (`stereo3d/edges.py`):** compute local max (`cv2.dilate`, the foreground side) and local min
(`cv2.erode`, the background side) in a 7×7 window. Where `max − min > 3 px` (a real
discontinuity), replace each pixel by whichever of min/max it is closer to. The ramp becomes a step.

Analogy: morphological operations from image processing used as a robust "which side am I on?" classifier.

---

## Part 7: Depth-aware hole filling (contribution #2)

**Insight:** a disocclusion is, by definition, *background*. Generic inpainting (Telea, Navier-Stokes)
doesn't know this. It blends colours from **both** sides, so the foreground bleeds into the hole.

**Our method (`stereo3d/holefill.py::fill_depth_aware`):**
1. *Background-side propagation:* for each hole pixel, find the nearest valid pixel left and right
   on the same row (computed for all pixels at once with `np.maximum.accumulate`) and copy the one with
   the **smaller disparity** (farther = background).
2. *Depth-guided smoothing:* step 1 leaves horizontal streaks. Each hole pixel is replaced by a
   Gaussian-weighted average of neighbours, **but a neighbour may contribute only if its disparity
   ≤ the hole's background disparity + 1 px**. This is normalised convolution with a depth test as the
   range kernel (like a joint/cross bilateral filter), so foreground pixels can never leak in.

**Baselines we compare against:** no fill, nearest-pixel stretch, Telea [2004] (fast marching),
Navier-Stokes [Bertalmio 2001] (fluid-dynamics PDE), plus our method without step 2 (ablation).

### Likely questions
- *Why not a deep inpainting model (LaMa, Stable Diffusion)?* They hallucinate plausible texture but
  ignore geometry unless you mask the foreground, and they are much slower. Our point is that
  **depth tells you which side to trust**. That idea also applies to learned inpainters (future work).
- *Failure case?* Holes whose true content is a texture not present at the boundary (e.g. text behind
  an object): every local method fails there; only a generative model could guess it.

---

## Part 8: Metrics, and why we need more than one

| Metric | Measures | Weakness |
|---|---|---|
| PSNR | pixel-wise error (log of MSE) | rewards blur, ignores structure |
| SSIM [Wang 2004] | local luminance/contrast/structure | still low-level |
| LPIPS [Zhang 2018] | distance between deep-network features, matches human judgement | needs a network |
| SGBM bad-2px | can a stereo matcher recover the depth we intended? (stereo consistency) | matcher has its own errors, so we report the real-pair reference too |

- We report each on the **whole image** and on the **hole region only** (holes dilated by 2 px to
  include the halo), because outside the holes all methods are identical.
- Real-pair reference: SGBM run on the *actual* Middlebury left/right pair tells us the matcher's own error floor.

---

## Part 9: Our results, and how to talk about them

All numbers are means over the 15 Middlebury scenes (`Results/tables/main_table.csv`); h = hole region.

| | Oracle depth PSNR_h / LPIPS_h | Depth Anything PSNR_h / LPIPS_h |
|---|---|---|
| Telea | 20.57 / 0.168 | 17.97 / 0.230 |
| Navier-Stokes | 20.69 / 0.156 | 17.92 / 0.217 |
| **Ours (full)** | **21.79 / 0.142** | **18.18 / 0.216** |

**Five sentences to remember:**
1. **With correct depth, our filler clearly wins:** +1.2 dB and −15% LPIPS vs Telea, better on 15/15
   scenes in PSNR and 14/15 in LPIPS.
2. **With estimated depth the gain is small** (+0.2 dB, −6% LPIPS) but still consistent (14/15 vs Telea).
   The reason: if the depth boundary is in the wrong place, the "background side" is wrong too.
3. **Depth is the bottleneck:** switching from GT to estimated depth costs 4.8 dB on the whole image,
   four times more than any filler choice. Depth Anything's aligned error is 3 px on average and much worse on thin
   structures (Jadeplant, Vintage).
4. **Edge snapping helps only predicted depth** (LPIPS 0.233 → 0.216), because GT depth already has
   sharp steps. That's why the app enables it for predicted depth.
5. **Our synthetic pairs are stereo-consistent:** SGBM's error on them (11–12% bad-2px) is *lower* than on the
   real pairs (16%). Holes grow linearly with stereo strength (5.7% → 17.5% for 0.5× → 2×).

**Two extra findings worth telling (they show real experimenting, not just running code):**
- **A hypothesis we rejected.** We suspected the halo next to objects came from "mixed" boundary pixels, so we
  tried sampling the background *m* pixels further away. On Middlebury it made every metric slightly worse
  (PSNR_h 21.79 → 21.16 dB for m = 0 → 4), so we kept m = 0. File: `Results/tables/ablation_margin.csv`.
  A negative result is still a result, and it's reported in the paper.
- **A performance bug we found and fixed.** In-the-wild photos ran 3–6× slower than expected. We profiled it
  step by step: just `import torch` made a NumPy sort go from 46 ms to 204 ms. The cause is PyTorch's OpenMP
  worker threads *busy-waiting* (spinning) and stealing CPU time from NumPy/OpenCV. Setting
  `OMP_WAIT_POLICY=PASSIVE` before torch loads (`stereo3d/__init__.py`) fixed it: warp 900 → 260 ms on a 1.2 MP photo.

**Your own photos (`Assets/samples/`, Fig. 1b in the paper):** the hallway (long depth range), the
microphone (big depth jump, best for showing holes), the plush toys (layers + see-through glasses), and the staircase
(thin railing). Depth Anything handles the railing surprisingly well. The microphone is the best photo for showing edge snapping.

**Honest weaknesses (say them before the TA does):**
- Our full filler is the slowest stage (~0.4 s) because the depth-gated convolution is a Python loop.
  The propagation-only variant takes 25 ms and keeps most of the gain.
- Ours is ~0.8 points worse than Telea on SGBM consistency, likely because smooth fills have less texture to match.
- Large holes over textured backgrounds come out smooth or streaky. Inventing texture would need a generative model.

### Likely questions
- *Why is PSNR so low overall (≈20 dB)?* Because we compare with a REAL photo taken from another camera:
  exposure, noise, specular highlights and depth errors all count. Two scenes (MotorcycleE, PianoL) even
  have deliberately different lighting. The *relative* comparison between methods is what matters.
- *Why evaluate only the hole region?* Outside the holes every method outputs identical pixels, so
  whole-image metrics dilute the differences.
- *Why both PSNR and LPIPS?* PSNR rewards blur (Telea's smear can score OK), while LPIPS reflects perceived quality.
  Ours wins on both with oracle depth.
- *What is your individual contribution?* The z-buffered warper, edge snapping, depth-aware filler, the
  evaluation protocol, and the demo. The network and the baselines are borrowed and cited.

---

## Part 10: Demo script (live, about 3 minutes)
1. `python Source_Code/app.py`, then open http://127.0.0.1:7860.
2. Click the **Motorcycle** example, then **Convert**. Show the anaglyph (with red/cyan glasses if you have them).
3. **Pipeline** tab: depth (bright = near), then the magenta holes on the right of the bike: "this is what must be invented."
4. Move **stereo strength** to 6%, Convert again: the holes get wider (matching our E4 sweep).
5. Click **Compare all methods**: point at Telea's red smear vs ours.
6. Upload `Assets/samples/microphone_desk.jpg` (your own photo, which proves it works on unseen input) and Convert.
7. Untick **edge snapping** and Convert: dark ghost pixels trail the microphone's right edge. Tick it again
   and they disappear. This is contribution #1, visible live.
