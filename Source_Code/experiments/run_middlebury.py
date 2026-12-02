"""Reproduce every quantitative result in the paper.

    python Source_Code/experiments/run_middlebury.py            # all scenes
    python Source_Code/experiments/run_middlebury.py --scenes Adirondack Motorcycle

Protocol (Middlebury 2014, MiddEval3 quarter-resolution training set):
  input       = im0 (left view)
  ground truth = im1 (the REAL right view) and disp0GT.pfm (left disparity)
  We synthesise the right view from im0 and compare it with im1.

E1  depth source : GT disparity (oracle) vs Depth Anything V2 (scale/shift aligned to GT)
E2  hole filling : none / stretch / telea / ns / depth_aware_prop / depth_aware,
                   each with and without depth-edge snapping
E3  consistency  : SGBM on (im0, synthesised right) vs intended disparity
E4  sensitivity  : disparity scale sweep -> hole %, SGBM consistency
E5  runtime      : per-stage timings
Evaluation region excludes the right-border strip that no left pixel can see.
The "hole" region is the disocclusion mask dilated by 2 px, so boundary
halos are included.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from stereo3d.depth import DepthEstimator  # noqa: E402
from stereo3d.disparity import align_scale_shift, fill_invalid_background  # noqa: E402
from stereo3d.holefill import METHODS  # noqa: E402
from stereo3d.io_utils import colorize, read_pfm, read_rgb, write_rgb  # noqa: E402
from stereo3d.metrics import disparity_errors, lpips_distance, psnr, sgbm_disparity, ssim  # noqa: E402
from stereo3d.pipeline import synthesize_right  # noqa: E402

DATA = ROOT / "Assets" / "MiddEval3" / "trainingQ"
OUT = ROOT / "Results" / "middlebury"
CACHE = ROOT / "Results" / "cache"
SWEEP_SCALES = (0.5, 1.0, 1.5, 2.0)
SWEEP_METHODS = ("stretch", "telea", "depth_aware")
QUALITATIVE_SCENES = ("Adirondack", "Motorcycle", "Playtable", "Recycle")


def load_scene(name: str):
    d = DATA / name
    left, right = read_rgb(d / "im0.png"), read_rgb(d / "im1.png")
    gt = read_pfm(d / "disp0GT.pfm")
    gt[~np.isfinite(gt)] = np.nan
    return left, right, gt


def predict_depth(est: DepthEstimator, name: str, left: np.ndarray) -> tuple[np.ndarray, float]:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}_da_v2_small.npy"
    est(left)  # warm-up + timing on every run (timing is reported, prediction is cached)
    inv = est(left)
    ms = est.last_ms
    np.save(f, inv)
    return inv, ms


def evaluate(left, right_gt, res, intended_disp, eval_mask, with_lpips=True) -> dict:
    hole_region = cv2.dilate(res.hole.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & eval_mask
    syn = res.right
    row = {
        "hole_pct": float(res.hole[eval_mask].mean() * 100),
        "psnr": psnr(syn, right_gt, eval_mask),
        "ssim": ssim(syn, right_gt, eval_mask),
        "psnr_hole": psnr(syn, right_gt, hole_region),
        "ssim_hole": ssim(syn, right_gt, hole_region),
    }
    if with_lpips:
        row["lpips"] = lpips_distance(syn, right_gt, eval_mask)
        row["lpips_hole"] = lpips_distance(syn, right_gt, hole_region)
    est = sgbm_disparity(left, syn, max_disp=float(np.nanmax(intended_disp)))
    e = disparity_errors(est, intended_disp, eval_mask)
    row.update({"sgbm_epe": e["epe"], "sgbm_bad2": e["bad2"], "sgbm_cov": e["coverage"]})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--no-lpips", action="store_true")
    args = ap.parse_args()

    scenes = args.scenes or sorted(p.name for p in DATA.iterdir() if p.is_dir())
    OUT.mkdir(parents=True, exist_ok=True)
    est = DepthEstimator()
    rows, sweep, refs, align = [], [], [], []

    for name in scenes:
        t_scene = time.perf_counter()
        left, right_gt, gt = load_scene(name)
        h, w = gt.shape
        margin = int(math.ceil(np.nanmax(gt))) + 1
        eval_mask = np.zeros((h, w), bool)
        eval_mask[:, : w - margin] = True

        inv, depth_ms = predict_depth(est, name, left)
        da_disp, a, b = align_scale_shift(inv, gt, np.isfinite(gt))
        gt_disp = fill_invalid_background(gt)
        valid = np.isfinite(gt)
        align.append({"scene": name, "a": a, "b": b,
                      "depth_epe_px": float(np.abs(da_disp[valid] - gt[valid]).mean()),
                      "depth_bad2": float((np.abs(da_disp[valid] - gt[valid]) > 2).mean() * 100),
                      "depth_ms": depth_ms, "h": h, "w": w})

        # Reference: how well does SGBM recover GT from the REAL pair?
        ref = disparity_errors(sgbm_disparity(left, right_gt, float(np.nanmax(gt))), gt, eval_mask)
        refs.append({"scene": name, **{f"real_{k}": v for k, v in ref.items()}})

        sources = {"gt": gt_disp, "da": da_disp}
        for src, disp in sources.items():
            for snap in (False, True):
                for m in METHODS:
                    res = synthesize_right(left, disp, method=m, edge_snap=snap)
                    r = evaluate(left, right_gt, res, res.disparity, eval_mask, not args.no_lpips)
                    rows.append({"scene": name, "depth": src, "edge_snap": snap, "method": m, **r, **res.timings_ms})
                    if name in QUALITATIVE_SCENES and src == "da" and snap:
                        q = OUT / "qualitative" / name
                        write_rgb(q / f"right_{m}.png", res.right)
                        if m == "none":
                            write_rgb(q / "left.png", left)
                            write_rgb(q / "right_gt.png", right_gt)
                            write_rgb(q / "depth_da.png", colorize(inv))
                            write_rgb(q / "disp_gt.png", colorize(gt))
                            write_rgb(q / "hole_mask.png", (res.hole * 255).astype(np.uint8)[..., None].repeat(3, 2))

        # E4: baseline sweep (no GT right view exists for other baselines -> hole % and SGBM only)
        for s in SWEEP_SCALES:
            for m in SWEEP_METHODS:
                res = synthesize_right(left, da_disp * s, method=m, edge_snap=True)
                e = disparity_errors(sgbm_disparity(left, res.right, float(np.nanmax(da_disp * s))), res.disparity, eval_mask)
                sweep.append({"scene": name, "scale": s, "method": m, "hole_pct": float(res.hole[eval_mask].mean() * 100),
                              "sgbm_epe": e["epe"], "sgbm_bad2": e["bad2"], "fill_ms": res.timings_ms["fill_ms"]})
        print(f"[{name}] {w}x{h} done in {time.perf_counter() - t_scene:.1f}s", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "e1_e2_e3_rows.csv", index=False)
    pd.DataFrame(sweep).to_csv(OUT / "e4_sweep.csv", index=False)
    pd.DataFrame(refs).to_csv(OUT / "e3_real_pair_reference.csv", index=False)
    pd.DataFrame(align).to_csv(OUT / "e1_depth_alignment.csv", index=False)

    import torch, transformers  # noqa: E401
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
           "opencv": cv2.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "depth_model": est.model_id, "scenes": scenes}
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    print(f"Wrote results to {OUT}")


if __name__ == "__main__":
    main()
