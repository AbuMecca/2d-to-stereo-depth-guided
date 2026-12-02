"""Evaluation metrics.

Image quality vs. the REAL right view (Middlebury im1):
  PSNR  - pixel-wise fidelity (log of mean squared error).
  SSIM  - local structure / contrast / luminance similarity [Wang et al. 2004].
  LPIPS - learned perceptual distance on deep features [Zhang et al. 2018];
          lower = more similar. Penalises blur that PSNR tends to reward.
Each is computed over the full evaluation region AND over the disoccluded
(hole) region only, where the methods actually differ.

Stereo consistency: run semi-global matching (OpenCV StereoSGBM,
[Hirschmueller 2008]) on (left, synthesised right) and compare the recovered
disparity with the disparity we intended to create.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.metrics import structural_similarity

_LPIPS = None


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    if mask is not None:
        if not mask.any():
            return float("nan")
        diff = diff[mask]
    mse = diff.mean()
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    mean, smap = structural_similarity(a, b, channel_axis=2, data_range=255, full=True)
    if mask is None:
        return float(mean)
    return float(smap[mask].mean()) if mask.any() else float("nan")


def lpips_distance(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    global _LPIPS
    import torch
    import lpips  # lazy: pulls AlexNet weights on first use

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if _LPIPS is None:
        _LPIPS = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev).eval()

    def t(x):
        return torch.from_numpy(x).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)

    with torch.no_grad():
        dmap = _LPIPS(t(a), t(b))[0, 0].cpu().numpy()
    if mask is None:
        return float(dmap.mean())
    return float(dmap[mask].mean()) if mask.any() else float("nan")


def sgbm_disparity(left: np.ndarray, right: np.ndarray, max_disp: float, min_disp: int = 0) -> np.ndarray:
    """Disparity of the LEFT image from a stereo pair (NaN where invalid)."""
    num = int(math.ceil((max_disp - min_disp + 8) / 16.0)) * 16
    block = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_disp, numDisparities=max(num, 16), blockSize=block,
        P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = sgbm.compute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), cv2.cvtColor(right, cv2.COLOR_RGB2GRAY))
    d = d.astype(np.float32) / 16.0
    d[d < min_disp] = np.nan
    return d


def disparity_errors(est: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None, bad_px: float = 2.0) -> dict:
    """End-point error and bad-pixel rate of ``est`` w.r.t. ``ref``."""
    m = np.isfinite(ref)
    if mask is not None:
        m &= mask
    covered = m & np.isfinite(est)
    err = np.abs(est[covered] - ref[covered])
    return {
        "epe": float(err.mean()) if err.size else float("nan"),
        f"bad{bad_px:g}": float((err > bad_px).mean() * 100) if err.size else float("nan"),
        "coverage": float(covered.sum() / max(m.sum(), 1) * 100),
    }
