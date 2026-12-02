"""Hole filling for the synthesised view: baselines plus our depth-aware method.

Baselines
---------
none     : leave holes black (reference only)
stretch  : copy the horizontally nearest valid pixel (classic naive DIBR fill)
telea    : OpenCV fast-marching inpainting  [Telea 2004]
ns       : OpenCV Navier-Stokes inpainting   [Bertalmio et al. 2001]

Ours: depth_aware
------------------
A disocclusion is, by definition, background that the foreground was hiding.
Generic inpainting does not know this and blends colours from BOTH sides of
the hole, so the foreground "bleeds" into the background. We use the warped
disparity to prevent that:

1. Background-side propagation: for each hole pixel, look at the nearest
   valid pixel to the left and to the right on the same row and copy the one
   with the SMALLER disparity (farther away = background).
2. Depth-guided smoothing: the copy step leaves horizontal streaks, so we
   smooth each hole pixel with a Gaussian-weighted average of its
   neighbours, but only neighbours whose disparity is not larger than
   the hole's background disparity (+ tolerance) may contribute. Foreground
   pixels are therefore never used as colour sources (a cross/joint filter
   whose range kernel is a depth test, implemented as normalised convolution).
"""
from __future__ import annotations

import cv2
import numpy as np

METHODS = ("none", "stretch", "telea", "ns", "depth_aware_prop", "depth_aware")


def nearest_valid_indices(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column index of the nearest valid pixel at-or-left / at-or-right of
    every pixel on the same row (-1 when there is none)."""
    h, w = valid.shape
    cols = np.arange(w)[None, :].repeat(h, axis=0)
    left = np.maximum.accumulate(np.where(valid, cols, -1), axis=1)
    right_src = np.where(valid, cols, w)[:, ::-1]
    right = np.minimum.accumulate(right_src, axis=1)[:, ::-1]
    right = np.where(right == w, -1, right)
    return left, right


def fill_none(image: np.ndarray, hole: np.ndarray, **_) -> np.ndarray:
    out = image.copy()
    out[hole] = 0
    return out


def fill_stretch(image: np.ndarray, hole: np.ndarray, **_) -> np.ndarray:
    left, right = nearest_valid_indices(~hole)
    cols = np.arange(hole.shape[1])[None, :]
    dist_l = np.where(left >= 0, cols - left, np.iinfo(np.int64).max)
    dist_r = np.where(right >= 0, right - cols, np.iinfo(np.int64).max)
    pick = np.where(dist_l <= dist_r, left, right)
    return _copy_from_columns(image, hole, pick)


def fill_inpaint(image: np.ndarray, hole: np.ndarray, method: str = "telea", radius: int = 5, **_) -> np.ndarray:
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(np.ascontiguousarray(image), hole.astype(np.uint8) * 255, radius, flag)


def fill_depth_aware(image: np.ndarray, hole: np.ndarray, disparity: np.ndarray,
                     radius: int = 6, sigma: float = 3.0, depth_tol: float = 1.0,
                     smooth: bool = True, bg_margin: int = 0, **_) -> np.ndarray:
    """Our method. ``disparity`` is the WARPED disparity (NaN inside holes).

    ``bg_margin`` > 0 samples the background ``bg_margin`` pixels AWAY from the hole
    boundary and ignores the boundary pixels during smoothing. Estimated depth edges
    often sit slightly inside the true object outline, so the first "background" pixels
    next to a hole can still be foreground colour (a mixed-pixel halo).
    """
    img = image.astype(np.float32)
    disp = np.where(hole, np.nan, disparity).astype(np.float32)
    left, right = nearest_valid_indices(~hole)
    h, w = hole.shape
    rows = np.arange(h)[:, None]

    inf = np.float32(np.inf)
    d_l = np.where(left >= 0, disp[rows, np.maximum(left, 0)], inf)
    d_r = np.where(right >= 0, disp[rows, np.maximum(right, 0)], inf)
    # Background = smaller disparity. Missing side has +inf so it is never picked
    # unless both are missing (whole-row hole, handled by the fallback below).
    use_left = d_l <= d_r
    pick = np.where(use_left, left, right)
    unresolved = hole & (pick < 0)

    if bg_margin > 0:
        # step further into the background, but only onto valid pixels of similar depth
        shifted = np.where(use_left, pick - bg_margin, pick + bg_margin)
        inside = (shifted >= 0) & (shifted < w)
        sc = np.clip(shifted, 0, w - 1)
        ok = inside & ~hole[rows, sc] & (disp[rows, sc] <= np.minimum(d_l, d_r) + depth_tol)
        pick = np.where(ok & (pick >= 0), shifted, pick)

    out = _copy_from_columns(img, hole & ~unresolved, pick)
    bg_disp = disp.copy()
    sel = hole & ~unresolved
    bg_disp[sel] = np.minimum(d_l, d_r)[sel]

    if smooth and sel.any():
        guide = bg_disp
        if bg_margin > 0:
            # boundary pixels within bg_margin of a hole may be mixed: exclude them as sources
            k = np.ones((1, 2 * bg_margin + 1), np.uint8)
            rim = cv2.dilate(hole.astype(np.uint8), k).astype(bool) & ~hole
            guide = bg_disp.copy()
            guide[rim] = np.nan
        out = _depth_guided_smooth(out, guide, sel, radius, sigma, depth_tol)

    out = np.clip(out, 0, 255).astype(np.uint8)
    if unresolved.any():
        out = fill_inpaint(out, unresolved, "telea")
    return out


def _depth_guided_smooth(img: np.ndarray, disp: np.ndarray, targets: np.ndarray,
                         radius: int, sigma: float, depth_tol: float) -> np.ndarray:
    """Normalised convolution evaluated only at ``targets``; a neighbour q
    contributes to p iff disp(q) <= disp(p) + depth_tol (q is not foreground)."""
    h, w = targets.shape
    ty, tx = np.nonzero(targets)
    centre_d = disp[ty, tx]
    acc = np.zeros((len(ty), img.shape[2]), np.float32)
    wsum = np.zeros(len(ty), np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            g = np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
            ny, nx = ty + dy, tx + dx
            inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            ny, nx = np.clip(ny, 0, h - 1), np.clip(nx, 0, w - 1)
            nd = disp[ny, nx]
            ok = inside & np.isfinite(nd) & (nd <= centre_d + depth_tol)
            wgt = g * ok
            acc += wgt[:, None] * img[ny, nx]
            wsum += wgt
    out = img.copy()
    good = wsum > 0
    out[ty[good], tx[good]] = acc[good] / wsum[good, None]
    return out


def _copy_from_columns(image: np.ndarray, mask: np.ndarray, cols: np.ndarray) -> np.ndarray:
    out = image.copy()
    ys, xs = np.nonzero(mask)
    src = cols[ys, xs]
    ok = src >= 0
    out[ys[ok], xs[ok]] = image[ys[ok], src[ok]]
    return out


def fill(method: str, image: np.ndarray, hole: np.ndarray, disparity: np.ndarray | None = None, **kw) -> np.ndarray:
    if method == "none":
        return fill_none(image, hole)
    if method == "stretch":
        return fill_stretch(image, hole)
    if method in ("telea", "ns"):
        return fill_inpaint(image, hole, method)
    if method == "depth_aware_prop":
        return fill_depth_aware(image, hole, disparity, smooth=False, **kw)
    if method == "depth_aware":
        return fill_depth_aware(image, hole, disparity, **kw)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
