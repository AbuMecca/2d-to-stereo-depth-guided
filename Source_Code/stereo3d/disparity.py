"""Turning a monocular depth prediction into pixel disparity.

Stereo geometry: for a rectified camera pair with focal length f (pixels) and
baseline B, a point at depth Z appears shifted horizontally by

        d = f * B / Z          (disparity, in pixels)

so disparity is proportional to INVERSE depth. Depth Anything V2 predicts a
*relative* inverse depth (correct up to an unknown scale and shift), so:

* for in-the-wild images we choose the scale ourselves (``max_disp``: how
  many pixels the nearest object shifts) and a ``convergence`` value that
  decides which depth lands on the screen plane (zero disparity);
* for evaluation against ground truth we fit scale and shift by least
  squares, the standard protocol for affine-invariant depth models (MiDaS).
"""
from __future__ import annotations

import numpy as np


def normalize(inv_depth: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    """Robustly rescale relative inverse depth to [0, 1] (1 = nearest)."""
    v = np.asarray(inv_depth, dtype=np.float32)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    return np.clip((v - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def to_disparity(inv_depth: np.ndarray, max_disp: float, convergence: float = 0.0) -> np.ndarray:
    """Map relative inverse depth to signed pixel disparity.

    ``convergence`` in [0, 1] is the normalised depth placed at zero parallax:
    pixels nearer than it get positive disparity (pop out of the screen),
    farther pixels get negative disparity (appear behind the screen).
    """
    n = normalize(inv_depth)
    return (max_disp * (n - convergence)).astype(np.float32)


def align_scale_shift(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    """Least-squares fit of ``a * pred + b`` to ``target`` over ``mask``.

    Returns the aligned prediction and (a, b).
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    m = np.isfinite(target) & np.isfinite(pred)
    if mask is not None:
        m &= mask.astype(bool)
    A = np.stack([pred[m], np.ones(m.sum())], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, target[m], rcond=None)
    return (a * pred + b).astype(np.float32), float(a), float(b)


def fill_invalid_background(disp: np.ndarray) -> np.ndarray:
    """Fill non-finite disparities row-wise with the *farther* (smaller)
    of the nearest valid left/right neighbours.

    Middlebury GT marks unknown pixels as inf; most of them are occluded
    background, so the background neighbour is the right guess.
    """
    from .holefill import nearest_valid_indices  # local import avoids a cycle

    d = np.asarray(disp, dtype=np.float32).copy()
    invalid = ~np.isfinite(d)
    if not invalid.any():
        return d
    left, right = nearest_valid_indices(~invalid)
    rows = np.arange(d.shape[0])[:, None].repeat(d.shape[1], axis=1)
    big = np.float32(np.inf)
    dl = np.where(left >= 0, d[rows, np.maximum(left, 0)], big)
    dr = np.where(right >= 0, d[rows, np.maximum(right, 0)], big)
    fill = np.minimum(dl, dr)
    d[invalid] = fill[invalid]
    d[~np.isfinite(d)] = np.nanmin(d[np.isfinite(d)])  # whole-row fallback
    return d
