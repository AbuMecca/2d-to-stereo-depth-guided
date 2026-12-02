"""Depth-Image-Based Rendering (DIBR): forward warping with a z-buffer.

Every pixel (x, y) of the LEFT image is moved to (x - d(x, y), y) in the
new RIGHT view (the right camera sits to the right, so content moves left,
and nearer content moves further).

Two things go wrong when pixels are pushed forward:

1. Collisions: several source pixels land on the same target pixel. The
   nearer one (larger disparity) must win, exactly like a z-buffer in
   rasterisation. We resolve this deterministically by sorting.
2. Holes: some target pixels receive nothing.
   * Disocclusions: background that was hidden behind a foreground
     object in the left view becomes visible. They appear on the RIGHT side
     of foreground objects (the side the object moved away from).
   * Cracks: 1-2 px gaps caused by rounding / surface stretching.
   * The right image border, which no left pixel maps to.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WarpResult:
    image: np.ndarray      # (H, W, 3) uint8, holes set to 0
    disparity: np.ndarray  # (H, W) float32 disparity of the winning pixel, NaN in holes
    hole: np.ndarray       # (H, W) bool, True where nothing landed


def forward_warp(image: np.ndarray, disparity: np.ndarray, direction: int = -1) -> WarpResult:
    """Warp ``image`` horizontally by ``direction * disparity`` with z-buffering.

    ``direction=-1`` synthesises the right view from a left image
    (x_target = x - d); ``+1`` synthesises a left view from a right image.
    """
    img = np.asarray(image)
    disp = np.asarray(disparity, dtype=np.float32)
    h, w = disp.shape

    xs = np.arange(w, dtype=np.float32)[None, :]
    xt = np.rint(xs + direction * disp).astype(np.int64)       # target column
    ys = np.arange(h, dtype=np.int64)[:, None].repeat(w, axis=1)

    valid = (xt >= 0) & (xt < w) & np.isfinite(disp)
    src = np.flatnonzero(valid)                                  # flat source indices
    tgt = (ys * w + xt)[valid]                                   # flat target indices
    dv = disp.reshape(-1)[src]

    # Sort by target, then by disparity ascending: the LAST entry of each
    # target group is the nearest surface -> the z-buffer winner.
    order = np.lexsort((dv, tgt))
    tgt_sorted = tgt[order]
    is_last = np.ones(len(order), dtype=bool)
    is_last[:-1] = tgt_sorted[:-1] != tgt_sorted[1:]
    win_src = src[order][is_last]
    win_tgt = tgt_sorted[is_last]

    out = np.zeros_like(img).reshape(h * w, -1)
    out[win_tgt] = img.reshape(h * w, -1)[win_src]
    out_disp = np.full(h * w, np.nan, dtype=np.float32)
    out_disp[win_tgt] = dv[order][is_last]
    hole = np.ones(h * w, dtype=bool)
    hole[win_tgt] = False

    return WarpResult(out.reshape(img.shape), out_disp.reshape(h, w), hole.reshape(h, w))
