"""Depth-edge preprocessing ("flying pixel" removal).

A neural depth network outputs a SMOOTH ramp across object boundaries, but
real depth jumps abruptly. Pixels on the ramp get intermediate disparities,
so after warping they land inside the disocclusion as a smeared ghost
of the boundary ("flying pixels" / halo artefacts).

Fix: inside a narrow band around strong disparity discontinuities, snap each
pixel to whichever side of the edge it is closer to: the local maximum
(foreground) or the local minimum (background). The ramp becomes a clean
step, so a boundary pixel is warped either with the object or with the background,
never halfway between them.
"""
from __future__ import annotations

import cv2
import numpy as np


def snap_depth_edges(disparity: np.ndarray, kernel: int = 7, threshold: float = 3.0) -> np.ndarray:
    """Return a copy of ``disparity`` with ramps at discontinuities snapped.

    kernel    -- odd window size (pixels) for local min / max.
    threshold -- minimum local disparity range (pixels) to count as an edge.
    """
    d = np.asarray(disparity, dtype=np.float32)
    k = np.ones((kernel, kernel), np.uint8)
    local_max = cv2.dilate(d, k)   # foreground side
    local_min = cv2.erode(d, k)    # background side
    band = (local_max - local_min) > threshold
    snapped = np.where(d - local_min < local_max - d, local_min, local_max)
    return np.where(band, snapped, d).astype(np.float32)
