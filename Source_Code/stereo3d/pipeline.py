"""End-to-end 2D -> stereo conversion: disparity -> (edge snap) -> warp -> fill."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .edges import snap_depth_edges
from .holefill import fill
from .warp import forward_warp


@dataclass
class StereoResult:
    left: np.ndarray
    right: np.ndarray
    disparity: np.ndarray       # disparity actually used for warping (after edge snapping)
    warped: np.ndarray          # right view before hole filling (holes = black)
    hole: np.ndarray            # disocclusion / crack mask in the right view
    timings_ms: dict = field(default_factory=dict)


def synthesize_right(left: np.ndarray, disparity: np.ndarray, method: str = "depth_aware",
                     edge_snap: bool = True, edge_kernel: int = 7, edge_threshold: float = 3.0,
                     **fill_kw) -> StereoResult:
    t = {}
    t0 = time.perf_counter()
    disp = snap_depth_edges(disparity, edge_kernel, edge_threshold) if edge_snap else disparity.astype(np.float32)
    t["edge_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    w = forward_warp(left, disp, direction=-1)
    t["warp_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    right = fill(method, w.image, w.hole, w.disparity, **fill_kw)
    t["fill_ms"] = (time.perf_counter() - t0) * 1000

    return StereoResult(left, right, disp, w.image, w.hole, t)
