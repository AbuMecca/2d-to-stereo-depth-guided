"""Unit tests on a synthetic scene whose correct answer we can derive by hand.

Scene (H=20, W=40): blue background at disparity 2, red square at
disparity 8 covering rows 5..14, cols 10..19.
In the right view: background x -> x-2, square x -> x-8, so
  * the square occupies cols 2..11 and hides background there (z-buffer),
  * a disocclusion opens at cols 12..17 (width 8-2 = 6) on the square's rows,
  * the right border cols 38..39 receive nothing on every row.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stereo3d.edges import snap_depth_edges  # noqa: E402
from stereo3d.holefill import fill  # noqa: E402
from stereo3d.io_utils import read_pfm, write_pfm  # noqa: E402
from stereo3d.warp import forward_warp  # noqa: E402

H, W = 20, 40
BLUE, RED = (0, 0, 255), (255, 0, 0)


def scene():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BLUE
    disp = np.full((H, W), 2.0, np.float32)
    img[5:15, 10:20] = RED
    disp[5:15, 10:20] = 8.0
    return img, disp


def test_hole_locations_match_geometry():
    img, disp = scene()
    w = forward_warp(img, disp)
    expected = np.zeros((H, W), bool)
    expected[:, 38:40] = True          # right border
    expected[5:15, 12:18] = True       # disocclusion
    assert np.array_equal(w.hole, expected)


def test_zbuffer_nearest_wins():
    img, disp = scene()
    w = forward_warp(img, disp)
    # cols 2..7 receive both background and square pixels: the square must win
    assert (w.image[5:15, 2:12] == RED).all()
    assert np.allclose(w.disparity[5:15, 2:12], 8.0)


def test_depth_aware_fills_with_background():
    img, disp = scene()
    w = forward_warp(img, disp)
    ours = fill("depth_aware", w.image, w.hole, w.disparity)
    telea = fill("telea", w.image, w.hole, w.disparity)
    hole = np.zeros((H, W), bool)
    hole[5:15, 12:18] = True
    assert ours[hole][:, 0].max() <= 5          # no red bleeding
    assert telea[hole][:, 0].mean() > 20        # generic inpainting bleeds foreground


def test_stretch_and_none_shapes():
    img, disp = scene()
    w = forward_warp(img, disp)
    for m in ("none", "stretch", "ns", "depth_aware_prop"):
        out = fill(m, w.image, w.hole, w.disparity)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_edge_snap_turns_ramp_into_step():
    d = np.tile(np.array([2, 2, 2, 2, 4, 6, 8, 8, 8, 8], np.float32), (5, 1))
    s = snap_depth_edges(d, kernel=5, threshold=3.0)
    assert set(np.unique(s)) <= {2.0, 8.0}


def test_pfm_roundtrip(tmp_path):
    a = np.random.rand(7, 9).astype(np.float32)
    a[0, 0] = np.inf
    write_pfm(tmp_path / "x.pfm", a)
    b = read_pfm(tmp_path / "x.pfm")
    assert np.array_equal(a, b)
