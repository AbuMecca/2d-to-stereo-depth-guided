"""Stereo output formats that need no VR headset.

* Red-cyan anaglyph: the left eye gets the red channel, the right eye gets green+blue.
  Viewed with cheap red/cyan glasses.
* Side-by-side (SBS): standard input for 3D TVs, phone VR viewers, and
  free-viewing (cross-eye uses the swapped order R|L).
* Wiggle GIF: alternates L and R; motion parallax gives a depth cue
  with no glasses at all.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def anaglyph(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    out = right.copy()
    out[..., 0] = left[..., 0]
    return out


def side_by_side(left: np.ndarray, right: np.ndarray, cross_eye: bool = False) -> np.ndarray:
    return np.hstack([right, left] if cross_eye else [left, right])


def wiggle_gif(left: np.ndarray, right: np.ndarray, path: str | Path, ms: int = 140) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [Image.fromarray(left), Image.fromarray(right)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)
    return path
