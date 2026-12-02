"""stereo3d: depth-guided 2D-to-stereoscopic image conversion."""
import os

# NumPy/OpenCV start their thread pools before PyTorch is imported (lazily, in depth.py).
# PyTorch's OpenMP runtime then busy-waits ("spins") its idle worker threads, which
# slowed our CPU stages (warp, hole filling) 3-6x on Windows in our measurements.
# Passive waiting makes idle OpenMP threads sleep instead. This must be set before torch loads.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from .pipeline import StereoResult, synthesize_right  # noqa: E402

__all__ = ["StereoResult", "synthesize_right"]
