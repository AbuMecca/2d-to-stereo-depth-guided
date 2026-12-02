"""Monocular depth estimation with Depth Anything V2 [Yang et al. 2024].

We use the Small checkpoint (~25M parameters, Apache-2.0) through Hugging Face
``transformers``. The network outputs RELATIVE INVERSE DEPTH (larger =
nearer), known only up to an affine transform (scale + shift). That is
exactly the quantity disparity is proportional to (see disparity.py).
"""
from __future__ import annotations

import time

import numpy as np

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthEstimator:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        self.model_id = model_id
        self.last_ms = 0.0

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return relative inverse depth (H, W) float32 at the input resolution."""
        torch = self.torch
        h, w = image_rgb.shape[:2]
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            pred = self.model(**inputs).predicted_depth  # (1, h', w')
            pred = torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bicubic", align_corners=False)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.last_ms = (time.perf_counter() - t0) * 1000
        return pred[0, 0].float().cpu().numpy()
