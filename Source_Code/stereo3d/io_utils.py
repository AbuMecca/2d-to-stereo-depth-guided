"""Image / disparity I/O helpers.

PFM ("Portable Float Map") is the format Middlebury uses for ground-truth
disparity. Layout: a text header ("PF" = 3 channels, "Pf" = 1 channel),
then "width height", then a scale whose sign gives the byte order
(negative = little-endian), then raw float32 rows stored BOTTOM-TO-TOP.
Unknown disparities are stored as +inf.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_pfm(path: str | Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("PF", "Pf"):
            raise ValueError(f"{path}: not a PFM file (header {header!r})")
        channels = 3 if header == "PF" else 1
        dims = f.readline().decode("ascii").strip()
        while dims.startswith("#"):  # tolerate comment lines
            dims = f.readline().decode("ascii").strip()
        width, height = map(int, dims.split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, dtype=endian + "f4", count=width * height * channels)
    shape = (height, width, channels) if channels == 3 else (height, width)
    data = data.reshape(shape)
    return np.ascontiguousarray(np.flipud(data)).astype(np.float32)


def write_pfm(path: str | Path, data: np.ndarray) -> None:
    data = np.asarray(data, dtype=np.float32)
    channels = 3 if data.ndim == 3 else 1
    with open(path, "wb") as f:
        f.write(("PF\n" if channels == 3 else "Pf\n").encode("ascii"))
        f.write(f"{data.shape[1]} {data.shape[0]}\n".encode("ascii"))
        f.write(b"-1.0\n")  # negative scale -> little-endian
        np.flipud(data).astype("<f4").tofile(f)


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB (OpenCV reads BGR, so we convert)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR))


def read_calib(path: str | Path) -> dict[str, str]:
    """Parse a Middlebury calib.txt (key=value lines)."""
    out: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def colorize(values: np.ndarray, cmap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Map a float array to an RGB visualisation (ignores non-finite values)."""
    v = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(v)
    lo, hi = (np.percentile(v[finite], [1, 99]) if finite.any() else (0.0, 1.0))
    norm = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    norm[~finite] = 0
    bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cmap)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
