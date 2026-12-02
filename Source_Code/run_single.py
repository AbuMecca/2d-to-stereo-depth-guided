"""Convert one ordinary photo into a stereo pair.

Example:
    python Source_Code/run_single.py --image Assets/samples/street.jpg
Outputs go to Results/single/<image-name>/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stereo3d.depth import DepthEstimator
from stereo3d.disparity import to_disparity
from stereo3d.holefill import METHODS
from stereo3d.io_utils import colorize, read_rgb, write_rgb
from stereo3d.pipeline import synthesize_right
from stereo3d.render import anaglyph, side_by_side, wiggle_gif

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default Results/single/<name>)")
    ap.add_argument("--max-disp-pct", type=float, default=3.0, help="nearest-object shift as %% of image width")
    ap.add_argument("--convergence", type=float, default=0.0, help="0..1, normalised depth placed at screen plane")
    ap.add_argument("--method", choices=METHODS, default="depth_aware")
    ap.add_argument("--no-edge-snap", action="store_true")
    ap.add_argument("--max-side", type=int, default=1280, help="resize so the longer side is at most this")
    args = ap.parse_args()

    img = read_rgb(args.image)
    scale = args.max_side / max(img.shape[:2])
    if scale < 1:
        import cv2
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    out = args.out or ROOT / "Results" / "single" / args.image.stem
    out.mkdir(parents=True, exist_ok=True)

    est = DepthEstimator()
    inv = est(img)
    max_disp = args.max_disp_pct / 100 * img.shape[1]
    disp = to_disparity(inv, max_disp, args.convergence)
    res = synthesize_right(img, disp, method=args.method, edge_snap=not args.no_edge_snap)

    write_rgb(out / "left.png", img)
    write_rgb(out / "depth.png", colorize(inv))
    write_rgb(out / "warped_with_holes.png", res.warped)
    write_rgb(out / "right.png", res.right)
    write_rgb(out / "anaglyph.png", anaglyph(img, res.right))
    write_rgb(out / "sbs.png", side_by_side(img, res.right))
    write_rgb(out / "sbs_crosseye.png", side_by_side(img, res.right, cross_eye=True))
    wiggle_gif(img, res.right, out / "wiggle.gif")

    info = {"image": str(args.image), "size": list(img.shape[:2]), "max_disp_px": max_disp,
            "convergence": args.convergence, "method": args.method, "edge_snap": not args.no_edge_snap,
            "hole_pct": float(res.hole.mean() * 100), "depth_ms": est.last_ms, **res.timings_ms}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print(f"Saved outputs to {out}")


if __name__ == "__main__":
    main()
