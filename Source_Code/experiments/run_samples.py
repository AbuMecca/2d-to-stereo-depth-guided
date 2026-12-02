"""Qualitative in-the-wild results on the author's own photos (Assets/samples/).

    python Source_Code/experiments/run_samples.py

For every photo: depth once, then Telea vs ours (both with edge snapping), stereo
outputs, a per-photo comparison crop, and one overview figure
Results/figures/fig_in_the_wild.(png|pdf).
No ground-truth right view exists here, so this experiment is visual only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from stereo3d.depth import DepthEstimator  # noqa: E402
from stereo3d.disparity import to_disparity  # noqa: E402
from stereo3d.io_utils import colorize, read_rgb, write_rgb  # noqa: E402
from stereo3d.pipeline import synthesize_right  # noqa: E402
from stereo3d.render import anaglyph, side_by_side, wiggle_gif  # noqa: E402

SAMPLES = ROOT / "Assets" / "samples"
OUT = ROOT / "Results" / "samples"
FIG = ROOT / "Results" / "figures"
MAX_DISP_PCT = 3.0   # nearest object shifts by 3% of the image width
MAX_SIDE = 1280


def holes_magenta(img, hole):
    out = img.copy()
    out[hole] = (255, 0, 255)
    return out


def main() -> None:
    photos = sorted(p for p in SAMPLES.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    est = DepthEstimator()
    rows, stats = [], []
    for p in photos:
        img = read_rgb(p)
        s = MAX_SIDE / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        est(img)  # warm-up
        inv = est(img)
        disp = to_disparity(inv, MAX_DISP_PCT / 100 * img.shape[1])
        ours = synthesize_right(img, disp, method="depth_aware", edge_snap=True)
        telea = synthesize_right(img, disp, method="telea", edge_snap=True)

        o = OUT / p.stem
        write_rgb(o / "left.png", img)
        write_rgb(o / "depth.png", colorize(inv))
        write_rgb(o / "holes.png", holes_magenta(ours.warped, ours.hole))
        write_rgb(o / "right_ours.png", ours.right)
        write_rgb(o / "right_telea.png", telea.right)
        write_rgb(o / "anaglyph.png", anaglyph(img, ours.right))
        write_rgb(o / "sbs.png", side_by_side(img, ours.right))
        wiggle_gif(img, ours.right, o / "wiggle.gif")
        info = {"photo": p.name, "size": [img.shape[1], img.shape[0]],
                "max_disp_px": round(MAX_DISP_PCT / 100 * img.shape[1], 1),
                "hole_pct": round(float(ours.hole.mean() * 100), 2), "depth_ms": round(est.last_ms, 1),
                **{k: round(v, 1) for k, v in ours.timings_ms.items()},
                "telea_fill_ms": round(telea.timings_ms["fill_ms"], 1)}
        (o / "info.json").write_text(json.dumps(info, indent=2))
        stats.append(info)
        rows.append((p.stem, img, colorize(inv), holes_magenta(ours.warped, ours.hole), anaglyph(img, ours.right)))
        print(json.dumps(info), flush=True)

    # Overview figure: one column-pair per photo (input | anaglyph), depth + holes below
    n = len(rows)
    fig, axes = plt.subplots(2, 2 * n, figsize=(7.16, 2.75))
    for i, (name, img, dep, holes, ana) in enumerate(rows):
        for r, (a, b, ta, tb) in enumerate([(img, ana, "Input", "Anaglyph (ours)"), (dep, holes, "Depth", "Holes (magenta)")]):
            axes[r, 2 * i].imshow(a); axes[r, 2 * i].set_title(ta, fontsize=6)
            axes[r, 2 * i + 1].imshow(b); axes[r, 2 * i + 1].set_title(tb, fontsize=6)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout(pad=0.15, w_pad=0.1, h_pad=1.0)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_in_the_wild_full.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Compact single-row version for the paper: input | anaglyph per photo
    fig, axes = plt.subplots(1, 2 * n, figsize=(7.16, 1.45))
    for i, (name, img, dep, holes, ana) in enumerate(rows):
        axes[2 * i].imshow(img); axes[2 * i].set_title(name.replace("_", " "), fontsize=6)
        axes[2 * i + 1].imshow(ana); axes[2 * i + 1].set_title("anaglyph", fontsize=6)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout(pad=0.1, w_pad=0.1)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_in_the_wild.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2))
    print("saved", FIG / "fig_in_the_wild.png")


if __name__ == "__main__":
    main()
