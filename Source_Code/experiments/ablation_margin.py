"""Ablation: background sampling margin of our depth-aware filler.

    python Source_Code/experiments/ablation_margin.py
Requires run_middlebury.py to have run first (uses its cached depth predictions).
Writes Results/tables/ablation_margin.csv
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_middlebury import CACHE, DATA, ROOT, evaluate, load_scene  # noqa: E402
from stereo3d.disparity import align_scale_shift, fill_invalid_background  # noqa: E402
from stereo3d.pipeline import synthesize_right  # noqa: E402

MARGINS = (0, 1, 2, 3, 4)


def main() -> None:
    rows = []
    for name in sorted(p.name for p in DATA.iterdir() if p.is_dir()):
        left, right_gt, gt = load_scene(name)
        h, w = gt.shape
        eval_mask = np.zeros((h, w), bool)
        eval_mask[:, : w - int(math.ceil(np.nanmax(gt))) + -1] = True
        inv = np.load(CACHE / f"{name}_da_v2_small.npy")
        sources = {"gt": (fill_invalid_background(gt), False),
                   "da": (align_scale_shift(inv, gt, np.isfinite(gt))[0], True)}
        for src, (disp, snap) in sources.items():
            for m in MARGINS:
                res = synthesize_right(left, disp, method="depth_aware", edge_snap=snap, bg_margin=m)
                r = evaluate(left, right_gt, res, res.disparity, eval_mask)
                rows.append({"scene": name, "depth": src, "bg_margin": m, **r, "fill_ms": res.timings_ms["fill_ms"]})
        print(name, flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "Results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "Results" / "middlebury" / "ablation_margin_rows.csv", index=False)
    s = df.groupby(["depth", "bg_margin"])[["psnr_hole", "ssim_hole", "lpips_hole", "psnr", "fill_ms"]].mean()
    s.to_csv(out / "ablation_margin.csv", float_format="%.4f")
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
