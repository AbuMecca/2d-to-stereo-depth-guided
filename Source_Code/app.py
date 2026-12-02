"""Interactive demo (Gradio web UI).

    python Source_Code/app.py         -> open http://127.0.0.1:7860

Upload any photo, tune the stereo strength / screen plane, switch the
hole-filling method and see depth, holes, right view, anaglyph, SBS and a
wiggle GIF update. "Compare all methods" renders every hole filler side by side.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from stereo3d.depth import DepthEstimator
from stereo3d.disparity import to_disparity
from stereo3d.holefill import METHODS
from stereo3d.io_utils import colorize
from stereo3d.pipeline import synthesize_right
from stereo3d.render import anaglyph, side_by_side, wiggle_gif

ROOT = Path(__file__).resolve().parents[1]
MAX_SIDE = 1024
_est: DepthEstimator | None = None
_depth_cache: dict[str, np.ndarray] = {}

METHOD_LABELS = {
    "depth_aware": "Ours: depth-aware (propagation + depth-guided smoothing)",
    "depth_aware_prop": "Ours: background propagation only",
    "telea": "Telea inpainting (baseline)",
    "ns": "Navier-Stokes inpainting (baseline)",
    "stretch": "Nearest-pixel stretch (baseline)",
    "none": "No filling (show holes)",
}


def _prepare(img: np.ndarray) -> np.ndarray:
    s = MAX_SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def _depth(img: np.ndarray) -> tuple[np.ndarray, float]:
    global _est
    if _est is None:
        _est = DepthEstimator()
    key = hashlib.md5(img.tobytes()).hexdigest()
    if key not in _depth_cache:
        _depth_cache[key] = _est(img)
        return _depth_cache[key], _est.last_ms
    return _depth_cache[key], 0.0


def _highlight_holes(warped: np.ndarray, hole: np.ndarray) -> np.ndarray:
    out = warped.copy()
    out[hole] = (255, 0, 255)
    return out


def convert(img, max_disp_pct, convergence, method_label, edge_snap):
    if img is None:
        raise gr.Error("Please upload an image first.")
    img = _prepare(img[..., :3])
    inv, depth_ms = _depth(img)
    method = next(k for k, v in METHOD_LABELS.items() if v == method_label)
    disp = to_disparity(inv, max_disp_pct / 100 * img.shape[1], convergence)
    res = synthesize_right(img, disp, method=method, edge_snap=edge_snap)
    gif = wiggle_gif(img, res.right, Path(tempfile.gettempdir()) / "stereo3d_wiggle.gif")
    t = res.timings_ms
    info = (f"Resolution {img.shape[1]}x{img.shape[0]} | max disparity {max_disp_pct / 100 * img.shape[1]:.1f}px | "
            f"holes {res.hole.mean() * 100:.2f}% of pixels\n"
            f"Depth {'(cached)' if depth_ms == 0 else f'{depth_ms:.0f} ms'} | edge snap {t['edge_ms']:.1f} ms | "
            f"warp {t['warp_ms']:.1f} ms | fill {t['fill_ms']:.1f} ms")
    return (colorize(inv), _highlight_holes(res.warped, res.hole), res.right,
            anaglyph(img, res.right), side_by_side(img, res.right), str(gif), info)


def compare(img, max_disp_pct, convergence, edge_snap):
    if img is None:
        raise gr.Error("Please upload an image first.")
    img = _prepare(img[..., :3])
    inv, _ = _depth(img)
    disp = to_disparity(inv, max_disp_pct / 100 * img.shape[1], convergence)
    return [(synthesize_right(img, disp, method=m, edge_snap=edge_snap).right, METHOD_LABELS[m]) for m in METHODS]


def examples() -> list[list[str]]:
    paths = sorted((ROOT / "Assets" / "samples").glob("*.[jp][pn]g"))
    mb = ROOT / "Assets" / "MiddEval3" / "trainingQ"
    paths += [mb / s / "im0.png" for s in ("Adirondack", "Motorcycle", "Playtable") if (mb / s / "im0.png").exists()]
    return [[str(p)] for p in paths]


with gr.Blocks(title="2D-to-Stereo Converter") as demo:
    gr.Markdown("## Depth-Guided 2D-to-Stereoscopic Conversion\n"
                "Depth Anything V2 → disparity → z-buffered DIBR warp → occlusion-aware hole filling. "
                "Magenta = disoccluded pixels that must be invented.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", label="Input (left view)")
            strength = gr.Slider(0.5, 8, value=3, step=0.25, label="Stereo strength: max disparity (% of width)")
            conv = gr.Slider(0, 1, value=0, step=0.05, label="Screen plane (0 = everything pops out, 1 = everything behind)")
            method = gr.Dropdown(list(METHOD_LABELS.values()), value=METHOD_LABELS["depth_aware"], label="Hole filling")
            snap = gr.Checkbox(value=True, label="Depth-edge snapping (removes flying pixels)")
            run = gr.Button("Convert", variant="primary")
            cmp_btn = gr.Button("Compare all methods")
            if examples():
                gr.Examples(examples(), inputs=[inp])
        with gr.Column(scale=2):
            info = gr.Textbox(label="Stats", lines=2)
            with gr.Tab("Anaglyph (red-cyan)"):
                ana = gr.Image(label="Anaglyph")
            with gr.Tab("Side-by-side"):
                sbs = gr.Image(label="Left | Right")
            with gr.Tab("Wiggle"):
                gif = gr.Image(label="Wiggle stereo", type="filepath")
            with gr.Tab("Pipeline"):
                with gr.Row():
                    dep = gr.Image(label="Depth (bright = near)")
                    warped = gr.Image(label="Warped right view, holes in magenta")
                right = gr.Image(label="Final right view")
            with gr.Tab("Method comparison"):
                gallery = gr.Gallery(label="Right view per method", columns=3, height="auto")
    outs = [dep, warped, right, ana, sbs, gif, info]
    run.click(convert, [inp, strength, conv, method, snap], outs)
    cmp_btn.click(compare, [inp, strength, conv, snap], gallery)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
