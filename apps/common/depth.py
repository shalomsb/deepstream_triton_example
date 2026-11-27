"""Depth helpers shared by lesson 08's DeepStream app and its standalone model tester.

Pure torch: the same code paints frames inside DeepStream (GPU) and PNGs in
test_depth_model.py (CPU or GPU) — so what you test is what you run.
"""

import math

import torch
import torch.nn.functional as F

from .colormap import colorize


def paint_depth(rgb, depth, lut, mode="split", metric_max=None, alpha=0.6):
    """Colour a depth map and write it INTO rgb (in place). Pure torch -> testable on CPU.

    rgb   [H, W, 3] uint8   the frame (may be strided: rows padded to the surface pitch)
    depth [1, h, w] float   the model output
    returns the depth resized to [H, W] (metres for metric models)
    """
    H, W = rgb.shape[:2]
    # Metric models return +inf for "infinitely far" (sky). Bilinear resizing would
    # turn inf * 0 into NaN, so replace non-finite values first.
    depth = torch.nan_to_num(depth.float(), nan=0.0, posinf=1e4, neginf=0.0)
    d = F.interpolate(depth[None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]

    # values -> 0..1, near = 1 (warm colours)
    if metric_max:                                 # metres: fixed scale, comparable over time
        v = 1.0 - d / metric_max
    else:                                          # relative: per-frame robust min/max
        lo, hi = torch.quantile(d[::8, ::8].flatten(), torch.tensor([0.02, 0.98], device=d.device))
        v = (d - lo) / (hi - lo + 1e-6)
    colour = colorize(v, lut)                      # [H, W, 3] uint8

    if mode == "depth":
        rgb.copy_(colour)
    elif mode == "blend":
        rgb.copy_((rgb.float() * (1 - alpha) + colour.float() * alpha).to(torch.uint8))
    else:                                          # split: original | depth
        rgb[:, W // 2:].copy_(colour[:, W // 2:])
    return d


def fov_degrees(focal_px: float, width_px: int) -> float:
    """Horizontal field of view from a focal length in pixels: 2·atan(W / 2f)."""
    return math.degrees(2 * math.atan(width_px / (2 * focal_px)))
