"""GPU colour maps for dense outputs (depth, heat maps) — pure torch, no OpenCV.

turbo(): Google's Turbo colormap via its published 5th-order polynomial fit.
Build the 256-entry LUT once, then colouring a frame is a single gather.
"""

import torch

_TURBO = (
    (0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943),
    (0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604),
    (0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973),
)


def turbo_lut(device) -> torch.Tensor:
    """[256, 3] uint8 RGB lookup table on `device`."""
    x = torch.linspace(0, 1, 256, device=device)
    powers = torch.stack([x ** i for i in range(6)], dim=-1)                 # [256, 6]
    coeffs = torch.tensor(_TURBO, device=device)                            # [3, 6]
    rgb = (powers @ coeffs.T).clamp(0, 1)                                    # [256, 3]
    return (rgb * 255).round().to(torch.uint8)


def colorize(values01: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """[H, W] float in 0..1  ->  [H, W, 3] uint8 via the LUT."""
    idx = (torch.nan_to_num(values01, nan=0.0).clamp(0, 1) * 255).long()   # NaN would index garbage
    return lut[idx]
