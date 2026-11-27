"""Paint instance masks INTO a frame on the GPU (lessons 09 and 10).

Why paint instead of attaching obj.mask_params? DeepStream frees mask memory
with g_free() when metadata is recycled (nvdsmeta_pool.c) — memory that a
Python/numpy array owns. Painting the pixels ourselves is safe and fast.
"""

import torch
import torch.nn.functional as F

from .draw import _PALETTE


def palette_rgb(indices, device) -> torch.Tensor:
    """[K] ids -> [K, 3] float RGB 0..255, the SAME colours draw.color_for() uses for boxes."""
    lut = torch.tensor(_PALETTE, device=device) * 255.0
    idx = torch.nan_to_num(torch.as_tensor(indices, dtype=torch.float64, device=device), nan=0.0)
    # untracked objects carry id 2**64-1 (~1.8e19 as float): casting that to int64 overflows
    idx = torch.where((idx >= 0) & (idx < 2**31), idx, torch.zeros_like(idx)).long()
    return lut[idx % len(_PALETTE)]


def paint_masks(rgb, mask_logits, colors=None, alpha=0.5):
    """Blend K masks into rgb [H, W, 3] uint8, in place. Pure torch -> testable on CPU.

    mask_logits [K, h, w]  logits covering the WHOLE (squash-resized) model input,
                           so a plain resize maps them onto the frame.
                           logit > 0  <=>  probability > 0.5
    colors      [K, 3]     optional per-mask RGB (0..255); default: palette by index
    returns the boolean masks at frame size [K, H, W]
    """
    H, W = rgb.shape[:2]
    K = mask_logits.shape[0]
    m = F.interpolate(mask_logits[None].float(), size=(H, W), mode="bilinear", align_corners=False)[0] > 0
    if colors is None:
        colors = palette_rgb(torch.arange(K), rgb.device)
    covered = m.any(0)                                                     # [H, W]
    owner = (m.float() * torch.arange(1, K + 1, device=m.device).view(K, 1, 1)).argmax(0)
    colour = colors.to(rgb.device).float()[owner]                          # [H, W, 3]
    blended = (rgb.float() * (1 - alpha) + colour * alpha).to(torch.uint8)
    rgb.copy_(torch.where(covered[..., None], blended, rgb))
    return m
