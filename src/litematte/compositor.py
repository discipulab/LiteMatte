"""Mask upscaling and background compositing (blur or replacement image).

Images are float tensors (1, C, H, W) in [0, 1]. Intermediate blur buffers are quantised to 1/255.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

BLUR_WIDTH = 176
_TAPS = torch.exp(-(torch.arange(-9, 10, dtype=torch.float32) ** 2) / 15.125)
_TAPS = _TAPS / _TAPS.sum()


def _resize(x, height, width):
    return F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)


def _rgba8(x):
    return torch.round(x.clamp(0, 1) * 255) / 255


def upscale(mask_u8, width, height, device="cpu"):
    """Bilinear u8 mask upscale, floored, with contrast gain 3.25 around 128. Returns (1, 1, H, W) u8 values."""
    m = torch.as_tensor(np.asarray(mask_u8, np.float32), device=device)
    m = m.reshape(1, 1, *m.shape[-2:])
    up = torch.floor(_resize(m, height, width))
    return torch.floor((up - 128) * 3.25 + 128).clamp(0, 255)


def _blur(source, mask_u8):
    """Alpha-weighted separable 19-tap Gaussian of the background on a 176-px-wide buffer."""
    h, w = source.shape[-2:]
    bh = math.ceil(h * BLUR_WIDTH / w)
    a = 1 - upscale(mask_u8, BLUR_WIDTH, bh, source.device) / 255
    weighted = _rgba8(torch.cat([_resize(source, bh, BLUR_WIDTH) * a, a], 1))
    taps = _TAPS.to(source.device)
    for kernel, pad in ((taps.view(1, 1, 1, 19), (9, 9, 0, 0)), (taps.view(1, 1, 19, 1), (0, 0, 9, 9))):
        weighted = _rgba8(
            F.conv2d(F.pad(weighted, pad, mode="replicate"), kernel.expand(4, 1, *kernel.shape[2:]), groups=4)
        )
    bg = _resize(weighted, h, w)
    return bg[:, :3] / bg[:, 3:].clamp_min(1e-5)


def _cover(background, height, width):
    """Cover-fit (centre crop) of the replacement image, bilinear with edge clamping."""
    bh, bw = background.shape[-2:]
    scale = max(width / bw, height / bh)
    sx, sy = width / (bw * scale), height / (bh * scale)
    u = ((torch.arange(width, device=background.device) + 0.5) / width - 0.5) * sx + 0.5
    v = ((torch.arange(height, device=background.device) + 0.5) / height - 0.5) * sy + 0.5
    grid = torch.stack(torch.meshgrid(v * 2 - 1, u * 2 - 1, indexing="ij")[::-1], -1)[None]
    return F.grid_sample(background, grid, mode="bilinear", padding_mode="border", align_corners=False)


@torch.no_grad()
def composite(frame_rgb, mask_u8, background=None, device="cpu"):
    """Composite a frame over a blurred (``background=None``) or replaced background.

    frame_rgb: (H, W, 3) uint8. mask_u8: grid mask (gh, gw). background: (h, w, 3) uint8 RGB.
    Returns (H, W, 3) uint8 RGB.
    """
    h, w = frame_rgb.shape[:2]
    source = torch.as_tensor(frame_rgb, device=device).permute(2, 0, 1)[None].float() / 255
    alpha = upscale(mask_u8, w, h, device) / 255
    if background is None:
        bg = _blur(source, mask_u8)
    else:
        bg = _cover(torch.as_tensor(background, device=device).permute(2, 0, 1)[None].float() / 255, h, w)
    out = source * alpha + bg * (1 - alpha)
    return torch.round(out.clamp(0, 1) * 255)[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()
