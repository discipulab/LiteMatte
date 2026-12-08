"""Mapping and segmentation networks.

Layout is NCHW. Numerics that differ from PyTorch defaults are reproduced exactly:

- TF "SAME" padding (asymmetric for stride 2: the extra row/column goes bottom/right).
- Legacy resizes (align_corners=False, half_pixel_centers=False).
- A polynomial sigmoid approximation on the segmentation head.

Layer registration order matches the source graph and must not change: checkpoints depend on it.
"""

import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MM_CHANNELS = 208


def default_weights() -> Path:
    """``$LITEMATTE_WEIGHTS`` if set, otherwise ``model/litematte.pt`` in the repository root."""
    env = os.environ.get("LITEMATTE_WEIGHTS")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "model" / "litematte.pt"


def same_pad(x, kernel, stride):
    pads = []
    for size in (x.shape[3], x.shape[2]):
        out = math.ceil(size / stride)
        total = max((out - 1) * stride + kernel - size, 0)
        pads += [total // 2, total - total // 2]
    return F.pad(x, pads) if any(pads) else x


def resize_nearest_legacy(x, size):
    h, w = x.shape[2:]
    oh, ow = size
    rows = torch.clamp(torch.floor(torch.arange(oh, device=x.device) * (h / oh)).long(), max=h - 1)
    cols = torch.clamp(torch.floor(torch.arange(ow, device=x.device) * (w / ow)).long(), max=w - 1)
    return x[:, :, rows][:, :, :, cols]


def resize_bilinear_legacy(x, size):
    h, w = x.shape[2:]
    oh, ow = size

    def axis(n_in, n_out):
        src = torch.arange(n_out, device=x.device, dtype=torch.float32) * (n_in / n_out)
        lo = torch.floor(src).long().clamp(max=n_in - 1)
        hi = (lo + 1).clamp(max=n_in - 1)
        return lo, hi, (src - lo.float()).to(x.dtype)

    y0, y1, fy = axis(h, oh)
    x0, x1, fx = axis(w, ow)
    fx = fx.view(1, 1, 1, ow)
    top = x[:, :, y0]
    bottom = x[:, :, y1]
    top = top[..., x0] + (top[..., x1] - top[..., x0]) * fx
    bottom = bottom[..., x0] + (bottom[..., x1] - bottom[..., x0]) * fx
    return top + (bottom - top) * fy.view(1, 1, oh, 1)


def approx_sigmoid(x):
    """1 / (1 + e^-x) with e^|x| approximated by 1 + |x| + 0.555x^2 + 0.143x^4."""
    square = x * x
    exp = (square * 0.14300000667572021 + 0.5550000071525574) * square + x.abs() + 1.0
    return 1.0 / (1.0 + torch.where(x <= 0, exp, 1.0 / exp))


class ConvAct(nn.Module):
    """Conv (pointwise, depthwise or full) + bias + optional BatchNorm + optional ReLU6/ReLU, SAME padding.

    BatchNorm is only attached for training (see :func:`add_batchnorm`) and folded into the conv for
    inference (see :func:`fold_batchnorm`).
    """

    def __init__(self, cin, cout, kernel=1, stride=1, depthwise=False, act="relu6"):
        super().__init__()
        if depthwise and cin != cout:
            raise ValueError("depthwise conv requires cin == cout")
        self.kernel, self.stride, self.act = kernel, stride, act
        self.conv = nn.Conv2d(cin, cout, kernel, stride, 0, groups=cin if depthwise else 1, bias=True)
        self.bn = None

    def forward(self, x):
        x = self.conv(same_pad(x, self.kernel, self.stride))
        if self.bn is not None:
            x = self.bn(x)
        if self.act == "relu6":
            return x.clamp(0.0, 6.0)
        if self.act == "relu":
            return F.relu(x)
        return x


def dw(channels, stride=1, act="relu6"):
    return ConvAct(channels, channels, 3, stride, depthwise=True, act=act)


class InvertedResidual(nn.Module):
    """MobileNetV2 block: 1x1 expand -> 3x3 depthwise -> 1x1 linear projection, plus identity."""

    def __init__(self, channels, hidden):
        super().__init__()
        self.expand = ConvAct(channels, hidden)
        self.depthwise = dw(hidden)
        self.project = ConvAct(hidden, channels, act=None)

    def forward(self, x):
        return x + self.project(self.depthwise(self.expand(x)))


def residuals(channels, *hidden):
    return [InvertedResidual(channels, h) for h in hidden]


class MappingNet(nn.Module):
    """Full frame, BGR in [-1, 1], (N, 3, H, W) -> modulation vector mm_w, (N, 208, 1, 1)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvAct(3, 4), ConvAct(4, 40, 3, 2), dw(40), ConvAct(40, 24))
        self.stage1 = nn.Sequential(ConvAct(24, 120), dw(120, 2), ConvAct(120, 24), *residuals(24, *[144] * 6))
        self.stage2 = nn.Sequential(ConvAct(24, 120), dw(120, 2), ConvAct(120, 40), *residuals(40, *[240] * 8))
        self.head = nn.Sequential(
            ConvAct(40, 240), dw(240, 2), ConvAct(240, 512, act="relu"), ConvAct(512, MM_CHANNELS, act=None)
        )

    def forward(self, bgr):
        x = self.head(self.stage2(self.stage1(self.stem(bgr))))
        return x.mean(dim=(2, 3), keepdim=True)


class SegmentationNet(nn.Module):
    """(bgrm (N, 4, h, w): BGR in [-1, 1] + previous mask in [0, 1], mm_w) -> mask (N, 1, h, w) in [0, 1].

    h and w should be multiples of 16.
    """

    def __init__(self):
        super().__init__()
        # Encoder. Skips are registered where the source graph computes them.
        self.enc1 = nn.Sequential(ConvAct(4, 8), dw(8, 2), ConvAct(8, 16), dw(16), ConvAct(16, 8))  # 1/2
        self.enc2_down = nn.Sequential(dw(8, 2), ConvAct(8, 80))  # 1/4
        self.skip1 = ConvAct(8, 8)
        self.enc2 = nn.Sequential(dw(80), ConvAct(80, 16), *residuals(16, 32, 32, 32, 32))
        self.enc3_down = nn.Sequential(dw(16, 2), ConvAct(16, 112))  # 1/8
        self.skip2 = ConvAct(16, 32)
        self.enc3 = nn.Sequential(ConvAct(112, 24), dw(24), *residuals(24, 72, 96, 96, 96, 96, 96))
        self.enc4_down = nn.Sequential(ConvAct(24, 144), dw(144, 2), ConvAct(144, MM_CHANNELS))  # 1/16
        self.skip3 = ConvAct(24, 32)
        self.enc4 = nn.Sequential(
            dw(MM_CHANNELS),
            ConvAct(MM_CHANNELS, 56),
            *residuals(56, 56, 112, 112, 112),
            ConvAct(56, 80),
            ConvAct(80, 64),
            dw(64),
            *residuals(64, 128, 192, 192, 192),
        )
        # Decoder: nearest x2 -> linear depthwise -> concat skip -> fuse.
        self.up3 = dw(64, act=None)
        self.dec3 = nn.Sequential(ConvAct(96, 24), dw(24), *residuals(24, 48, 48))
        self.up2 = dw(24, act=None)
        self.dec2 = nn.Sequential(ConvAct(56, 24), dw(24), *residuals(24, 24, 24))
        self.up1 = dw(24, act=None)
        self.dec1 = nn.Sequential(ConvAct(32, 8), dw(8), *residuals(8, 8, 8))
        self.out = ConvAct(8, 1, act=None)

    def forward(self, bgrm, mm_w, return_logits=False):
        x = self.enc1(bgrm)
        s1 = self.skip1(x)
        x = self.enc2(self.enc2_down(x))
        s2 = self.skip2(x)
        x = self.enc3(self.enc3_down(x))
        s3 = self.skip3(x)
        x = self.enc4(self.enc4_down(x) * mm_w)
        x = self.dec3(torch.cat([self.up3(resize_nearest_legacy(x, s3.shape[2:])), s3], 1))
        x = self.dec2(torch.cat([self.up2(resize_nearest_legacy(x, s2.shape[2:])), s2], 1))
        x = self.dec1(torch.cat([self.up1(resize_nearest_legacy(x, s1.shape[2:])), s1], 1))
        logits = self.out(resize_bilinear_legacy(x, bgrm.shape[2:]))
        return logits if return_logits else approx_sigmoid(logits)


class LiteMatte(nn.Module):
    """Mapping on the full frame, segmentation on the (ROI) crop."""

    def __init__(self):
        super().__init__()
        self.mapping = MappingNet()
        self.segmentation = SegmentationNet()

    def forward(self, full_bgr, bgrm, return_logits=False):
        return self.segmentation(bgrm, self.mapping(full_bgr), return_logits)


def _output_layers(net: LiteMatte):
    """Layers that produce the network outputs (mm_w and mask logits); these never get BatchNorm."""
    return {net.mapping.head[-1], net.segmentation.out}


def add_batchnorm(net: LiteMatte) -> LiteMatte:
    """Attach BatchNorm after every conv except the output layers (MobileNetV2-style training)."""
    skip = _output_layers(net)
    for m in net.modules():
        if isinstance(m, ConvAct) and m not in skip and m.bn is None:
            m.bn = nn.BatchNorm2d(m.conv.out_channels).to(m.conv.weight.device)
    return net


def has_batchnorm(net: LiteMatte) -> bool:
    return any(isinstance(m, ConvAct) and m.bn is not None for m in net.modules())


@torch.no_grad()
def fold_batchnorm(net: LiteMatte) -> LiteMatte:
    """Fold each BatchNorm into its conv using running statistics. Output is unchanged in eval mode."""
    for m in net.modules():
        if isinstance(m, ConvAct) and m.bn is not None:
            bn = m.bn
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            m.conv.weight.mul_(scale.view(-1, 1, 1, 1))
            m.conv.bias.copy_((m.conv.bias - bn.running_mean) * scale + bn.bias)
            m.bn = None
    return net


def load_pretrained(path=None, map_location="cpu") -> LiteMatte:
    """Load a state dict or a training checkpoint. Defaults to :func:`default_weights`.

    Checkpoints trained with BatchNorm are folded on load, so the result is always the plain inference model.
    """
    path = Path(path) if path else default_weights()
    if not path.is_file():
        raise FileNotFoundError(f"weights not found: {path} (see README, 'Weights')")
    state = torch.load(path, map_location=map_location, weights_only=True)
    net = LiteMatte()
    if state.get("batchnorm", False):
        add_batchnorm(net)
    net.load_state_dict(state.get("model", state))
    return fold_batchnorm(net.eval())
