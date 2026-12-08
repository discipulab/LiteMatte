"""Stateful per-frame segmentation: grid sampling, SmartROI, mask feedback and temporal smoothing."""

import math

import numpy as np
import torch
import torch.nn.functional as F

MAPPING_REFRESH = 150


def grid_size(frame_width, frame_height, scale=1):
    """Model grid (width, height) for a frame, e.g. 1280x720 -> (176, 96), 640x480 -> (144, 112)."""
    height = math.floor(math.sqrt(math.trunc(scale * 176 * 96) * frame_height / frame_width) + 0.5)
    height = max(32, height + 8 - (height + 8) % 16)
    width = 8 + math.trunc(frame_width * height / frame_height)
    return max(32, width - width % 16), height


def to_bgr(rgb):
    """RGB in [0, 255], (N, 3, H, W) float -> model input BGR in [-1, 1]."""
    return (rgb / 128.0 - 1.0).flip(1)


def _sample_points(frame_size, grid):
    # floor((cell + (i + 0.5) / 3) * frame_size / grid), in float32.
    offsets = (np.arange(3, dtype=np.float32) + np.float32(0.5)) / np.float32(3)
    pts = (np.arange(grid, dtype=np.float32)[:, None] + offsets[None]).reshape(-1)
    idx = np.floor(pts * (np.float32(frame_size) / np.float32(grid))).astype(np.int64)
    return np.clip(idx, 0, frame_size - 1)


_POINTS = {}


def sample_grid(rgb_uint8, width, height):
    """Downsample a frame to the model grid.

    Nine stratified samples per cell, each converted to integer BT.601 YUV with 2x2-averaged chroma,
    averaged, then converted back to float RGB. (H, W, 3) uint8 -> (height, width, 3) float32.
    """
    fh, fw = rgb_uint8.shape[:2]
    key = (fw, fh, width, height)
    if key not in _POINTS:
        _POINTS[key] = _sample_points(fh, height), _sample_points(fw, width)
    ys, xs = _POINTS[key]
    frame = rgb_uint8.astype(np.int32)
    px = frame[ys][:, xs]
    y = (px @ np.array([66, 129, 25], np.int32) + 128) // 256 + 16
    cy, cx = ys // 2 * 2, xs // 2 * 2
    cy1, cx1 = np.minimum(cy + 1, fh - 1), np.minimum(cx + 1, fw - 1)
    chroma = frame[cy][:, cx] + frame[cy][:, cx1] + frame[cy1][:, cx] + frame[cy1][:, cx1]
    u = (chroma @ np.array([-38, -74, 112], np.int32) + 512) // 1024 + 128
    v = (chroma @ np.array([112, -94, -18], np.int32) + 512) // 1024 + 128
    yuv = np.stack([y, u, v], -1).reshape(height, 3, width, 3, 3).sum((1, 3)).astype(np.float32) / np.float32(9)
    luma = yuv[..., 0] * np.float32(1.1636) - np.float32(18.6176)
    u, v = yuv[..., 1] - np.float32(128), yuv[..., 2] - np.float32(128)
    return np.stack(
        [
            luma - np.float32(0.0027) * u + np.float32(1.5991) * v,
            luma - np.float32(0.3913) * u - np.float32(0.8185) * v,
            luma + np.float32(2.0263) * u + np.float32(0.0018) * v,
        ],
        -1,
    )


def align_roi(rect, grid_width, grid_height, frame_width, frame_height):
    """Frame-pixel rect -> 16-aligned grid ROI (min 32), clamped to the grid."""

    def axis(start, size, grid, frame):
        end = max(0, min(grid, math.floor((15 + math.floor((start + size) * grid / frame)) / 16) * 16))
        low = max(0, min(grid - 1, math.floor(math.floor(grid * start / frame) / 16) * 16))
        length = max(min(end - low, grid), 32)
        return (grid - length if low + length > grid else low), length

    x, w = axis(rect[0], rect[2], grid_width, frame_width)
    y, h = axis(rect[1], rect[3], grid_height, frame_height)
    return x, y, w, h


def measure_mask(mask, grid_width, grid_height, frame_width, frame_height):
    """Foreground cell count (> 32) scaled to frame pixels, and its one-cell-expanded bbox in frame pixels."""
    ys, xs = np.nonzero(mask.reshape(grid_height, grid_width) > 32)
    if not len(xs):
        return 0, None
    left, top = max(0, int(xs.min()) - 1), max(0, int(ys.min()) - 1)
    right, bottom = min(grid_width, int(xs.max()) + 2), min(grid_height, int(ys.max()) + 2)
    sx, sy = frame_width / grid_width, frame_height / grid_height
    count = math.trunc(len(xs) * frame_width * frame_height / (grid_width * grid_height))
    bbox = (
        math.floor(left * sx),
        math.floor(top * sy),
        math.trunc((right - left) * sx),
        math.trunc((bottom - top) * sy),
    )
    return count, bbox


class SmartRoi:
    """Region-of-interest tracker with resolution switching.

    States: 0 full frame, 1 full frame hi-res, 2 track, 3 track hi-res,
    4/5 one-frame trials of the other resolution, 6 reuse the previous mask once.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.state, self.bbox, self.count, self.in_state, self.countdown = 0, None, 0, 0, 150
        self.ring, self.last_union, self.dims = [], None, None

    def plan(self, frame_width, frame_height):
        """Returns dict(scale, rect (frame px, or None for the full frame), skip, rerun)."""
        if self.dims != (frame_width, frame_height):
            self.reset()
            self.dims = (frame_width, frame_height)
        scale = 2 if self.state in (1, 3, 5) else 1
        if self.state == 6:
            return dict(scale=scale, skip=True)
        if self.state not in (2, 3) or not self.bbox or self.bbox[2] <= 0 or self.bbox[3] <= 0:
            self.countdown = 150
            self.ring, self.last_union = [], None
            return dict(scale=scale, rect=None)
        bx, by, bw, bh = self.bbox
        self.countdown -= 1
        if self.countdown + 1 <= 1 and 0.75 * frame_width * frame_height > bw * bh:
            self.countdown = 150
            return dict(scale=scale, rect=None, rerun=True)
        margin = math.floor((bw + bh) / 20) + 1
        x0, y0 = max(0, bx - margin), max(0, by - margin)
        rect = (x0, y0, min(margin + bx - x0 + bw, frame_width - x0), min(margin + by - y0 + bh, frame_height - y0))

        def push(r):
            self.ring.append(r)
            if len(self.ring) > 50:
                self.ring.pop(0)

        push(rect)
        left, top = min(r[0] for r in self.ring), min(r[1] for r in self.ring)
        right, bottom = max(r[0] + r[2] for r in self.ring), max(r[1] + r[3] for r in self.ring)
        union = (left, top, right - left, bottom - top)
        if union != self.last_union:
            push(union)
            self.last_union = union
        return dict(scale=scale, rect=(left, top, right - left, frame_height - top))

    def update(self, count, bbox, frame_width, frame_height, rerun=False, skipped=False):
        """Commit a pass's foreground count and bbox. Returns True when the frame must be re-run."""
        area, c, previous = frame_width * frame_height, count, self.count
        lost, grew = math.trunc(area * 0.001), c > previous * 1.05
        s = self.state
        if s == 0:
            self.state = 1 if c <= lost else 2
        elif s == 1:
            self.state = 3 if c > lost else 6
        elif s == 2:
            if c < math.trunc(area * 0.15) and self.in_state >= 151:
                self.in_state, self.state = 0, 5
            elif c <= lost:
                self.state = 0
        elif s == 3:
            if (c > math.trunc(area * 0.25) or c <= lost) and self.in_state >= 151:
                self.in_state, self.state = 0, 4
            elif c <= lost:
                self.state = 1
        elif s == 4:
            rerun = True
            self.state = 2 if grew or c > math.trunc(area * 0.35) else 1 if c <= lost and previous <= lost else 3
        elif s == 5:
            rerun = True
            self.state = 3 if grew or lost < c < math.trunc(area * 0.05) else 0 if c <= lost and previous <= lost else 2
        elif s == 6:
            self.state = 0
        if not skipped:
            self.count, self.bbox = c, bbox
        self.in_state += 1
        return rerun


class MaskProcessor:
    """Temporal EMA (weighted by binary change) followed by a 3x3 binomial blur of the u8 grid mask."""

    def __init__(self):
        self.temporal = None

    def reset(self):
        self.temporal = None

    def process(self, values, width, height):
        values = np.asarray(values, dtype=np.float32).reshape(height, width)
        if not np.isfinite(values).all():
            raise ValueError("non-finite model mask")
        current = np.trunc(np.clip(values, 0, 1) * np.float32(255)).astype(np.uint32)
        if self.temporal is not None and self.temporal.shape == current.shape:
            changed = int(((current ^ self.temporal) >> 7).sum())
            foreground = int((current >> 7).sum())
            ratio = min(1.0, float(np.float32(changed / (foreground + 1))))
            weight = math.trunc(
                float(np.float32(1 - max(0.0, 1 - ratio / float(np.float32(0.05))) * float(np.float32(0.9)))) * 65536
            )
            current = ((65536 - weight) * self.temporal + weight * current) >> 16
        self.temporal = current
        p = np.pad(current, 1, mode="edge")
        smooth = (
            p[:-2, :-2]
            + 2 * p[:-2, 1:-1]
            + p[:-2, 2:]
            + 2 * p[1:-1, :-2]
            + 4 * p[1:-1, 1:-1]
            + 2 * p[1:-1, 2:]
            + p[2:, :-2]
            + 2 * p[2:, 1:-1]
            + p[2:, 2:]
        ) >> 4
        return smooth.astype(np.uint8)


class FramePipeline:
    """Per-frame video segmentation. Call with consecutive frames; returns the u8 grid mask and grid size."""

    def __init__(self, net, device="cpu"):
        self.net = net.to(device).eval()
        self.device = device
        self.processor = MaskProcessor()
        self.smart_roi = SmartRoi()
        self.reset()

    def reset(self):
        self.processor.reset()
        self.smart_roi.reset()
        self.previous = None  # (grid_width, grid_height, u8 mask, prior tensor)
        self.mm_w = None
        self.passes = 0
        self.last_roi = None

    @property
    def state(self):
        return self.smart_roi.state

    def _pass(self, bgr, roi, gw, gh):
        x, y, w, h = roi
        if self.previous is not None and self.previous[:2] == (gw, gh):
            prior = self.previous[3]
        else:
            prior = torch.zeros(1, 1, gh, gw, device=self.device)
        bgrm = torch.cat([bgr, prior], 1)[:, :, y : y + h, x : x + w]
        out = self.net.segmentation(bgrm, self.mm_w)
        mask = F.pad(out, (x, gw - x - w, y, gh - y - h))
        committed = self.processor.process(mask[0, 0].float().cpu().numpy(), gw, gh)
        prior = torch.from_numpy(committed.astype(np.float32) / np.float32(255)).to(self.device)[None, None]
        self.previous = (gw, gh, committed, prior)
        return committed

    @torch.no_grad()
    def __call__(self, rgb_uint8):
        """rgb_uint8: (H, W, 3) frame. Returns (mask u8 (gh, gw), (gw, gh))."""
        fh, fw = rgb_uint8.shape[:2]
        inputs = {}

        def bgr_at(w, h):
            if (w, h) not in inputs:
                rgb = torch.from_numpy(sample_grid(rgb_uint8, w, h)).to(self.device)
                inputs[(w, h)] = to_bgr(rgb.permute(2, 0, 1)[None])
            return inputs[(w, h)]

        rerun = True
        while rerun:
            plan = self.smart_roi.plan(fw, fh)
            if self.passes % MAPPING_REFRESH == 0:
                self.mm_w = self.net.mapping(bgr_at(*grid_size(fw, fh)))
            self.passes += 1
            if plan.get("skip"):
                rerun = self.smart_roi.update(0, None, fw, fh, skipped=True)
                continue
            gw, gh = grid_size(fw, fh, plan["scale"])
            bgr = bgr_at(gw, gh)
            self.last_roi = align_roi(plan["rect"], gw, gh, fw, fh) if plan["rect"] else (0, 0, gw, gh)
            mask = self._pass(bgr, self.last_roi, gw, gh)
            rerun = self.smart_roi.update(*measure_mask(mask, gw, gh, fw, fh), fw, fh, plan.get("rerun", False))
        gw, gh, mask, _ = self.previous
        return mask, (gw, gh)
