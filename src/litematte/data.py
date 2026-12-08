"""Datasets and batch construction for training."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

GRIDS = [(176, 96), (144, 112), (256, 144), (208, 160)]  # (width, height)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(directory):
    return sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in IMAGE_EXTS)


class MattingDataset(Dataset):
    """``root/images/<stem>.*`` with ``root/alphas/<stem>.png`` (0-255 alpha).

    With ``backgrounds``, each image is treated as foreground and composited onto a random background.
    """

    def __init__(self, root, backgrounds=None, max_side=640):
        root = Path(root)
        alphas = {p.stem: p for p in list_images(root / "alphas")}
        self.items = [(p, alphas[p.stem]) for p in list_images(root / "images") if p.stem in alphas]
        if not self.items:
            raise ValueError(f"no image/alpha pairs under {root}/images and {root}/alphas")
        self.backgrounds = list_images(backgrounds) if backgrounds else []
        self.max_side = max_side

    def __len__(self):
        return len(self.items)

    def _load(self, path, mode):
        img = Image.open(path).convert(mode)
        img.thumbnail((self.max_side, self.max_side))
        return img

    def __getitem__(self, i):
        image_path, alpha_path = self.items[i]
        image = self._load(image_path, "RGB")
        alpha = Image.open(alpha_path).convert("L").resize(image.size, Image.BILINEAR)
        rgb = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1)
        a = torch.from_numpy(np.asarray(alpha, dtype=np.float32) / 255)[None]
        if self.backgrounds:
            bg = self._load(random.choice(self.backgrounds), "RGB").resize(image.size, Image.BILINEAR)
            bg = torch.from_numpy(np.asarray(bg, dtype=np.float32)).permute(2, 0, 1)
            rgb = rgb * a + bg * (1 - a)
        return rgb, a


class SyntheticDataset(Dataset):
    """Random ellipses on noisy backgrounds, for smoke tests."""

    def __init__(self, length=64, size=(180, 320)):
        self.length, self.size = length, size

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        h, w = self.size
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        cx, cy, rx, ry = torch.rand(4, generator=g) * torch.tensor([w, h, w / 4, h / 2]) + torch.tensor(
            [0, h / 3, w / 8, h / 4]
        )
        a = ((((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) < 1).float()[None]
        bg = torch.rand(3, 1, 1, generator=g) * 255 + torch.randn(3, h, w, generator=g) * 20
        fg = torch.rand(3, 1, 1, generator=g) * 255 + torch.randn(3, h, w, generator=g) * 20
        return (fg * a + bg * (1 - a)).clamp(0, 255), a


def crop_resize(x, width, height, rng):
    """Random crop to the grid aspect ratio (scale 0.6-1), then area-resize to the grid."""
    _, h, w = x.shape
    target = width / height
    ch, cw = (h, round(h * target)) if w / h > target else (round(w / target), w)
    s = rng.uniform(0.6, 1.0)
    ch, cw = max(8, round(ch * s)), max(8, round(cw * s))
    y0, x0 = rng.randint(0, h - ch), rng.randint(0, w - cw)
    return F.interpolate(x[None, :, y0 : y0 + ch, x0 : x0 + cw], size=(height, width), mode="area")[0]


class Collate:
    """Picks one model grid per batch; random crop, flip and colour jitter per sample."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def __call__(self, batch):
        width, height = self.rng.choice(GRIDS)
        rgbs, alphas = [], []
        for rgb, a in batch:
            state = self.rng.getstate()
            rgb = crop_resize(rgb, width, height, self.rng)
            self.rng.setstate(state)
            a = crop_resize(a, width, height, self.rng)
            if self.rng.random() < 0.5:
                rgb, a = rgb.flip(-1), a.flip(-1)
            gain = torch.empty(3, 1, 1).uniform_(0.75, 1.25)
            rgb = ((rgb - 128) * self.rng.uniform(0.7, 1.3) + 128 + self.rng.uniform(-25, 25)) * gain
            rgbs.append(rgb.clamp(0, 255))
            alphas.append(a.clamp(0, 1))
        return torch.stack(rgbs), torch.stack(alphas)


def simulate_prior(alpha, p_empty=0.2):
    """Simulate the previous frame's mask from the ground truth: motion, shape and blur errors, u8 steps."""
    n, _, h, w = alpha.shape
    theta = torch.zeros(n, 2, 3, device=alpha.device)
    scale = 1 + (torch.rand(n, device=alpha.device) - 0.5) * 0.15
    theta[:, 0, 0] = theta[:, 1, 1] = scale
    theta[:, :, 2] = (torch.rand(n, 2, device=alpha.device) - 0.5) * 0.12
    grid = F.affine_grid(theta, alpha.shape, align_corners=False)
    prior = F.grid_sample(alpha, grid, padding_mode="border", align_corners=False)
    k = random.choice([1, 3, 5])
    if k > 1:
        prior = F.max_pool2d(prior, k, 1, k // 2) if random.random() < 0.5 else -F.max_pool2d(-prior, k, 1, k // 2)
    prior = F.avg_pool2d(prior, 3, 1, 1, count_include_pad=False)
    prior = (prior + torch.randn_like(prior) * 0.03).clamp(0, 1)
    prior = torch.floor(prior * 255) / 255
    keep = (torch.rand(n, 1, 1, 1, device=alpha.device) >= p_empty).float()
    return prior * keep


def roi_crop(h, w, rng):
    """Random 16-aligned crop (min 32) of an h x w grid, as produced by SmartROI."""
    ch = rng.randrange(max(32, h // 2) // 16, h // 16 + 1) * 16
    cw = rng.randrange(max(32, w // 2) // 16, w // 16 + 1) * 16
    y = min(rng.randrange(0, h - ch + 1, 16) if h > ch else 0, h - ch)
    x = min(rng.randrange(0, w - cw + 1, 16) if w > cw else 0, w - cw)
    return slice(y, y + ch), slice(x, x + cw)
