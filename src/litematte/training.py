"""Joint training of the mapping and segmentation networks."""

import math
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .data import Collate, MattingDataset, SyntheticDataset, roi_crop, simulate_prior
from .losses import matte_loss
from .models import InvertedResidual, LiteMatte, add_batchnorm, has_batchnorm, load_pretrained
from .pipeline import to_bgr


@dataclass
class TrainConfig:
    data: str | None = None
    backgrounds: str | None = None
    synthetic: bool = False
    init: str = "pretrained"  # "pretrained" | "scratch"
    batchnorm: bool = False  # scratch only: train with BatchNorm, folded into the convs for inference
    weights: str | None = None  # pretrained weights; default: litematte.default_weights()
    resume: str | None = None
    out: str = "runs/train"
    steps: int = 20000
    batch_size: int = 16
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    grad_clip: float = 5.0
    freeze_mapping: bool = False
    roi_prob: float = 0.3
    prior_empty_prob: float = 0.2
    max_side: int = 640
    workers: int = 4
    amp: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_every: int = 1000
    log_every: int = 50
    seed: int = 0

    @classmethod
    def from_yaml(cls, path, **overrides):
        values = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


def init_scratch(net: LiteMatte, batchnorm: bool = True) -> LiteMatte:
    """Initialisation for training from scratch.

    With ``batchnorm`` (recommended), BatchNorm follows every conv during training, as in MobileNetV2, and is
    folded into the convs for inference. Residual branches start at zero via their last BatchNorm scale.
    Without it, residual branches are scaled down so the unnormalised network still trains.
    In both cases convs use Kaiming init and the mm_w modulation starts at identity.
    """
    if batchnorm:
        add_batchnorm(net)
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(m.bias)
    modulation = net.mapping.head[-1].conv
    nn.init.normal_(modulation.weight, std=1e-3)
    nn.init.ones_(modulation.bias)
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, InvertedResidual):
                if batchnorm:
                    nn.init.zeros_(m.project.bn.weight)
                else:
                    m.project.conv.weight.mul_(0.1)
    return net


def forward_batch(net, rgb, alpha, rng, roi_prob, prior_empty_prob):
    """One training-style forward pass. Returns (prediction, target)."""
    bgr = to_bgr(rgb)
    prior = simulate_prior(alpha, prior_empty_prob)
    rows, cols = roi_crop(*bgr.shape[2:], rng) if rng.random() < roi_prob else (slice(None), slice(None))
    mm_w = net.mapping(bgr)
    pred = net.segmentation(torch.cat([bgr, prior], 1)[:, :, rows, cols], mm_w)
    return pred, alpha[:, :, rows, cols]


def build_model(cfg: TrainConfig, device):
    """Returns (net, checkpoint or None).

    BatchNorm is used only when training from scratch. Fine-tuning keeps the pretrained network with its
    normalisation folded into the convs, i.e. frozen BatchNorm, as is standard for fine-tuning.
    """
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        net = LiteMatte()
        if ckpt.get("batchnorm", False):
            add_batchnorm(net)
        net.load_state_dict(ckpt["model"])
        return net.to(device), ckpt
    if cfg.init == "scratch":
        return init_scratch(LiteMatte(), cfg.batchnorm).to(device), None
    if cfg.init == "pretrained":
        if cfg.batchnorm:
            raise ValueError("batchnorm requires init: scratch (fine-tuning uses the folded, frozen normalisation)")
        return load_pretrained(cfg.weights).to(device), None
    raise ValueError(f"init must be 'pretrained' or 'scratch', got {cfg.init!r}")


def train(cfg: TrainConfig):
    if not cfg.data and not cfg.synthetic:
        raise ValueError("set data or synthetic")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = torch.device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))

    dataset = SyntheticDataset() if cfg.synthetic else MattingDataset(cfg.data, cfg.backgrounds, cfg.max_side)
    loader = DataLoader(
        dataset,
        cfg.batch_size,
        shuffle=True,
        drop_last=len(dataset) >= cfg.batch_size,
        num_workers=cfg.workers,
        collate_fn=Collate(cfg.seed),
        persistent_workers=cfg.workers > 0,
    )

    net, ckpt = build_model(cfg, device)
    step = ckpt["step"] if ckpt else 0
    net.train()
    if cfg.freeze_mapping:
        net.mapping.requires_grad_(False)
        net.mapping.eval()  # keep BatchNorm statistics of the frozen part fixed
    params = [p for p in net.parameters() if p.requires_grad]
    groups = [  # no weight decay on biases and BatchNorm parameters
        {"params": [p for p in params if p.ndim > 1], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / cfg.warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps)),
    )
    if ckpt:
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])

    def save(name):
        state = {
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "step": step,
            "batchnorm": has_batchnorm(net),
            "config": asdict(cfg),
        }
        torch.save(state, out / name)

    use_amp = cfg.amp and device.type == "cuda"
    while step < cfg.steps:
        for rgb, alpha in loader:
            rgb, alpha = rgb.to(device, non_blocking=True), alpha.to(device, non_blocking=True)
            with torch.autocast(device.type, torch.bfloat16, enabled=use_amp):
                pred, target = forward_batch(net, rgb, alpha, rng, cfg.roi_prob, cfg.prior_empty_prob)
            loss, parts = matte_loss(pred.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            if step % cfg.log_every == 0 or step == 1 or step == cfg.steps:
                metrics = " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                print(
                    f"step {step} loss {loss.item():.4f} {metrics} "
                    f"lr {sched.get_last_lr()[0]:.2e} grid {tuple(pred.shape[2:])}",
                    flush=True,
                )
            if step % cfg.save_every == 0:
                save(f"step{step:07d}.pt")
                save("last.pt")
            if step >= cfg.steps:
                break
    save("last.pt")
    print(f"saved {out / 'last.pt'}")
    return out / "last.pt"
