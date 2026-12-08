import torch.nn.functional as F


def matte_loss(pred, target):
    """BCE + L1 + gradient L1. Returns (total, dict of components)."""
    bce = F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), target)
    l1 = (pred - target).abs().mean()
    dy = lambda t: t[:, :, 1:] - t[:, :, :-1]
    dx = lambda t: t[..., 1:] - t[..., :-1]
    grad = (dy(pred) - dy(target)).abs().mean() + (dx(pred) - dx(target)).abs().mean()
    return bce + l1 + grad, {"bce": bce.item(), "l1": l1.item(), "grad": grad.item()}
