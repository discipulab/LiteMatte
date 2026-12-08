"""Train LiteMatte.

Examples:
  python -m litematte.cli.train --config configs/finetune.yaml --data DATA --out runs/finetune
  python -m litematte.cli.train --config configs/scratch.yaml --data DATA --out runs/scratch
  python -m litematte.cli.train --config configs/finetune.yaml --data DATA --resume runs/finetune/last.pt --steps 40000
  python -m litematte.cli.train --config configs/finetune.yaml --synthetic --steps 3 --batch-size 2 --workers 0
"""

import argparse

from litematte.training import TrainConfig, train


def main(config, data, backgrounds, synthetic, weights, resume, out, steps, batch_size, lr, workers, device, amp):
    """Train from a YAML config; any argument that is not None overrides the config value."""
    cfg = TrainConfig.from_yaml(
        config,
        data=data,
        backgrounds=backgrounds,
        synthetic=synthetic,
        weights=weights,
        resume=resume,
        out=out,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        workers=workers,
        device=device,
        amp=amp,
    )
    return train(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config, see configs/")
    parser.add_argument("--data", help="dataset root with images/ and alphas/")
    parser.add_argument("--backgrounds", help="background images to composite foregrounds onto")
    parser.add_argument("--synthetic", action="store_true", default=None, help="random-shape data (smoke test)")
    parser.add_argument("--weights", help="pretrained weights for init: pretrained")
    parser.add_argument("--resume", help="checkpoint to resume from")
    parser.add_argument("--out")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--amp", action="store_true", default=None, help="bf16 autocast on CUDA")
    args = parser.parse_args()
    main(
        config=args.config,
        data=args.data,
        backgrounds=args.backgrounds,
        synthetic=args.synthetic,
        weights=args.weights,
        resume=args.resume,
        out=args.out,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        workers=args.workers,
        device=args.device,
        amp=args.amp,
    )
