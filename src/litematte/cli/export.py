"""Export weights or a training checkpoint to the web runtime (TF.js graph models).

Examples:
  python -m litematte.cli.export
  python -m litematte.cli.export --weights runs/finetune/last.pt --out web/model
"""

import argparse

from litematte import load_pretrained
from litematte.export import export_web


def main(weights, out):
    path = export_web(load_pretrained(weights), out)
    print(f"exported {path / 'mapping'} and {path / 'segmentation'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", help="weights or training checkpoint (default: model/litematte.pt)")
    parser.add_argument("--out", default="web/model", help="output directory")
    args = parser.parse_args()
    main(weights=args.weights, out=args.out)
