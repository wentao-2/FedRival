"""Run the fusion stage for one frozen classifier seed."""
import argparse
import json
from pathlib import Path

import torch

from .pipeline import run
from .protocol import DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA)
    parser.add_argument("features", type=Path)
    parser.add_argument("--split", choices=["V", "T"], default="V")
    parser.add_argument("--branch", choices=["C", "CN", "CD", "CND"], default="CND")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save", type=Path, help="Private directory for per-client fitted heads and scales")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    result = run(args.dataset, args.features, args.split, args.branch, args.device, args.save)
    print(json.dumps({"dataset": args.dataset, "split": args.split, "branch": args.branch,
                      "metrics": ["top1_pct", "macro_f1_pct"], "scores": result}, indent=2))


if __name__ == "__main__":
    main()
