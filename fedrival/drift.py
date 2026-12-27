"""Offline class–domain diagnostic from training folds only. No validation or test labels."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from .evidence import build_bank, interaction
from .pipeline import read
from .protocol import load_split, DATA


def cells(parts, meta, path, device):
    rows = parts["A1"] + parts["A2"]
    k = len(meta["classes"])
    b = np.zeros((2, len(meta["domains"]), k))
    counts = np.zeros_like(b)
    for i, tag in enumerate(("A1", "A2")):
        x, _ = read(path / (tag + ".npz"), rows, meta["classes"])
        for d, domain in enumerate(meta["domains"]):
            ix = [j for j, row in enumerate(rows) if row.part == tag and row.domain == domain]
            bank = build_bank(x[ix], [rows[j].label for j in ix], [rows[j].group for j in ix], k, device)
            labels = bank.labels[bank.eligible]
            counts[i, d] = np.bincount(labels, minlength=k)
            margins = np.bincount(labels, weights=bank.margins[bank.eligible], minlength=k)
            b[i, d] = margins / np.maximum(counts[i, d], 1)
    return b, counts


def residuals(estimates):
    b, counts = map(np.stack, zip(*estimates))
    # Across every seed, training fold and domain, require four supported references.
    keep = counts.min(axis=(0, 1, 2)) >= 4
    if keep.sum() < 2:
        raise ValueError("Fewer than two supported categories")
    avg = b.mean(0)[:, :, keep]
    return np.flatnonzero(keep), np.stack([interaction(fold) for fold in avg])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA)
    parser.add_argument("features", nargs="+", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    args = parser.parse_args()
    parts = load_split(args.dataset)
    meta = DATA[args.dataset]
    ids, h = residuals([cells(parts, meta, p, args.device) for p in args.features])
    out = csv.writer(sys.stdout)
    out.writerow(["domain", "category", "fold1", "fold2", "reference_residual"])
    for i, d in enumerate(meta["domains"]):
        for j, c in enumerate(ids):
            out.writerow([d, meta["classes"][c], *h[:, i, j], h[:, i, j].mean()])


if __name__ == "__main__":
    main()
