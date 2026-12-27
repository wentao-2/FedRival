"""Per-client retrieval. No query labels or cross-client statistics enter this module."""
from dataclasses import dataclass

import numpy as np
import torch


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def interaction(values):
    """Double centering for a complete domain x class grid (offline analysis only)."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim < 2 or not np.isfinite(a).all():
        raise ValueError("Expected a complete finite grid of supported classes")
    return a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean((0, 1))


@dataclass
class Bank:
    vectors: np.ndarray
    prototypes: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    counts: np.ndarray
    margins: np.ndarray
    rivals: np.ndarray
    eligible: np.ndarray


def rival_support(vectors, labels, groups, classes, device):
    """For each reference, compare same-class top-3 with the strongest other class."""
    v = torch.as_tensor(vectors, device=device)
    gids = torch.as_tensor(groups, device=device)
    lab = torch.as_tensor(labels, device=device)
    means = torch.full((len(v), classes), -torch.inf, device=device)
    for c in range(classes):
        indices = np.flatnonzero(labels == c)
        if not len(indices):
            continue
        refs = v[indices]
        ids = gids[indices]
        for start in range(0, len(v), 2048):
            rows = slice(start, start + 2048)
            sim = v[rows] @ refs.T
            sim.masked_fill_(gids[rows, None] == ids[None], -torch.inf)
            best = sim.topk(min(3, len(indices)), dim=1).values
            valid = best.isfinite()
            count = valid.sum(1)
            avg = best.masked_fill(~valid, 0).sum(1) / count.clamp_min(1)
            means[rows, c] = torch.where(count > 0, avg, -torch.inf)
    idx = torch.arange(len(v), device=device)
    same = means[idx, lab]
    means[idx, lab] = -torch.inf
    rival = means.amax(1)
    ok = same.isfinite() & rival.isfinite()
    return tuple(t.cpu().numpy() for t in (
        (same - rival).masked_fill(~ok, 0), rival.masked_fill(~ok, 0), ok))


def build_bank(vectors, labels, groups, classes, device="cpu"):
    """Within one domain, average raw unit embeddings by (label, connected group)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if (not len(vectors) or vectors.ndim != 2 or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.003)):
        raise ValueError("A bank needs finite unit image embeddings")
    keys = {}
    order = [keys.setdefault((int(y), int(g)), len(keys))
             for y, g in zip(labels, groups, strict=True)]
    labs, ids = np.asarray(list(keys), dtype=np.int64).T
    if len(order) != len(vectors) or labs.min() < 0 or labs.max() >= classes:
        raise ValueError("Bad reference labels or row count")
    sums = np.zeros((len(keys), vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, order, vectors)
    raw = sums / np.bincount(order)[:, None]
    refs = unit(raw).astype(np.float32)
    total = np.zeros((classes, vectors.shape[1]), dtype=np.float64)
    np.add.at(total, labs, raw)
    counts = np.bincount(labs, minlength=classes)
    proto = unit((total / np.maximum(counts[:, None], 1)).astype(np.float32))
    return Bank(refs, proto, labs, ids, counts, *rival_support(refs, labs, ids, classes, device))


def retrieve(query, logits, bank, device="cpu"):
    """Return candidate features [n, 5, 20] and the associated class indices."""
    q, raw = (np.asarray(a, dtype=np.float32) for a in (query, logits))
    if (raw.ndim != 2 or raw.shape[1] < 5 or raw.shape[1] != len(bank.counts)
            or q.shape != (len(raw), bank.vectors.shape[1]) or not np.isfinite(raw).all()
            or not np.allclose(np.linalg.norm(q, axis=1), 1, atol=0.003)):
        raise ValueError("Check query dimensions, unit norms and class logits")
    c = np.argsort(-raw, axis=1, kind="stable")[:, :5]
    spread = raw.std(1, keepdims=True)
    z = (raw - raw.mean(1, keepdims=True)) / np.maximum(spread, 1e-6)
    top = np.take_along_axis(z, c, axis=1)
    prob = np.exp(3 * (z - z.max(1, keepdims=True)))
    prob /= prob.sum(1, keepdims=True)
    f = np.zeros((*c.shape, 20), np.float32)
    f[:, :, 0] = top
    f[:, :, 1] = top - top[:, :1]
    f[:, :, 2] = np.arange(5) / 4
    f[:, :, 3] = top[:, :1] - top[:, 1:2]
    f[:, :, 4] = spread
    f[:, :, 5] = np.take_along_axis(prob, c, 1)

    # Retrieve first. Eligibility restricts the D features only, never the N features.
    sim = np.zeros((*c.shape, 3), np.float32)
    indices = np.full(sim.shape, -1, dtype=np.int64)
    x = torch.as_tensor(q, device=device)
    for label in range(len(bank.counts)):
        ids = np.flatnonzero(bank.labels == label)
        rows, cols = np.nonzero(c == label)
        if not len(ids) or not len(rows):
            continue
        refs = torch.as_tensor(bank.vectors[ids], device=device)
        k = min(3, len(ids))
        for start in range(0, len(rows), 1024):
            i, j = rows[start:start+1024], cols[start:start+1024]
            values, ix = torch.topk(x[i] @ refs.T, k, dim=1, sorted=True)
            sim[i, j, :k] = values.cpu().numpy()
            indices[i, j, :k] = ids[ix.cpu().numpy()]
    n = bank.counts[c]
    available = (n > 0) & (n[:, :1] > 0)
    f[:, :, 6] = np.einsum("nd,nkd->nk", q, bank.prototypes[c])
    f[:, :, 8] = sim[:, :, 0]
    f[:, :, 9] = sim.sum(2) / np.clip(n, 1, 3)
    f[:, :, 11] = np.log1p(n)
    for j in (6, 9):
        f[:, :, j+1] = (f[:, :, j] - f[:, :1, j]) * available

    # Coordinates 12:16 remain zero for the fixed-width scoring head.
    ok = (indices >= 0) & bank.eligible[indices]
    den = np.maximum(1, ok.sum(2))
    margins = (bank.margins[indices] * ok).sum(2) / den
    excess = ((sim * ok).sum(2) - (bank.rivals[indices] * ok).sum(2).astype(float)) / den
    both = ok.any(2) & ok[:, :1].any(2)
    f[:, :, 16] = margins
    f[:, :, 17] = (margins - margins[:, :1]) * both
    f[:, :, 18] = excess
    f[:, :, 19] = (excess - excess[:, :1]) * both
    return f, c
