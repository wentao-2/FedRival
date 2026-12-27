"""Parameter-only federated training of the bounded scoring head."""
import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

WIDTH = 705


def head(seed, device="cpu"):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(20, 32), nn.GELU(), nn.Linear(32, 1)).to(device)
    nn.init.zeros_(model[2].weight)
    nn.init.zeros_(model[2].bias)
    return model


def score(model, x, gap):
    delta = 3 * model(x).squeeze(-1).tanh()
    adjustment = delta - delta[:, :1]
    return 3 * gap + adjustment, adjustment


def select(features, branch):
    if branch not in ("C", "CN", "CD", "CND"):
        raise ValueError("Choose C, CN, CD or CND")
    x = features.copy()
    if "N" not in branch:
        x[:, :, 6:12] = 0
    if "D" not in branch:
        x[:, :, 16:] = 0
    return x


@dataclass
class Model:
    weights: dict
    mean: np.ndarray
    scale: np.ndarray
    branch: str = "CND"

    def predict(self, features):
        """FP32 CPU calculation for all queries, including shortlist misses."""
        from scipy.special import erf
        x = select(features, self.branch)
        w = self.weights
        z = (x - self.mean) / self.scale
        h = z @ w["w1"].T + w["b1"]
        h = .5 * h * (1. + erf(h / np.float32(np.sqrt(2.))))
        delta = 3 * np.tanh((h @ w["w2"].T + w["b2"]).squeeze(-1))
        return 3 * x[:, :, 1] + delta - delta[:, :1]

    def save(self, path):
        np.savez(path, **self.weights, mean=self.mean, scale=self.scale, branch=self.branch)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls({k: a[k] for k in ("w1", "b1", "w2", "b2")},
                       a["mean"], a["scale"], str(a["branch"]))


class Client:
    def __init__(self, index, rows, branch, seed, template, device):
        features, candidates, labels = rows
        x = select(features, branch)
        # Fit statistics before applying the shortlist mask. Keep them client-side.
        self.mean = x.mean((0, 1), dtype=np.float64).astype(np.float32)
        self.scale = np.maximum(.01, x.std((0, 1), dtype=np.float64).astype(np.float32))
        target = candidates == labels[:, None]
        keep = target.any(1)
        if not keep.any():
            raise ValueError("This client has no trainable out-of-fold rows")
        self.gap = torch.as_tensor(x[keep, :, 1], device=device)
        self.x = torch.as_tensor(((x - self.mean) / self.scale)[keep], device=device)
        self.y = torch.as_tensor(target[keep].argmax(1), device=device)
        self.model = copy.deepcopy(template)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.002, weight_decay=.001)
        self.rng = torch.Generator(device=device).manual_seed(1000 + seed + 10000 * index)

    @torch.no_grad()
    def receive(self, message):
        # Copy in place so that AdamW moments survive every broadcast.
        offset = 0
        for parameter in self.model.parameters():
            size = parameter.numel()
            parameter.copy_(message[offset:offset + size].view_as(parameter))
            offset += size

    def update(self):
        order = torch.randperm(len(self.y), generator=self.rng, device=self.y.device)
        for i in order.split(1024):
            self.opt.zero_grad(set_to_none=True)
            scores, change = score(self.model, self.x[i], self.gap[i])
            loss = nn.functional.cross_entropy(scores, self.y[i]) + .02 * change.square().mean()
            loss.backward()
            self.opt.step()
        return parameters_to_vector(self.model.parameters()).detach().clone()

    def export(self, branch):
        weights = {k: p.detach().cpu().numpy().copy()
                   for k, p in zip(("w1", "b1", "w2", "b2"), self.model.parameters(), strict=True)}
        return Model(weights, self.mean, self.scale, branch)


def aggregate(messages):
    """The server sees one detached FP32 weight vector per participating client."""
    if not messages or any(v.shape != (WIDTH,) or v.requires_grad or v.dtype != torch.float32
                           or not v.is_contiguous() or v.untyped_storage().nbytes() != 4 * WIDTH
                           for v in messages):
        raise ValueError("Unexpected message format")
    result = torch.stack(messages).mean(0)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite update")
    return result


def fit(clients, seed, device="cpu", branch="CND", rounds=24):
    """Simulate synchronized domains. The returned per-client models stay local."""
    template = head(seed, device)
    nodes = [Client(i, rows, branch, seed, template, device) for i, rows in enumerate(clients)]
    for _ in range(rounds):
        shared = aggregate([node.update() for node in nodes])
        for node in nodes:
            node.receive(shared)
    return [node.export(branch) for node in nodes]
