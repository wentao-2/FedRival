"""Train a paired backbone and export FedRival inputs using an external pFedMMA checkout.

Run one seed in a fresh process. This driver handles the paper's grouped protocol,
checkpoint selection and the interface to the fusion stage.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as tv
from torchvision.transforms import InterpolationMode
from yacs.config import CfgNode

from .protocol import DATA, ROOT, load_split

WEIGHT_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"


def upstream(args, classes):
    """Use the authors' model, tokenizer and CLIP implementation without vendoring."""
    repo = args.pfedmma.resolve()
    deps = (args.dassl_root or repo).resolve()
    sys.path[:0] = [str(deps), str(deps / "utils"), str(repo)]
    # The CLIP fork must come from pFedMMA, even with a separate Dassl dependency.
    spec = importlib.util.spec_from_file_location("clip", repo / "clip" / "__init__.py")
    clip = importlib.util.module_from_spec(spec)
    sys.modules["clip"] = clip
    spec.loader.exec_module(clip)
    spec = importlib.util.spec_from_file_location("pfedmma_model", repo / "trainers" / "pFedMMA.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = CfgNode(dict(INPUT=dict(SIZE=[224, 224]), MODEL=dict(BACKBONE=dict(NAME="ViT-B/16")),
                       TRAINER=dict(MMADAPTER=dict(TEXT_CTX_INIT="a photo of a", ADAPTER_START=5,
                                                   ADAPTER_END=12, ADAPTER_DIM=32,
                                                   ADAPTER_SCALE=.001, PREC="amp"))))
    if args.weights:
        with args.weights.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != WEIGHT_SHA:
            raise ValueError("Expected OpenAI CLIP ViT-B/16")
        module.clip._download = lambda url: str(args.weights)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = module.CustomCLIP(cfg, classes, module.load_clip_to_cpu(cfg).float()).to(args.device)
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("adapter_learner."))
    return model


class Images(Dataset):
    def __init__(self, rows, root, train):
        self.rows = rows
        self.root = root
        bicubic = InterpolationMode.BICUBIC
        crop = ([tv.RandomResizedCrop(224, interpolation=bicubic), tv.RandomHorizontalFlip()]
                if train else [tv.Resize(224, interpolation=bicubic), tv.CenterCrop(224)])
        self.tf = tv.Compose([*crop, tv.ToTensor(), tv.Normalize(
            (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row.path) as image:
            x = self.tf(image.convert("RGB"))
        return x, row.label

    def __len__(self):
        return len(self.rows)


def loader(rows, args, train):
    return DataLoader(Images(rows, args.root, train), batch_size=32 if train else 128,
                      num_workers=args.workers, shuffle=train, drop_last=train and len(rows) >= 32)


def snapshot(params):
    return {k: v.detach().cpu().clone() for k, v in params.items()}


@torch.no_grad()
def restore(model, params, state):
    for name, p in params.items():
        p.copy_(state[name])
    model.text_features_for_inference = None


def share(states, sizes):
    """Sample-weighted backbone aggregation. The fusion head uses equal weights."""
    names = [k for k in states[0] if ".shared_adapter." in k]
    if not names:
        raise ValueError("Expected shared multimodal adapter parameters")
    for name in names:
        x = sum(s[name] * (n / sum(sizes)) for s, n in zip(states, sizes, strict=True))
        for state in states:
            state[name] = x.clone()


@torch.no_grad()
def export(model, params, states, rows, args):
    model.eval()
    domains = DATA[args.dataset]["domains"]
    x = np.empty((len(rows), 512), np.float32)
    logits = np.empty((len(rows), len(DATA[args.dataset]["classes"])), np.float32)
    for d, state in zip(domains, states, strict=True):
        restore(model, params, state)
        tokens, text_adapter, visual_adapter = model.adapter_learner()
        text = F.normalize(model.encode_text(tokens, model.tokenized_prompts, text_adapter), dim=-1)
        ids = [i for i, r in enumerate(rows) if r.domain == d]
        stream = loader([rows[i] for i in ids], args, False)
        pos = 0
        for inputs, _ in stream:
            feat = F.normalize(model.encode_image(inputs.to(args.device), visual_adapter), dim=-1)
            select = ids[pos:pos + len(inputs)]
            x[select] = feat.cpu().numpy()
            logits[select] = (model.logit_scale.exp() * feat @ text.T).cpu().numpy()
            pos += len(inputs)
    return x, logits


def sampler_state(dataset, seed):
    if dataset == "PACS" and seed >= 4:
        return torch.Generator().manual_seed(seed).get_state()
    with np.load(ROOT / "sampler_states.npz", allow_pickle=False) as states:
        return torch.from_numpy(states[f"seed{seed}"])


def adapt(args, parts, part):
    meta = DATA[args.dataset]
    model = upstream(args, meta["classes"])
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    clients = [[r for r in parts[part] if r.domain == d] for d in meta["domains"]]
    states = [snapshot(params) for _ in clients]
    stream = [loader(rows, args, True) for rows in clients]
    epochs = 5 if args.dataset == "Office31" else 1
    scaler = torch.cuda.amp.GradScaler(enabled=args.device == "cuda", init_scale=1.)
    best, selected, pooled = -1., 50, None
    valid = parts["V"]
    masks = [np.array([r.domain == d for r in valid]) for d in meta["domains"]]
    truth = np.array([r.label for r in valid])
    rng = sampler_state(args.dataset, args.seed)
    for rnd in range(1, 51):
        torch.set_rng_state(rng)
        model.train()
        for state, batches in zip(states, stream, strict=True):
            restore(model, params, state)
            opt = torch.optim.SGD(params.values(), lr=.001, momentum=.9, weight_decay=.0005)
            for _ in range(epochs):
                for images, y in batches:
                    images, y = images.to(args.device), y.to(args.device)
                    for attempt in range(20):
                        opt.zero_grad(set_to_none=True)
                        with torch.cuda.amp.autocast(enabled=args.device == "cuda"):
                            loss = F.cross_entropy(model(images).float(), y)
                        if not torch.isfinite(loss):
                            raise ValueError("Nonfinite backbone loss")
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        grad = torch.cat([p.grad.flatten() for p in params.values()])
                        if torch.isfinite(grad).all():
                            scaler.step(opt)
                            scaler.update()
                            break
                        scaler.update()
                    else:
                        raise FloatingPointError("Nonfinite gradients after AMP retries")
            state.update(snapshot(params))
        rng = torch.get_rng_state()
        share(states, list(map(len, clients)))
        if args.dataset == "PACS":
            if rnd >= 31:
                if pooled is None:
                    pooled = [{k: torch.zeros_like(v, dtype=torch.float64) for k, v in s.items()}
                              for s in states]
                for dst, src in zip(pooled, states, strict=True):
                    for name in dst:
                        dst[name] += src[name]
        elif part == "A":
            _, logits = export(model, params, states, valid, args)
            ok = logits.argmax(1) == truth
            score = np.mean([ok[m].mean() for m in masks])
            if score > best:
                best, selected = score, rnd
                pooled = [snapshot(s) for s in states]
        print(f"{args.dataset} {part} round {rnd}/50", flush=True)
    if args.dataset == "PACS":
        states = [{k: (v / 20).float() for k, v in s.items()} for s in pooled]
        selected = "mean of 31-50"
    elif part == "A":
        states = pooled
    output = args.output
    if part == "A":
        for key in ("A", "V", "T"):
            x, logits = export(model, params, states, parts[key], args)
            name = "reference" if key == "A" else key
            payload = {} if key == "A" else dict(logits=logits, classes=meta["classes"])
            np.savez(output / (name + ".npz"), x=x, paths=[r.path for r in parts[key]], **payload)
    else:
        rows = parts["A1"] + parts["A2"]
        x, logits = export(model, params, states, rows, args)
        query = np.array([r.part != part for r in rows])
        np.savez(output / (part + ".npz"), x=x, paths=[r.path for r in rows],
                 logits=logits[query], classes=meta["classes"])
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DATA)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pfedmma", type=Path, required=True)
    p.add_argument("--dassl-root", type=Path, help="Optional parent directory of Dassl")
    p.add_argument("--weights", type=Path, help="Local OpenAI ViT-B-16.pt (upstream cache by default)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=range(1, 8), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if args.workers < 0:
        p.error("Worker count must be nonnegative")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = args.device == "cuda"
    torch.set_num_threads(4)
    parts = load_split(args.dataset, args.root)
    args.output.mkdir(parents=True, exist_ok=False)
    selected = {key: adapt(args, parts, key) for key in ("A1", "A2", "A")}
    (args.output / "selection.json").write_text(json.dumps(
        dict(dataset=args.dataset, seed=args.seed, checkpoints=selected), indent=2) + "\n")


if __name__ == "__main__":
    main()
