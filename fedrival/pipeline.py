"""Build group-disjoint cross-fit and deployment features from frozen model exports."""
from pathlib import Path
import numpy as np

from .evidence import build_bank, retrieve
from .protocol import DATA, load_split


def encode(ref_rows, vectors, queries, x, logits, domains, device):
    """Process one client at a time. Query labels are accessed only by training/evaluation."""
    if {r.group for r in ref_rows} & {r.group for r in queries}:
        raise ValueError("The query and reference sets share an image group")
    if (len(ref_rows) != len(vectors) or len(queries) != len(x) or len(x) != len(logits)
            or x.shape[1] != vectors.shape[1]):
        raise ValueError("Incorrect number of vectors or logits")
    feats = np.zeros((len(x), 5, 20), dtype=np.float32)
    labels = np.empty((len(x), 5), dtype=np.int64)
    for d in domains:
        ref = [i for i, r in enumerate(ref_rows) if r.domain == d]
        query = [i for i, r in enumerate(queries) if r.domain == d]
        bank = build_bank(vectors[ref], [ref_rows[i].label for i in ref],
                          [ref_rows[i].group for i in ref], logits.shape[1], device)
        feats[query], labels[query] = retrieve(x[query], logits[query], bank, device)
    return feats, labels


def read(path, expected, classes=None):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["paths"], [r.path for r in expected]):
            raise ValueError(f"Manifest order mismatch in {path}")
        x = data["x"].astype(np.float32, copy=False)
        if len(x) != len(expected) or x.ndim != 2:
            raise ValueError(f"Embedding shape mismatch in {path}")
        if classes is None:
            return x
        if not np.array_equal(data["classes"], classes):
            raise ValueError(f"Class order mismatch in {path}")
        return x, data["logits"].astype(np.float32, copy=False)


def by_client(features, classes, rows, domains):
    result = []
    for d in domains:
        ix = [i for i, r in enumerate(rows) if r.domain == d]
        result.append((features[ix], classes[ix], np.array([rows[i].label for i in ix])))
    return result


def cross_fit(parts, meta, root, device):
    rows = parts["A1"] + parts["A2"]
    n = len(parts["A1"])
    left, right = slice(None, n), slice(n, None)
    folds = []
    for key, r, q in (("A2", right, left), ("A1", left, right)):
        x, logits = read(root / (key + ".npz"), rows, meta["classes"])
        if logits.shape != (len(rows[q]), len(meta["classes"])):
            raise ValueError("Fold logits must cover only the opposite fold")
        folds.append(encode(rows[r], x[r], rows[q], x[q], logits, meta["domains"], device))
    features, candidates = (np.concatenate(pair) for pair in zip(*folds))
    return by_client(features, candidates, rows, meta["domains"])


def deploy(parts, meta, root, tag, device):
    refs = read(root / "reference.npz", parts["A"])
    x, logits = read(root / (tag + ".npz"), parts[tag], meta["classes"])
    if logits.shape != (len(parts[tag]), len(meta["classes"])):
        raise ValueError("Unexpected number of classes or queries")
    f, c = encode(parts["A"], refs, parts[tag], x, logits, meta["domains"], device)
    return by_client(f, c, parts[tag], meta["domains"])


def metrics(y, prediction):
    labels = np.unique(y)
    def f1(c):
        return 2 * np.sum((prediction == c) & (y == c)) / (np.sum(prediction == c) + np.sum(y == c))
    return np.array([(y == prediction).mean(), np.mean([f1(c) for c in labels])]) * 100


def evaluate(model, rows):
    f, c, y = rows
    s = model.predict(f)
    return metrics(y, c[np.arange(len(y)), s.argmax(1)])


def run(dataset, root, tag, branch, device, save=None):
    from .fusion import fit
    parts, meta = load_split(dataset), DATA[dataset]
    train = cross_fit(parts, meta, Path(root), device)
    test = deploy(parts, meta, Path(root), tag, device)
    scores = []
    for seed in (1, 2, 3):
        models = fit(train, seed, device, branch)
        scores.append([evaluate(m, rows) for m, rows in zip(models, test, strict=True)])
        if save:
            for d, model in zip(meta["domains"], models, strict=True):
                target = Path(save) / d
                target.mkdir(exist_ok=True, parents=True)
                model.save(target / f"head_{seed}.npz")
    # Average metrics over seeds, never predictions or head logits.
    per_domain = np.mean(scores, axis=0)
    out = dict(zip(meta["domains"], per_domain.tolist(), strict=True))
    out["mean"] = per_domain.mean(0).tolist()
    return out
