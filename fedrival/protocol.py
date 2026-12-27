"""Read and validate the portable group-disjoint partitions without external libraries."""
import argparse
import csv
import hashlib
import json
import lzma
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1] / "protocol"
DATA = json.loads((ROOT / "datasets.json").read_text())
PARTS = ("A1", "A2", "V", "T")


@dataclass(frozen=True)
class Image:
    path: str
    domain: str
    label: int
    group: int
    part: str


def load_split(dataset, image_root=None, owners=None):
    """A follows manifest order. Cross-fitting uses A1 followed by A2."""
    meta = DATA[dataset]
    file = ROOT / (dataset + ".csv.xz")
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Manifest checksum mismatch for {dataset}")
    parts = {p: [] for p in (*PARTS, "A")}
    owners = {} if owners is None else owners
    seen = set()
    counts = {d: Counter() for d in meta["domains"]}
    with lzma.open(file, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name, part = row["relative_path"], row["partition"]
            label, group = int(row["class_id"]), int(row["group"])
            domain, folder, _ = PurePosixPath(name).parts
            if (name in seen or part not in PARTS or domain not in counts
                    or ".." in PurePosixPath(name).parts or label < 0
                    or folder != meta["classes"][label]):
                raise ValueError(f"Invalid manifest entry: {row}")
            if image_root is not None and not (Path(image_root) / name).is_file():
                raise FileNotFoundError(name)
            if owners.setdefault(group, part) != part:
                raise ValueError(f"Split leakage in group {group}")
            seen.add(name)
            counts[domain][part] += 1
            image = Image(name, domain, label, group, part)
            parts[part].append(image)
            if part in ("A1", "A2"):
                parts["A"].append(image)
    if counts != meta["clients"] or {p: len(parts[p]) for p in PARTS} != meta["counts"]:
        raise ValueError(f"Incorrect counts for {dataset}")
    return parts


def check():
    owners = {}
    for ds, meta in DATA.items():
        parts = load_split(ds, owners=owners)
        print(ds, len(meta["domains"]), "domains,", len(meta["classes"]), "classes,",
              {p: len(rows) for p, rows in parts.items()})
    with (ROOT / "matched_pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    used = set()
    for pair in pairs:
        ds, domain = pair["dataset"], pair["domain"]
        for key in ("high_class_id", "low_class_id"):
            c = int(pair[key])
            if (domain not in DATA[ds]["domains"] or not 0 <= c < len(DATA[ds]["classes"])
                    or (ds, domain, c) in used):
                raise ValueError(pair)
            used.add((ds, domain, c))
    if len(pairs) != 172:
        raise ValueError("Expected 172 within-domain pairs")
    print(len(owners), "groups, no group crosses partitions,", len(pairs), "matched pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=DATA)
    ap.add_argument("--root", type=Path, help="Directory containing domain/class/image")
    args = ap.parse_args()
    if args.dataset and args.root:
        load_split(args.dataset, args.root)
        print("All member files found")
    elif args.dataset or args.root:
        ap.error("Provide both --dataset and --root, or neither")
    else:
        check()
