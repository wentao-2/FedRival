"""Recompute headline measurements from public aggregate rows. Python 3.10+."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def averages(rows):
    return tuple(map(mean, zip(*rows, strict=True)))


def scores():
    by_domain = defaultdict(dict)
    for row in read("accuracy"):
        key = (row["dataset"], row["method"])
        if row["domain"] in by_domain[key]:
            raise ValueError("Duplicate domain")
        by_domain[key][row["domain"]] = tuple(float(row[f"seed{i}"]) for i in (1, 2, 3))
    out = defaultdict(dict)
    for (ds, name), domains in by_domain.items():
        out[ds][name] = averages(domains.values())
    methods = list(out["DomainNet100"])
    overall = {m: averages(d[m] for d in out.values()) for m in methods}
    return dict(out, Overall=overall)


def pilot():
    rows = read("pilot")
    def col(key):
        return [float(row[key]) for row in rows]
    return correlation(col("fold1"), col("fold2")), correlation(
        col("reference_residual"), col("error_residual_pp"))


def summary():
    for ds, models in scores().items():
        ref = {k: v for k, v in models.items() if k not in ("FedRival", "Paired classifier")}
        best = max(ref, key=lambda k: mean(ref[k]))
        ours = models["FedRival"]
        print(f"{ds:<13} {mean(ours):.2f} ± {stdev(ours):.2f}%  "
              f"{mean(ours) - mean(ref[best]):+.3f} pp vs {best}")
    print("Fold agreement and validation error correlation: %.3f, %.3f" % pilot())
    seeds = read("separation_seeds")
    groups = {i: mean(float(x["full"]) - float(x["cn"]) for x in seeds if x["bin"] == i)
              for i in ("1", "2", "3")}
    print("Rival gain, low minus high separation: %+.3f pp" % (groups["1"] - groups["3"]))
    for stage in ("1-3", "4-7"):
        tests = {(r["dataset"], r["seed"], r["method"]): float(r["top1"])
                 for r in read("retrieval") if r["split"] == "T" and r["seeds"] == stage}
        diff = [v - tests[ds, seed, "base"] for (ds, seed, name), v in tests.items() if name == "full"]
        print(f"Seeds {stage}: {sum(v > 0 for v in diff)}/{len(diff)} improvements at fixed checkpoints")


if __name__ == "__main__":
    summary()
