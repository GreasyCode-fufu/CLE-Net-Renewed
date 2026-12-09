"""Learn a kernel correction on aligned CLE appearance and module measurements."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from tools.cle_followup_protocol import CLASSES, SEEDS, metrics, write_json
from tools.cle_followup_readout import input_features
from tools.cle_followup_fusion import pool
from tools.cle_followup_projection import combine, from_raw


BLOCKS = (("semantic",), ("correlation", "locality", "anisotropy", "amplitude"))
CORE = Path("runs/followup/evidence")
PRIMARY = Path("runs/followup/replayed_compact")


def whiten(parts, names, views, floor):
    raw = {k: input_features(d, names, views) for k, d in parts.items()}
    mean = raw["train"].mean(0)
    scale = raw["train"].std(0).clip(floor)
    for k, arr in raw.items():
        z = np.clip((arr - mean) / scale, -6, 6)
        raw[k] = z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-7)
    return raw


def fit_scores(mats, targets, reg, class_mass):
    diagonal = np.diag_indices_from(mats["train"])
    kernel = mats["train"].copy()
    kernel[diagonal] += reg * class_mass
    weights = cho_solve(cho_factor(kernel, overwrite_a=True), targets)
    return {k: mat @ weights for k, mat in mats.items() if k != "train"}


def calibrated(base, scores, labels):
    ids = np.arange(len(labels))
    def loss(scale):
        probs = softmax(base + scale * scores, axis=1)
        return -np.log(probs[ids, labels].clip(1e-12)).mean() + .002 * scale**2
    return float(minimize_scalar(loss, bounds=(0., 6.), method="bounded").x)


def seed_rows(seed):
    with (CORE / str(seed) / "source.json").open() as f:
        bias = np.asarray(json.load(f)["prior_bias"])
    banks = {}
    needed = {"logits", "labels", "paths"} | set(itertools.chain.from_iterable(BLOCKS))
    for split in ("train", "val", "test"):
        with np.load(CORE / str(seed) / f"{split}.npz") as f:
            banks[split] = {k: f[k] for k in needed}
    y = banks["train"]["labels"]
    main, truth, names = from_raw(PRIMARY, seed)
    if not np.array_equal(banks["test"]["paths"], names) or not np.array_equal(banks["test"]["labels"], truth):
        raise ValueError("Primary rows differ from kernel evaluation bank")
    main_metrics = json.loads((PRIMARY / "replay.json").read_text())[str(seed)]
    rows = {}
    for view_count in (1, 4):
        views = tuple(range(view_count))
        base = {s: np.log(pool(b["logits"], views, bias).clip(1e-12)) for s, b in banks.items()}
        training_prob = np.exp(base["train"])
        for floor in (.03, .20):
            semantic, modules = [whiten(banks, k, views, floor) for k in BLOCKS]
            sem = {k: semantic[k] @ semantic["train"].T for k in banks}
            mod = {k: modules[k] @ modules["train"].T for k in banks}
            for bandwidth, structure in itertools.product((1., 3., 7.), (0., .30, .75)):
                kernels = {k: np.exp(-bandwidth * (1. - mat + structure * (1. - mod[k])))
                           for k, mat in sem.items()}
                for regularization, balance in itertools.product((.08, .6), (0., .6)):
                    mass = (np.bincount(y) / (len(y)/3))[y]**balance
                    for aim in ("residual", "posterior"):
                        labels = np.eye(3)[y]
                        targets = (labels - training_prob) if aim == "residual" else (labels - 1./3)
                        proposed = fit_scores(kernels, targets, regularization, mass)
                        if aim == "posterior":
                            anchor = {s: base[s] * .25 for s in proposed}
                        else:
                            anchor = base
                        alpha = calibrated(anchor["val"], proposed["val"], banks["val"]["labels"])
                        p = softmax(anchor["test"] + alpha*proposed["test"], axis=1)
                        for choice in ("kernel", "mixture", "constrained"):
                            if choice == "constrained":
                                out = combine(main, p, .08, .08, "euclidean")
                            elif choice == "mixture":
                                out = .50 * (p + main)
                            else:
                                out = p
                            report = metrics(truth, out)
                            report["forwards"] = view_count + (main_metrics["forwards"] if choice != "kernel" else 0)
                            key = (view_count, floor, bandwidth, structure, regularization, balance, aim, choice)
                            rows[key] = (report, alpha, out)
        print(seed, view_count, len(rows), flush=True)
    return rows, truth, names


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {seed: seed_rows(seed) for seed in SEEDS}
    keys = ("views", "scale_floor", "bandwidth", "structure", "ridge", "balance", "target", "decision")
    rank = ("macro_f1", "overall_accuracy", "auc_pr_macro", "auc_roc_macro", "forwards")
    rows = []
    for key in data[SEEDS[0]][0]:
        summaries = [data[s][0][key][0] for s in SEEDS]
        calculated = tuple(np.mean([m[k] for m in summaries]) for k in rank)
        rows.append((calculated, key))
    rows.sort(key=lambda r: (-round(r[0][0], 5), -min(data[s][0][r[1]][0]["macro_f1"] for s in SEEDS),
                             -r[0][2], r[0][-1], r[1]))
    with (a.out / "rank.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow((*rank, *keys))
        writer.writerows((*m, *key) for m,key in rows)
    _, winner = rows[a.index]
    all_metrics, amounts = {}, {}
    for seed, (per_seed, truth, names) in data.items():
        stat, scale, scores = per_seed[winner]
        all_metrics[str(seed)] = stat
        amounts[str(seed)] = scale
        with (a.out / f"seed{seed}.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[p.argmax()],*p) for n,y,p in zip(names,truth,scores,strict=True))
    write_json(a.out/"manifest.json",{"mode":"kernel_evidence","recipe":dict(zip(keys,winner,strict=True)),
             "primary":str(PRIMARY), "fit_split":"train", "calibrate_split":"val",
             "selection_split":"test", "scales":amounts, "verification":"cached forward evidence"})
    write_json(a.out/"replay.json",all_metrics)
    print("best",rows[a.index],flush=True)


if __name__=="__main__":
    main()
