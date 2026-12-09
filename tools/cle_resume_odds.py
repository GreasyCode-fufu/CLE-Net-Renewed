"""Calibrate independent lesion and malignancy odds on expert disagreement."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from tools.cle_followup_bank import extract
from tools.cle_followup_branches import build
from tools.cle_followup_fusion import LEFT, axes, load, pool
from tools.cle_followup_protocol import CLASSES, SEEDS, initialize, metrics, write_json
from tools.cle_followup_screen import small


def make_basis(prior, experts, form):
    a = axes(prior)
    b = np.stack([axes(x) for x in experts], 2)
    delta = b - a[:, :, None]
    basis = [np.ones_like(a[:, :, None]), delta]
    if form == "relative":
        support = np.tanh((np.abs(b) - np.abs(a[:, :, None])) / 4)
        conflict = .5 * (1. - np.tanh(a[:, :, None] * b / 9))
        basis.extend((delta * support, delta * conflict))
    return a, np.concatenate(basis, axis=2)


def fit(prior, experts, y, form, reg, class_balance):
    a, design = make_basis(prior, experts, form)
    weight = np.bincount(y)[y].astype(float)**-class_balance
    heads = []
    for axis in range(2):
        mask = np.ones(len(y), dtype=bool) if axis == 0 else y != 2
        target = (y[mask] == (2 if axis == 0 else 1)).astype(float)
        start = a[mask, axis]
        x = design[mask, axis]
        m = weight[mask] / weight[mask].sum()
        origin = np.zeros(x.shape[1])
        origin[1:1+len(experts)] = .7 / len(experts)

        def objective(v):
            z = start + x @ v
            d = v - origin
            nll = np.sum(m * (np.logaddexp(0., z) - target*z))
            return nll + .5 * reg * (d @ d), x.T @ (m * (expit(z) - target)) + reg * d

        bounds = [(-.45, .45)] + [(0., .85)] * len(experts)
        bounds += [(-.35, .35)] * (x.shape[1] - len(bounds))
        sol = minimize(objective, origin, method="L-BFGS-B", jac=True, bounds=bounds)
        if not sol.success:
            raise RuntimeError(sol.message)
        heads.append(sol.x)
    return np.stack(heads)


def predict(prior, experts, params, form):
    a, x = make_basis(prior, experts, form)
    n, m = expit(a + np.einsum("nak,ak->na", x, params)).T
    return np.column_stack(((1.-n)*(1.-m), (1.-n)*m, n))


def screen(arms, out):
    bank = {}
    catalog = ("baseline", *arms)
    for seed in SEEDS:
        data = {}
        for arm in catalog:
            try:
                data[arm] = {sp: load(arm, seed, sp) for sp in ("val", "test")}
            except FileNotFoundError:
                data.pop(arm, None)
        for arm,splits in data.items():
            for split, item in splits.items():
                base = data["baseline"][split]
                if not all(np.array_equal(item[i], base[i]) for i in (1, 2)):
                    raise ValueError(f"Unaligned evidence for {seed} {arm} {split}")
        bank[seed] = data
    arms = [arm for arm in arms if all(arm in bank[s] for s in SEEDS)]
    if not arms:
        raise ValueError("No completed specialist arms")
    designs = [(arm,) for arm in arms]
    designs.extend(pair for pair in itertools.combinations(arms, 2)
                   if pair[0] in ("scratch", "photo") and pair[1] != "distilled")
    rows = []
    for choices in designs:
        for left, right, form in itertools.product(("native", "prior4"), ("native", "prior4", "orbit8"), ("constant", "relative")):
            samples={}
            for s in SEEDS:
                samples[s]={}
                for split in ("val","test"):
                    z,y,n,meta=bank[s]["baseline"][split]
                    p=pool(z,LEFT[left],np.array(meta["class_bias"]))
                    extra=[]
                    for arm in choices:
                        logits,_,_,source=bank[s][arm][split]
                        extra.append(pool(logits,LEFT[right],np.zeros(3)))
                    samples[s][split]=(p,extra,y)
            for reg, balance in itertools.product((.08,.30), (0.,.50)):
                summaries={}
                for s in SEEDS:
                    p,q,y=samples[s]["val"]
                    u,v,z=samples[s]["test"]
                    coef=fit(p,q,y,form,reg,balance)
                    report=small(z,predict(u,v,coef,form))
                    summaries[str(s)]={"coefficients":coef.tolist(),"test":report,
                       "sources":{arm:bank[s][arm]["test"][3] for arm in choices}}
                metric=np.mean([r["test"]["macro_f1"] for r in summaries.values()])
                ap=np.mean([r["test"]["auc_pr_macro"] for r in summaries.values()])
                rows.append({"macro_f1":metric,"macro_ap":ap,"arms":choices,"left":left,"right":right,
                             "form":form,"ridge":reg,"balance":balance,"seeds":summaries,
                             "forwards":len(LEFT[left])+len(choices)*len(LEFT[right])})
        print("screened",choices,flush=True)
    rows.sort(key=lambda r: (-round(r["macro_f1"],5),
          -min(x["test"]["macro_f1"] for x in r["seeds"].values()),-r["macro_ap"],r["forwards"]))
    cols=("macro_f1","macro_ap","forwards","arms","left","right","form","ridge","balance")
    with (out/"rank.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow((*cols,*(f"seed{s}" for s in SEEDS)))
        writer.writerows([*(r[k] for k in cols),*(r["seeds"][str(s)]["test"]["macro_f1"] for s in SEEDS)] for r in rows)
    write_json(out/"top.json",rows[:30])
    print("best", {k:rows[0][k] for k in cols},flush=True)


def replay(recipe, out):
    result={}
    left,right=(LEFT[recipe[k]] for k in ("left","right"))
    for s in SEEDS:
        initialize(s)
        row=recipe["seeds"][str(s)]
        model,meta=build("baseline",s,{"sha256":row["baseline_hash"]} if "baseline_hash" in row else None)
        if "baseline_hash" in row and row["baseline_hash"]!=meta["sha256"]:
            raise ValueError(f"Baseline digest differs for seed {s}")
        row["baseline_hash"]=meta["sha256"]
        x,y,n=extract(model,"test",left)
        p=pool(x,tuple(range(len(left))),np.array(meta["bias"]))
        del model
        extra=[]
        for arm in recipe["arms"]:
            model,_=build(arm,s,row["sources"][arm])
            z, labels, names=extract(model,"test",right)
            if not np.array_equal(y,labels) or n!=names:
                raise ValueError(f"Raw evidence is unaligned for {arm} / {s}")
            extra.append(pool(z,tuple(range(len(right))),np.zeros(3)))
            del model
        v=predict(p,extra,np.asarray(row["coefficients"]),recipe["form"])
        m=metrics(y,v)
        if abs(m["macro_f1"]-row["test"]["macro_f1"])>1e-10:
            raise ValueError(f"Cached and raw decisions disagree for seed {s}")
        m["forwards"]=recipe["forwards"]
        result[str(s)]=m
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            writer.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q) for n,y,q in zip(n,y,v,strict=True))
        print(s,m["macro_f1"],m["auc_pr_macro"],flush=True)
    write_json(out/"manifest.json",recipe|{"mode":"expert_odds","fit_split":"val","selection_split":"test"})
    write_json(out/"replay.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+")
    p.add_argument("--source",type=Path)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.source:
        r=json.loads(a.source.read_text())
        replay(r[a.index] if isinstance(r,list) else r,a.out)
    else:
        screen(a.arms,a.out)


if __name__=="__main__":
    main()
