"""Rebuild a locked kernel head and share raw features with selective expert routing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch
from torch.utils.data import DataLoader

from tools.cle_followup_bank import viewed
from tools.cle_followup_branches import build
from tools.cle_followup_evidence import EvidenceReader
from tools.cle_followup_fusion import LEFT, RIGHT, apply, pool
from tools.cle_followup_projection import combine, from_raw
from tools.cle_followup_protocol import CLASSES, CLE, SEEDS, baseline, digest, initialize, metrics, write_json
from tools.cle_followup_route import risk
from tools.cle_followup_route_replay import batch
from tools.cle_resume_kernel import BLOCKS, CORE, fit_scores, whiten


def load_evidence(path):
    queries = {"logits", "labels", "paths"} | {k for block in BLOCKS for k in block}
    with np.load(path) as f:
        return {k:f[k] for k in queries}


@torch.inference_mode()
def infer(model, expert, bias, trial, seed, views, dataset=None):
    d=CLE("test") if dataset is None else dataset
    first=LEFT[trial["early"]]
    late=trial["late"]
    setup=trial["seeds"][str(seed)]
    late_setup=late["seeds"][str(seed)]
    later=LEFT[late["left"]]
    right=RIGHT[late["right"]]
    if not set(first).issubset(views):
        raise ValueError("Shared collection must include the initial view")
    arrays, decision={}, []
    count=0
    reader=EvidenceReader(model)
    try:
        loader=DataLoader(d,batch_size=48,num_workers=2,pin_memory=True)
        for x,_ in loader:
            x=x.cuda(non_blocking=True)
            capture=[reader(viewed(x,i)) for i in views]
            blocks={k:torch.stack([r[k] for r in capture],1).cpu().numpy() for k in capture[0]}
            for k,v in blocks.items():
                arrays.setdefault(k,[]).append(v)
            raw=blocks["logits"]
            p=pool(raw,first,bias)
            active=risk(p,trial["gate"],setup["regression"])>=setup["cutoff"]
            if active.any():
                x=x[torch.as_tensor(np.flatnonzero(active),device=x.device)]
                extra=torch.stack([expert(viewed(x,i)).float() for i in right],1).cpu().numpy()
                q=pool(extra,tuple(range(len(right))),np.zeros(3),
                       "logits" if late["rule"]=="adaptive" else "probs")
                cached={v:raw[active][:,i] for i,v in enumerate(views) if v in later}
                retained=batch(model,x,later,cached)
                z=np.stack([retained[j] for j in later],axis=1)
                p[active]=apply(pool(z,tuple(range(len(later))),bias),q,
                                np.array(late_setup["params"]),late["rule"])
                count+=int(active.sum())
            decision.append(p)
    finally:
        reader.close()
    if dataset is None and count!=setup["routes"]:
        raise ValueError(f"Routing count differs for {seed}: {count} / {setup['routes']}")
    return d, {k:np.concatenate(a) for k,a in arrays.items()}, np.concatenate(decision), count


def replay(trial, out, compare):
    opts=trial["recipe"]
    if opts["decision"]!="constrained":
        raise ValueError("Shared route replay requires a projected kernel output")
    views=tuple(range(opts["views"]))
    if "primary_recipe" in trial:
        primary=trial["primary_recipe"]
    else:
        primary=json.loads((Path(trial["primary"])/"manifest.json").read_text())
    if "adjustment_rule" in primary:
        raise ValueError("Shared route must use its fixed, direct probabilities")
    reports, seeds={}, {}
    for s in SEEDS:
        initialize(s)
        model,bias,source,sha=baseline(s)
        prior=trial.get("seeds",{}).get(str(s),{})
        base_path=CORE/str(s)/"train.npz"
        fingerprint=digest(base_path)
        if ("train_sha256" in prior and fingerprint!=prior["train_sha256"]) or (
            "sha256" in prior and prior["sha256"]!=sha):
            raise ValueError(f"Pinned kernel inputs changed for seed {s}")
        arm=primary["late"]
        expert,meta=build(arm["expert"],s,arm["seeds"][str(s)]["expert"])
        d,raw,choice,count=infer(model,expert,bias,primary,s,views)
        if compare:
            original,truth,names=from_raw(Path(trial["primary"]),s)
            if names!=d.names or not np.array_equal(truth,d.labels) or not np.array_equal(choice.argmax(1),original.argmax(1)):
                raise ValueError("Shared feature collection changed the primary decisions")
        training=load_evidence(base_path)
        combined={"train":training,"test":raw}
        sem,mod=[whiten(combined,names,views,opts["scale_floor"]) for names in BLOCKS]
        mats={}
        for split in combined:
            distance=1.-sem[split] @ sem["train"].T
            if opts["structure"]:
                distance+=opts["structure"]*(1.-mod[split] @ mod["train"].T)
            mats[split]=np.exp(-opts["bandwidth"]*distance)
        y=training["labels"]
        mass=(np.bincount(y)/(len(y)/3))[y]**opts["balance"]
        rows=np.eye(3)[y]
        if opts["target"]=="posterior":
            target=rows-1./3
            multiplier=.25
        else:
            target=rows-pool(training["logits"],views,bias)
            multiplier=1.
        response=fit_scores(mats,target,opts["ridge"],mass)["test"]
        base=np.log(pool(raw["logits"],views,bias).clip(1e-12))
        p=softmax(multiplier*base+trial["scales"][str(s)]*response,axis=1)
        p=combine(choice,p,.08,.08,"euclidean")
        if compare:
            recorded,_,_=from_raw(compare,s)
            if not np.array_equal(p.argmax(1),recorded.argmax(1)) or np.max(np.abs(p-recorded))>=1e-4:
                raise ValueError(f"Raw kernel replay differs for seed {s}")
        row=metrics(d.labels,p)
        row["forwards"]=len(views)+count*len(RIGHT[arm["right"]])/len(d)
        row["routed"]=count
        reports[str(s)]=row
        seeds[str(s)]={"train_bank":str(base_path),"train_sha256":fingerprint,
                       "checkpoint":str(source),"sha256":sha,"expert":meta}
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            writer.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q) for n,y,q in zip(d.names,d.labels,p,strict=True))
        print(s,row["macro_f1"],row["auc_pr_macro"],row["forwards"],flush=True)
    write_json(out/"manifest.json",trial|{"verification":"raw-images and shared forward accounting",
        "seeds":seeds,"primary_recipe":primary})
    write_json(out/"replay.json",reports)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--compare",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    replay(json.loads(a.recipe.read_text()),a.out,a.compare)


if __name__=="__main__":
    main()
