"""Verify a locked CLE lesion head and optional confidence projection on original images."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools.cle_followup_fusion import LEFT, RIGHT, axes, pool
from tools.cle_followup_branches import build
from tools.cle_followup_projection import from_raw, project
from tools.cle_followup_protocol import CLASSES, SEEDS, baseline, digest, initialize, metrics, write_json
from tools.cle_followup_readout import GROUPS, input_features, predict as semantic_probability
from tools.cle_resume_kernel import CORE
from tools.cle_resume_kernel_replay import infer, load_evidence
from tools.cle_resume_lesion import SOURCES, outcomes, parameters


def parameters_for(seed, recipe, bias):
    path=CORE/str(seed)/"train.npz"
    training=load_evidence(path)
    ids=tuple(range(recipe["views"]))
    groups=SOURCES[recipe["features"]]
    lesion=training["labels"]!=2
    target=(training["labels"][lesion]==1).astype(int)
    prior=axes(pool(training["logits"],ids,bias))[lesion,1]
    raw=input_features(training,groups,ids)[lesion]
    center=raw.mean(0)
    scale=raw.std(0).clip(.035)
    mass=np.bincount(target)[target].astype(float)**-.5
    mass*=1.+recipe["hardness"]*np.exp(-np.abs(prior)/2.)
    mass/=mass.sum()
    x=np.clip((raw-center)/scale,-7,7)/np.sqrt(raw.shape[-1])
    coef=parameters(x,recipe["anchor"]*prior,target,mass,recipe["ridge"])
    return center,scale,coef,digest(path)


def freeze_head(source, out):
    data=json.loads(source.read_text())
    spec=data["recipe"]
    out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        s=str(seed)
        row=data["seeds"][s]
        lineage=json.loads((CORE/s/"source.json").read_text())
        if row["sha256"]!=lineage["sha256"]:
            raise ValueError("Feature bank came from different weights")
        center,scale,coef,train_hash=parameters_for(seed,spec,np.asarray(lineage["prior_bias"]))
        if row["train_sha256"]!=train_hash:
            raise ValueError("Training features changed since the reference replay")
        output=out/f"lesion_head{seed}.npz"
        np.savez_compressed(output,center=center,scale=scale,coef=coef)
        row.update(head=str(output),head_sha256=digest(output))
    write_json(out/"manifest.json",data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--compare",type=Path)
    p.add_argument("--ranking",type=Path)
    p.add_argument("--margin",type=float,default=.08)
    p.add_argument("--freeze-head",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.freeze_head:
        freeze_head(a.recipe,a.out)
        return
    spec=json.loads(a.recipe.read_text())
    opts=spec["recipe"]
    primary=spec.get("primary_recipe")
    if primary is None:
        primary=json.loads((Path(spec["primary"])/"manifest.json").read_text())
    ranking=json.loads(a.ranking.read_text()) if a.ranking else spec.get("ranking_recipe")
    margin=spec.get("projection_margin",a.margin)
    a.out.mkdir(parents=True,exist_ok=True)
    outs={}
    for s in SEEDS:
        initialize(s)
        model,bias,source,sha=baseline(s)
        leaf=primary["late"]
        expert,expert_meta=build(leaf["expert"],s,leaf["seeds"][str(s)]["expert"])
        rec=spec["seeds"][str(s)]
        if "head" in rec:
            if digest(rec["head"])!=rec["head_sha256"]:
                raise ValueError("Pre-fitted lesion head differs")
            with np.load(rec["head"]) as saved:
                center,scale,coef=(saved[k] for k in ("center","scale","coef"))
            train_hash=rec["train_sha256"]
        else:
            center,scale,coef,train_hash=parameters_for(s,opts,bias)
        if "train_sha256" in rec and (rec["train_sha256"]!=train_hash or rec["sha256"]!=sha):
            raise ValueError("Pinned lesion inputs changed")
        ranking_row=ranking["seeds"][str(s)] if ranking else None
        ids=tuple(range(opts["views"]))
        collected=GROUPS[ranking_row["views"]] if ranking_row else ids
        if not set(ids).issubset(collected):
            raise ValueError("Ranking head did not collect the lesion head's views")
        d,raw,prior,count=infer(model,expert,bias,primary,s,collected)
        x=input_features(raw,SOURCES[opts["features"]],ids)
        x=np.clip((x-center)/scale,-7,7)/np.sqrt(x.shape[-1])
        shift=x@coef[:-1]+coef[-1]
        if opts["anchor"]==0:
            shift-=axes(prior)[:,1]
        mix=rec["fit_weight"]*opts["weight_multiplier"]
        q=outcomes(prior,shift,mix,opts["attenuation"])
        if a.compare:
            cached,y,n=from_raw(a.compare,s)
            if n!=d.names or not np.array_equal(y,d.labels) or not np.array_equal(q.argmax(1),cached.argmax(1)):
                raise ValueError(f"Raw lesion predictions differ for seed {s}")
            if np.max(np.abs(q-cached))>=1e-4:
                raise ValueError(f"Raw lesion probabilities differ for seed {s}")
        if ranking_row:
            if digest(ranking_row["head"]) != ranking_row["head_sha256"]:
                raise ValueError("Semantic ranking-head digest differs")
            with np.load(ranking_row["head"]) as frozen:
                rank=semantic_probability(raw,ranking_row,frozen)
            q=project(rank,q,margin,"euclidean")
        m=metrics(d.labels,q)
        extra=len(set(LEFT[leaf["left"]])-set(collected))+len(RIGHT[leaf["right"]])
        m["forwards"]=len(collected)+extra*count/len(d)
        m["routed"]=count
        outs[str(s)]=m
        rec.update(train_sha256=train_hash,checkpoint=str(source),sha256=sha,expert=expert_meta)
        with (a.out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            writer.writerows((n,CLASSES[y],CLASSES[v.argmax()],*v) for n,y,v in zip(d.names,d.labels,q,strict=True))
        print(s,m["macro_f1"],m["auc_pr_macro"],m["forwards"],flush=True)
    write_json(a.out/"manifest.json",spec|{"verification":"raw-images","primary_recipe":primary,
                                           "projection_margin":margin,"ranking_recipe":ranking})
    write_json(a.out/"replay.json",outs)


if __name__=="__main__":
    main()
