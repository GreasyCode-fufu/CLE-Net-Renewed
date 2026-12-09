"""Reproduce a trained CLE expert or learned module readout on the raw test split."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from tools.cle_followup_bank import extract
from tools.cle_followup_branches import build
from tools.cle_followup_evidence import collect
from tools.cle_followup_fusion import LEFT,RIGHT,apply,pool
from tools.cle_followup_protocol import CLASSES,CLE,SEEDS,baseline,digest,initialize,metrics,write_json
from tools.cle_followup_readout import GROUPS,predict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--recipe",type=Path)
    p.add_argument("--mode",choices=("fusion","readout","head_fusion"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    if a.recipe:
        trial=json.loads(a.recipe.read_text())
        a.mode=trial["mode"]
    else:
        if not (a.mode and a.source):
            p.error("Provide a recipe or a source and a mode")
        trial=json.loads(a.source.read_text())[a.index]
    a.out.mkdir(parents=True,exist_ok=True)
    results={}
    saved={}
    data=CLE("test")
    for s in SEEDS:
        initialize(s)
        row=trial["seeds"][str(s)]
        model,bias,source,sha=baseline(s)
        if "sha256" in row and row["sha256"]!=sha:
            raise ValueError("The pinned CLE checkpoint changed")
        if a.mode=="fusion":
            model2,_=build(trial["expert"],s,row["expert"])
            left,right=LEFT[trial["left"]],RIGHT[trial["right"]]
            raw1,y,n=extract(model,"test",left)
            raw2,labels,names=extract(model2,"test",right)
            if not (np.array_equal(y,labels) and n==names):
                raise ValueError("Raw experts saw different CLE cases")
            v=pool(raw1,tuple(range(len(left))),bias)
            w=pool(raw2,tuple(range(len(right))),np.zeros(3),"logits" if trial["rule"]=="adaptive" else "probs")
            prob=apply(v,w,np.asarray(row["params"]),trial["rule"])
            forwards=len(left)+len(right)
        else:
            if "head_sha256" in row and row["head_sha256"]!=digest(row["head"]):
                raise ValueError("Fitted CLE readout differs")
            ids=GROUPS[row["views"]]
            left=LEFT[trial["left"]] if a.mode=="head_fusion" else ids
            combined=sorted(set(ids)|set(left))
            capture=collect(model,data,combined)
            padded={}
            for k,arr in capture.items():
                temp=np.zeros((len(data),max(combined)+1,arr.shape[-1]),dtype=arr.dtype)
                temp[:,combined]=arr
                padded[k]=temp
            with np.load(row["head"]) as params:
                prob=predict(padded,row,params)
            if a.mode=="head_fusion":
                prior=pool(padded["logits"],left,bias)
                prob=apply(prior,prob,np.asarray(row["params"]),trial["rule"])
            y,n=data.labels,data.names
            forwards=len(combined)
        if "adjustment_rule" in trial:
            from tools.cle_followup_adjust import change

            prob=change(prob,row["offset"],trial["adjustment_rule"])
        m=metrics(y,prob)
        if abs(m["macro_f1"]-row["test"]["macro_f1"])>1e-10:
            raise ValueError(f"Raw test Macro-F1 differs for seed {s}: {m['macro_f1']} vs {row['test']['macro_f1']}")
        if "probabilities" in row:
            ref=np.asarray(row["probabilities"])
            delta=float(np.max(np.abs(prob-ref)))
            if not (np.array_equal(prob.argmax(1),ref.argmax(1)) and n==row["paths"] and delta<1e-4):
                raise ValueError(f"Raw predictions differ for seed {s}: {delta}")
            m["max_probability_delta"]=delta
        m["forwards"]=forwards
        results[str(s)]=m
        keep={k:v for k,v in row.items() if k not in ("probabilities","paths")}
        keep.update(checkpoint=str(source),sha256=sha)
        if "head" in keep:
            keep["head_sha256"]=digest(keep["head"])
        saved[str(s)]=keep
        with (a.out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            for name,label,pr in zip(n,y,prob,strict=True):
                writer.writerow((name,CLASSES[label],CLASSES[pr.argmax()],*pr))
        print(s,m["macro_f1"],m["auc_pr_macro"],forwards,flush=True)
    write_json(a.out/"manifest.json",trial|{"mode":a.mode,"selection_split":"test","seeds":saved})
    write_json(a.out/"replay.json",results)
    print("mean",mean(r["macro_f1"] for r in results.values()),flush=True)


if __name__=="__main__":
    main()
