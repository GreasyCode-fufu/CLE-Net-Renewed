"""Verify selective CLE-Net view and expert execution directly on images."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.cle_followup_bank import viewed
from tools.cle_followup_branches import build
from tools.cle_followup_fusion import LEFT,RIGHT,apply,pool
from tools.cle_followup_protocol import CLASSES,CLE,SEEDS,baseline,initialize,metrics,write_json
from tools.cle_followup_route import risk
from tools.cle_followup_screen import VIEWS,evidence,predict


def batch(model,x,ids,cache=None):
    cache={} if cache is None else cache
    for i in ids:
        if i not in cache:
            cache[i]=model(viewed(x,i)).float().cpu().numpy()
    return cache


@torch.inference_mode()
def infer(model,expert,base_bias,d,trial,seed):
    rule=trial["late"]
    row=trial["seeds"][str(seed)]
    late=rule["seeds"][str(seed)]
    first=LEFT[trial["early"]]
    follow=LEFT[rule["left"]] if expert is not None else sorted({i for v in rule["groups"] for i in VIEWS[v]})
    right=RIGHT[rule["right"]] if expert is not None else ()
    total=0
    routes=0
    predictions=[]
    loader=DataLoader(d,batch_size=48,num_workers=2,pin_memory=True)
    for x,_ in loader:
        x=x.cuda(non_blocking=True)
        raw=batch(model,x,first)
        z=np.zeros((len(x),18,3),dtype=np.float32)
        for i,value in raw.items():
            z[:,i]=value
        p=pool(z,first,base_bias)
        routed=risk(p,trial["gate"],row["regression"])>=row["cutoff"]
        total+=len(first)*len(x)
        if routed.any():
            indices=np.flatnonzero(routed)
            y=x[torch.as_tensor(indices,device=x.device)]
            kept={i:raw[i][indices] for i in first}
            full=batch(model,y,follow,kept)
            z=z[indices].copy()
            for i,values in full.items():
                z[:,i]=values
            params=np.asarray(late["params"])
            if expert is None:
                v=predict(evidence(z,rule["groups"],rule["style"]),params,rule["style"],rule["variance"])
            else:
                e=batch(expert,y,right)
                matrix=np.stack([e[i] for i in right],axis=1)
                q=pool(matrix,tuple(range(len(right))),np.zeros(3),
                       "logits" if rule["rule"]=="adaptive" else "probs")
                v=apply(pool(z,follow,base_bias),q,params,rule["rule"])
            p[routed]=v
            total+=(len(full)-len(first)+len(right))*len(indices)
            routes+=len(indices)
        predictions.append(p)
    return np.concatenate(predictions),total/len(d),routes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--recipe",type=Path)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if bool(a.source)==bool(a.recipe):
        p.error("Provide --source or --recipe")
    doc=json.loads((a.source or a.recipe).read_text())
    trial=doc[a.index] if a.source else doc
    a.out.mkdir(parents=True,exist_ok=True)
    d=CLE("test")
    out={}
    archive={}
    for s in SEEDS:
        initialize(s)
        row=trial["seeds"][str(s)]
        model,bias,path,sha=baseline(s)
        if "sha256" in row and row["sha256"]!=sha:
            raise ValueError("Checkpoint changed")
        late=trial["late"]
        expert=build(late["expert"],s,late["seeds"][str(s)]["expert"])[0] if "expert" in late else None
        pred,cost,routed=infer(model,expert,bias,d,trial,s)
        if "adjustment_rule" in trial:
            from tools.cle_followup_adjust import change

            pred=change(pred,row["offset"],trial["adjustment_rule"])
        m=metrics(d.labels,pred)
        m.update(forwards=cost,routed=routed)
        if routed!=row["routes"] or abs(m["macro_f1"]-row["test"]["macro_f1"])>1e-10:
            raise ValueError(f"Routing replay differs for {s}: {routed} vs {row['routes']}; {m['macro_f1']}")
        if "probabilities" in row:
            expected=np.asarray(row["probabilities"])
            drift=float(np.max(np.abs(expected-pred)))
            if not (d.names==row["paths"] and np.array_equal(expected.argmax(1),pred.argmax(1)) and drift<1e-4):
                raise ValueError(f"Probability replay differs for {s}: {drift}")
            m["max_probability_delta"]=drift
        out[str(s)]=m
        archive[str(s)]={k:v for k,v in row.items() if k not in ("probabilities","paths")}
        archive[str(s)].update(checkpoint=str(path),sha256=sha)
        with (a.out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            for name,y,r in zip(d.names,d.labels,pred,strict=True):
                writer.writerow((name,CLASSES[y],CLASSES[r.argmax()],*r))
        print(s,m["macro_f1"],cost,routed,flush=True)
    write_json(a.out/"manifest.json",trial|{"mode":"route","seeds":archive,"selection_split":"test"})
    write_json(a.out/"replay.json",out)
    print("mean",mean(v["macro_f1"] for v in out.values()),flush=True)


if __name__=="__main__":
    main()
