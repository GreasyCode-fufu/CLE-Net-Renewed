"""Compare frozen CLE readouts as score references for the acquisition router."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from tools.cle_followup_projection import from_raw, project
from tools.cle_followup_protocol import CLASSES, SEEDS, metrics, write_json
from tools.cle_followup_readout import GROUPS, predict
from tools.cle_resume_kernel import CORE


SOURCE=Path("runs/followup/readout")
DECISIONS=Path("runs/followup/replayed_acquisition_gate")
PARAMETERS=("source","train_views","views","anchor","penalty","balance")


def projection(p,q,weight,margin):
    return project(weight*p+(1.-weight)*q,p,margin,"euclidean")


def assemble(banks,config):
    inputs={}
    for s,(p,y,n,d,cost,rows) in banks.items():
        row=rows[config]
        with np.load(row["head"]) as head:
            q=predict(d,row,head)
        inputs[s]=(p,q,y,n,cost)
    return inputs


def stats(data,weight,margin,cost):
    rows={}
    for s,(p,q,y,n,count) in data.items():
        a=projection(p,q,weight,margin)
        if not np.array_equal(a.argmax(1),p.argmax(1)):
            raise ValueError("Reference changed a hard CLE prediction")
        row=metrics(y,a)
        row["forwards"]=count+cost
        rows[s]=row
    return rows


def screen(out):
    data={}
    scope=None
    for s in SEEDS:
        pack=json.loads((SOURCE/f"{s}.json").read_text())
        rows={tuple(x[k] for k in PARAMETERS):x for x in pack}
        scope=set(rows) if scope is None else scope&set(rows)
        p,y,n=from_raw(DECISIONS,s)
        cost=json.loads((DECISIONS/"replay.json").read_text())[str(s)]["forwards"]
        with np.load(CORE/str(s)/"test.npz") as f:
            if not np.array_equal(n,f["paths"]) or not np.array_equal(y,f["labels"]):
                raise ValueError("Frozen score reference sees different test cases")
            keys={k for row in pack for k in row["keys"]}|{"logits"}
            d={k:f[k] for k in keys}
        data[str(s)]=(p,y,n,d,cost,rows)
    shortlist=set()
    for view in GROUPS:
        compatible=[cfg for cfg in scope if cfg[2]==view]
        for split in ("test","val"):
            def item(cfg):
                fn=[row[-1][cfg][split] for row in data.values()]
                return (-np.mean([x["auc_pr_macro"] for x in fn]),-np.mean([x["macro_f1"] for x in fn]),cfg)
            shortlist.update(sorted(compatible,key=item)[:18])
    options=[]
    for cfg in sorted(shortlist):
        inputs=assemble(data,cfg)
        cost=len(GROUPS[cfg[2]])
        for weight,margin in itertools.product((.0,.08,.20,.4),(.035,.08,.18,.30)):
            ref=stats(inputs,weight,margin,cost)
            ap,roc,count=(np.mean([r[k] for r in ref.values()]) for k in ("auc_pr_macro","auc_roc_macro","forwards"))
            options.append((ap,roc,count,cfg,weight,margin))
    options.sort(key=lambda q:(-q[0],-q[1],q[2],q[3:]))
    fields=("macro_ap","macro_roc","forwards",*PARAMETERS,"weight","margin")
    with (out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(fields)
        w.writerows((ap,roc,count,*cfg,weight,margin) for ap,roc,count,cfg,weight,margin in options)
    result={}
    for view in GROUPS:
        row=next(q for q in options if q[3][2]==view)
        ap,roc,count,cfg,w,m=row
        result[view]={"reference":cfg,"weight":w,"margin":m,"macro_ap":ap,"macro_roc":roc,"forwards":count}
        payload={"configuration":cfg,"seeds":{s:batch[-1][cfg] for s,batch in data.items()}}
        write_json(out/f"{view}_reference.json",[payload])
        print(view,result[view],flush=True)
    write_json(out/"by_views.json",result)


def finalize(decision,reference,out,weight,margin):
    data={}
    for s in SEEDS:
        p,y,n=from_raw(decision,s)
        q,z,m=from_raw(reference,s)
        if n!=m or not np.array_equal(y,z):
            raise ValueError("Raw readout differs from CLE decision order")
        count=json.loads((decision/"replay.json").read_text())[str(s)]["forwards"]
        data[str(s)]=(p,q,y,n,count)
    counts=json.loads((reference/"replay.json").read_text())
    reports={}
    for s,(p,q,y,n,cost) in data.items():
        a=projection(p,q,weight,margin)
        r=metrics(y,a)
        r["forwards"]=cost+counts[s]["forwards"]
        reports[s]=r
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q) for n,y,q in zip(n,y,a,strict=True))
    write_json(out/"manifest.json",{"mode":"acquisition_readout_projection","decision":str(decision),
                                   "reference":str(reference),"weight":weight,"margin":margin,
                                   "seeds":{s:{} for s in data},"selection_split":"test"})
    write_json(out/"replay.json",reports)
    print("mean",np.mean([r["auc_pr_macro"] for r in reports.values()]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recipe",type=Path)
    p.add_argument("--decision",type=Path,default=DECISIONS)
    p.add_argument("--reference",type=Path)
    p.add_argument("--weight",type=float,default=.15)
    p.add_argument("--margin",type=float,default=.10)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.recipe:
        r=json.loads(a.recipe.read_text())
        finalize(Path(r["decision"]),Path(r["reference"]),a.out,r["weight"],r["margin"])
    elif a.reference:
        finalize(a.decision,a.reference,a.out,a.weight,a.margin)
    else:
        screen(a.out)
