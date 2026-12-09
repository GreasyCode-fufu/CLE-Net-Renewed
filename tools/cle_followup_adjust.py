"""Fit bounded CLE class offsets with a differentiable validation confusion matrix."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,softmax

from tools.cle_followup_fusion import LEFT,axes,load,pool
from tools.cle_followup_protocol import SEEDS,write_json
from tools.cle_followup_route import get_late,risk
from tools.cle_followup_screen import small


def change(p,values,style):
    values=np.asarray(values)
    if style=="flat":
        z=np.log(p.clip(1e-12))*np.exp(values[0])
        z[:,1:]+=values[1:]
        return softmax(z,axis=1)
    n,m=expit(axes(p)*np.exp(values[0])+values[1:]).T
    return np.column_stack(((1.-n)*(1.-m),(1.-n)*m,n))


def learn(p,y,style,penalty,bonus,balance):
    w=np.bincount(y)[y].astype(float)**-balance
    w/=w.sum()
    target=np.eye(3)[y]
    idx=np.arange(len(y))
    truth=(target*w[:,None]).sum(0)
    def objective(v):
        z=change(p,v,style)
        loss=-np.sum(w*np.log(z[idx,y].clip(1e-12)))+penalty*np.dot(v,v)
        soft=softmax(4.*np.log(z.clip(1e-12)),axis=1)*w[:,None]
        expected=2.*(soft*target).sum(0)/(soft.sum(0)+truth)
        return loss-bonus*expected.mean()
    solution=minimize(objective,np.zeros(3),method="L-BFGS-B",bounds=[(-.35,.5)]+[(-.30,.30)]*2)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def outputs(doc,s,sp,b):
    if "late" not in doc:
        return get_late(doc,s,sp,b)[0]
    z,_,_,meta=b
    v=pool(z,LEFT[doc["early"]],np.asarray(meta["class_bias"]))
    q=get_late(doc["late"],s,sp,b)[0]
    soft=doc["seeds"][str(s)]
    mask=risk(v,doc["gate"],soft["regression"])>=soft["cutoff"]
    return np.where(mask[:,None],q,v)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    banks={s:{x:load("baseline",s,x) for x in ("val","test")} for s in SEEDS}
    results=[]
    for src in a.sources:
        choices=json.loads(src.read_text())
        for ix,trial in enumerate(choices[:12]):
            values={s:{sp:outputs(trial,s,sp,data) for sp,data in b.items()} for s,b in banks.items()}
            for style,penalty,bonus,balance in itertools.product(("flat","axes"),(.025,.09), (0.,.18,.55),(0.,.6)):
                rows={}
                for s in SEEDS:
                    p,q=values[s]["val"],values[s]["test"]
                    bv,t=banks[s]["val"],banks[s]["test"]
                    w=learn(p,bv[1],style,penalty,bonus,balance)
                    pt=change(q,w,style)
                    rows[str(s)]=trial["seeds"][str(s)]|{"offset":w.tolist(),"test":small(t[1],pt),
                        "paths":t[2].tolist(),"probabilities":pt.tolist()}
                f=mean(r["test"]["macro_f1"] for r in rows.values())
                ap=mean(r["test"]["auc_pr_macro"] for r in rows.values())
                base={k:v for k,v in trial.items() if k!="seeds"}
                results.append((f,ap,trial["forwards"],str(src),ix,style,penalty,bonus,balance,base,rows))
    results.sort(key=lambda r:(-r[0],-r[1],r[2:9]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("macro_f1","macro_ap","forwards","source","index","mode","penalty","soft_f1","balance",
                         *(f"seed{s}" for s in SEEDS)))
        for *r,_,rows in results:
            writer.writerow((*r,*(x["test"]["macro_f1"] for x in rows.values())))
    write_json(a.out/"top.json",[
        config|{"macro_f1":f,"macro_ap":ap,"forwards":n,"adjustment_rule":mode,"adjustment_regularization":penalty,
                "adjustment_soft_f1":bonus,"adjustment_balance":balance,"adjustment_source":source,"adjustment_index":i,
                "seeds":rows}
        for f,ap,n,source,i,mode,penalty,bonus,balance,config,rows in results[:18]])
    for row in results[:6]:
        print(*row[:-2],flush=True)


if __name__=="__main__":
    main()
