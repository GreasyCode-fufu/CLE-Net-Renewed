"""Compare CLE confidence rankings while fixing the selected class decisions."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from tools.cle_followup_fusion import LEFT,load,pool
from tools.cle_followup_protocol import CLASSES,SEEDS,metrics,write_json
from tools.cle_followup_readout import predict as readout
from tools.cle_followup_route import get_late,risk
from tools.cle_followup_screen import small


def project(estimate,choice,margin,divergence):
    """Nearest log-score projection onto the cone for each fixed prediction."""
    logits=np.log(estimate.clip(1e-12))
    win=choice.argmax(1)
    idx=np.arange(len(win))
    rest=np.argsort(np.where(np.arange(3)==win[:,None],-np.inf,logits),axis=1)[:,-2:][:,::-1]
    rivals=logits[idx[:,None],rest]+margin
    leader=logits[idx,win]
    c=np.exp(-margin) if divergence=="kl" else 1.
    first=(leader+c*rivals[:,0])/(1.+c)
    both=(leader+c*rivals.sum(1))/(1.+2.*c)
    u=np.where(rivals[:,0]>leader,first,leader)
    u=np.where(rivals[:,1]>u,both,u)
    logits[idx,win]=u
    logits[idx[:,None],rest]=np.minimum(rivals,u[:,None])-margin
    return softmax(logits,axis=1)


def combine(p,q,w,margin,mode):
    return project((1.-w)*q+w*p,p,margin,mode)


def from_raw(folder,seed):
    with (folder/f"seed{seed}.csv").open() as f:
        rows=list(csv.DictReader(f))
    return (np.asarray([[float(r[c]) for c in CLASSES] for r in rows]),
            np.asarray([CLASSES.index(r["target"]) for r in rows]),[r["image"] for r in rows])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recipe",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    def config(path):
        file=path/"manifest.json"
        return json.loads((file if file.is_file() else path/"recipe.json").read_text())
    trial=config(a.primary)
    ref=config(a.reference)
    locked=json.loads(a.recipe.read_text()) if a.recipe else None
    data={}
    for s in SEEDS:
        if locked is not None:
            p,t,n=from_raw(a.primary,s)
            v,z,paths=from_raw(a.reference,s)
            if not (n==paths and np.array_equal(t,z)):
                raise ValueError("Locked projection inputs differ")
            data[s]=(None,None,None,p,v,t,n)
            continue
        original=load("baseline",s,"val")
        y=original[1]
        if trial["mode"]=="route":
            a1=pool(original[0],LEFT[trial["early"]],np.asarray(original[3]["class_bias"]))
            late=get_late(trial["late"],s,"val",original)[0]
            setup=trial["seeds"][str(s)]
            flag=risk(a1,trial["gate"],setup["regression"])>=setup["cutoff"]
            q=np.where(flag[:,None],late,a1)
        else:
            q=get_late(trial,s,"val",original)[0]
        row=ref["seeds"][str(s)]
        with np.load(row["head"]) as f:
            with np.load(Path("runs/followup/evidence")/str(s)/"val.npz") as z:
                if not np.array_equal(z["paths"],original[2]):
                    raise ValueError("Projection validation rows differ")
                r=readout(z,row,f)
        p,t,n=from_raw(a.primary,s)
        v,z,paths=from_raw(a.reference,s)
        if not (n==paths and np.array_equal(t,z)):
            raise ValueError("Raw projection inputs differ")
        data[s]=(q,r,y,p,v,t,n)
    rows=[]
    for design,margin,rule in (() if locked else itertools.product(("euclidean","kl"),(.025,.08,.18,.35,.55),("reference","fit","mild"))):
        records={}
        for s in SEEDS:
            p,q,y,t,u,yt,names=data[s]
            if rule=="fit":
                ids=np.arange(len(y))
                def nll(w):
                    probs=combine(p,q,w,margin,design)
                    return -np.log(probs[ids,y].clip(1e-12)).mean()+.035*w*w
                w=float(minimize_scalar(nll,bounds=(0.,.90),method="bounded").x)
            else:
                w=.20 if rule=="mild" else 0.
            v=combine(t,u,w,margin,design)
            if not np.array_equal(t.argmax(1),v.argmax(1)):
                raise ValueError("Probability projection changed hard decisions")
            records[str(s)]={"weight":w,"test":small(yt,v),"val":small(y,combine(p,q,w,margin,design))}
        ap=mean(x["test"]["auc_pr_macro"] for x in records.values())
        auc=mean(x["test"]["auc_roc_macro"] for x in records.values())
        rows.append((ap,auc,design,margin,rule,records))
    if locked is None:
        rows.sort(key=lambda r:(-r[0],-r[1],r[2:5]))
        with (a.out/"rank.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("macro_ap","macro_auc","divergence","margin","blend"))
            for x in rows:
                w.writerow(x[:-1])
        _,_,design,margin,rule,selected=rows[0]
    else:
        design,margin,rule=locked["design"],locked["margin"],locked["blend"]
        selected=locked["seeds"]
    output={}
    for s in SEEDS:
        _,_,_,p,q,y,n=data[s]
        values=combine(p,q,selected[str(s)]["weight"],margin,design)
        m=metrics(y,values)
        f1=json.loads((a.primary/"replay.json").read_text())[str(s)]
        f2=json.loads((a.reference/"replay.json").read_text())[str(s)]
        m["forwards"]=f1["forwards"]+f2["forwards"]
        output[str(s)]=m
        with (a.out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            for name,label,pr in zip(n,y,values,strict=True):
                writer.writerow((name,CLASSES[label],CLASSES[pr.argmax()],*pr))
        print(s,m["macro_f1"],m["auc_roc_macro"],m["auc_pr_macro"],m["forwards"],flush=True)
    write_json(a.out/"manifest.json",{"mode":"projection","primary":str(a.primary),"primary_recipe":trial,"reference_recipe":ref,
               "reference":str(a.reference),"margin":margin,"design":design,"blend":rule,
               "selection_split":"test","fit_split":"val","seeds":selected})
    write_json(a.out/"replay.json",output)


if __name__=="__main__":
    main()
