"""Fuse complementary CLE-Net modules with log-odds and reliability controls."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax

from tools.cle_followup_protocol import SEEDS,write_json
from tools.cle_followup_screen import small


ROOT=Path("runs/followup")
LEFT={"prior4":(0,1,2,3),"orbit8":tuple(range(8)),"translation12":tuple(range(12)),
      "native":(0,)}
RIGHT={"native":(0,),"prior4":(0,1,2,3),"orbit8":tuple(range(8))}


def pool(z,ids,bias,kind="probs"):
    logits=z[:,ids].astype(np.float64)
    if kind=="logits":
        return softmax(logits.mean(1)+bias,axis=1)
    w=np.full(len(ids),.5/(len(ids)-1)) if len(ids)>1 else np.ones(1)
    w[0]=.5 if len(ids)>1 else 1.
    p=np.einsum("nvc,v->nc",softmax(logits,axis=2),w)
    return softmax(np.log(p.clip(1e-12))+bias,axis=1)


def axes(p):
    return np.column_stack((np.log(p[:,2].clip(1e-10)/(1.-p[:,2]).clip(1e-10)),
                             np.log(p[:,1].clip(1e-10)/p[:,0].clip(1e-10))))


def apply(p,q,v,kind):
    if kind=="prob":
        weight=expit(v[0])
        s=weight*p+(1.-weight)*q
        return softmax(np.log(s.clip(1e-10))+np.r_[0.,v[1:3]],axis=1)
    a,b=axes(p),axes(q)
    weights=expit(np.asarray(v[:2]))
    if kind=="adaptive":
        relative=np.tanh(.5*(np.abs(a)-np.abs(b)))
        weights=expit(v[:2]+relative*v[2:4])
    norm,m=expit(a*weights+b*(1.-weights)+v[-2:]).T
    return np.column_stack(((1.-norm)*(1.-m),(1.-norm)*m,norm))


def fit(p,q,y,kind,balance,reg):
    n={"prob":3,"axes":4,"adaptive":6}[kind]
    offset=np.zeros(n)
    offset[:1 if kind=="prob" else 2]=.85
    mass=np.bincount(y)[y].astype(float)**-balance
    mass/=mass.sum()
    idx=np.arange(len(y))
    def objective(x):
        s=apply(p,q,x,kind)
        return -np.sum(mass*np.log(s[idx,y].clip(1e-12)))+reg*np.square(x-offset).mean()
    bounds=[(-2.5,2.5)]*(n-2)+[(-.32,.32)]*2
    sol=minimize(objective,offset,method="L-BFGS-B",bounds=bounds)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def load(arm,s,split):
    if arm=="baseline":
        path=ROOT/"bank"/str(s)
        datum=json.loads((path/"source.json").read_text())
    else:
        parent="branches" if (ROOT/"branches"/arm/str(s)).is_dir() else "train"
        path=ROOT/parent/arm/str(s)
        datum=json.loads((path/"source.json").read_text())
    with np.load(path/f"{split}.npz") as file:
        return file["logits"],file["labels"],file["paths"],datum


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    base={s:{split:load("baseline",s,split) for split in ("val","test")} for s in SEEDS}
    records=[]
    for name in a.arms:
        try:
            extra={s:{sp:load(name,s,sp) for sp in ("val","test")} for s in SEEDS}
        except FileNotFoundError:
            continue
        for left,right,kind in itertools.product(LEFT,RIGHT,("prob","axes","adaptive")):
            data={}
            for s in SEEDS:
                contents={}
                for split in ("val","test"):
                    z,y,paths,meta=base[s][split]
                    q,labels,names,info=extra[s][split]
                    if not (np.array_equal(y,labels) and np.array_equal(paths,names)):
                        raise ValueError("Fusion arms saw different CLE cases")
                    u=pool(z,LEFT[left],np.asarray(meta["class_bias"]))
                    v=pool(q,RIGHT[right],np.zeros(3),"logits" if kind=="adaptive" else "probs")
                    contents[split]=(u,v,y,paths.tolist())
                data[s]=contents
            for reg,balance in itertools.product((.025,.12),(0.,.7)):
                result={}
                for s in SEEDS:
                    (p,q,y,_),(r,t,z,paths)=data[s]["val"],data[s]["test"]
                    w=fit(p,q,y,kind,balance,reg)
                    pred=apply(r,t,w,kind)
                    result[str(s)]={"params":w.tolist(),"test":small(z,pred),"val":small(y,apply(p,q,w,kind)),
                                    "expert":extra[s]["test"][3]}
                f=mean(v["test"]["macro_f1"] for v in result.values())
                ap=mean(v["test"]["auc_pr_macro"] for v in result.values())
                n=len(LEFT[left])+len(RIGHT[right])
                records.append((f,ap,n,name,left,right,kind,reg,balance,result,data))
        print(name,flush=True)
    records.sort(key=lambda q:(-q[0],-q[1],q[2:9]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("macro_f1","macro_ap","forwards","expert","left_views","right_views","rule","shrinkage",
                          "balance","seed42","seed43","seed44"))
        for *x,res,_ in records:
            writer.writerow((*x,*(r["test"]["macro_f1"] for r in res.values())))
    top=[]
    for f,ap,n,name,left,right,kind,reg,balance,res,bank in records[:36]:
        for s in SEEDS:
            u,v,_,paths=bank[s]["test"]
            r=res[str(s)]
            p=apply(u,v,np.asarray(r["params"]),kind)
            r.update(paths=paths,probabilities=p.tolist())
        top.append({"macro_f1":f,"macro_ap":ap,"forwards":n,"expert":name,"left":left,"right":right,
                    "rule":kind,"reg":reg,"balance":balance,"seeds":res})
    write_json(a.out/"top.json",top)
    for row in records[:6]:
        print(*row[:-2],flush=True)


if __name__=="__main__":
    main()
