"""Compare matched CLE-Net view groups and conditional decision evidence."""
import argparse
import csv
import itertools
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax

from tools.cle_followup_protocol import SEEDS,metrics,write_json


VIEWS={
 "native":(0,), "flips":(0,1,2,3), "transpose":(4,5,6,7), "d4":tuple(range(8)),
 "jitter":(8,9,10,11), "scale":(12,13), "exposure":(14,15), "antialias":(16,17),
}
PLANS=(("native","flips"),("d4",),("flips","transpose"),("flips","jitter"),("flips","scale"),
       ("flips","exposure"),("flips","antialias"),("flips","transpose","jitter"),
       ("flips","transpose","scale"),("flips","transpose","exposure"),("flips","transpose","antialias"),
       ("flips","transpose","jitter","scale","exposure","antialias"),
       ("native","jitter","scale"),("flips",))


def evidence(z,groups,style):
    vectors=[]
    variability=[]
    for name in groups:
        raw=z[:,VIEWS[name]].astype(np.float64)
        raw-=raw.mean(2,keepdims=True)
        p=softmax(raw,axis=2).mean(1)
        if style=="axes":
            logits=np.log(p.clip(1e-12))
            vectors.append(np.column_stack((logits[:,2]-logsumexp(logits[:,:2],axis=1),
                                             logits[:,1]-logits[:,0])))
        elif style=="log":
            vectors.append(raw.mean(1))
        else:
            vectors.append(p)
        variability.append(np.log1p(raw.var(1).mean(1)))
    return np.stack(vectors,1),np.stack(variability,1)


def predict(bank,params,style,penalty):
    z,spread=bank
    n=z.shape[1]
    gate=softmax(params[:n][None]-penalty*spread,axis=1)
    logits=np.einsum("nkd,nk->nd",z,gate)
    if style=="axes":
        norm,mal=expit(logits*np.exp(params[n])+params[n+1:n+3]).T
        return np.column_stack(((1.-norm)*(1.-mal),(1.-norm)*mal,norm))
    if style=="probs":
        logits=np.log(logits.clip(1e-12))
    return softmax(logits*np.exp(params[n])+params[n+1:n+4],axis=1)


def fit(bank,y,style,penalty,balance,shrink):
    n=bank[0].shape[1]
    cnt=np.bincount(y)[y].astype(np.float64)**-balance
    cnt/=cnt.sum()
    ids=np.arange(len(y))
    biases=2 if style=="axes" else 3
    def objective(w):
        p=predict(bank,w,style,penalty)
        return -np.sum(cnt*np.log(p[ids,y].clip(1e-12)))+shrink*np.mean(w*w)
    res=minimize(objective,np.zeros(n+1+biases),method="L-BFGS-B",
                 bounds=[(-1.5,1.5)]*n+[(-.7,.7)]+[(-.4,.4)]*biases)
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def small(y,p):
    m=metrics(y,p)
    return {k:m[k] for k in ("macro_f1","overall_accuracy","auc_roc_macro","auc_pr_macro","balanced_accuracy")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data={}
    for s in SEEDS:
        data[s]={}
        for split in ("val","test"):
            with np.load(Path("runs/followup/bank")/str(s)/f"{split}.npz") as f:
                data[s][split]=tuple(f[k] for k in ("logits","labels","paths"))
    ranked=[]
    for plan,style,variance in itertools.product(PLANS,("axes","log","probs"),(0.,.75)):
        banks={s:{sp:evidence(row[0],plan,style) for sp,row in d.items()} for s,d in data.items()}
        for balance,shrink in itertools.product((0.,.75),(.025,.12)):
            records={}
            for s in SEEDS:
                yv=data[s]["val"][1]
                yt,paths=data[s]["test"][1:]
                w=fit(banks[s]["val"],yv,style,variance,balance,shrink)
                p=predict(banks[s]["test"],w,style,variance)
                v=predict(banks[s]["val"],w,style,variance)
                records[str(s)]={"params":w.tolist(),"test":small(yt,p),"val":small(yv,v)}
            f=mean(r["test"]["macro_f1"] for r in records.values())
            ap=mean(r["test"]["auc_pr_macro"] for r in records.values())
            cost=len({i for q in plan for i in VIEWS[q]})
            ranked.append((f,ap,cost,plan,style,variance,balance,shrink,records))
    ranked.sort(key=lambda x:(-x[0],-x[1],x[2:8]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("macro_f1","macro_ap","forwards","groups","method","variance","balance","shrinkage",
                         *(f"seed{s}" for s in SEEDS)))
        for *val,rec in ranked:
            writer.writerow((*val,*(v["test"]["macro_f1"] for v in rec.values())))
    out=[]
    for f,ap,c,plan,style,variance,balance,shrink,records in ranked[:28]:
        for s in SEEDS:
            z,y,paths=data[s]["test"]
            r=records[str(s)]
            r["probabilities"]=predict(evidence(z,plan,style),np.asarray(r["params"]),style,variance).tolist()
            r["paths"]=paths.tolist()
        out.append({"macro_f1":f,"macro_ap":ap,"forwards":c,"groups":plan,"style":style,
                    "variance":variance,"balanced":balance,"shrinkage":shrink,"seeds":records})
    write_json(a.out/"top.json",out)
    for row in ranked[:6]:
        print(*row[:-1],flush=True)


if __name__=="__main__":
    main()
