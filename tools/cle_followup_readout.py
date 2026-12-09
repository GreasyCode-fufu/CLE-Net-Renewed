"""Fit convex residual decisions from complementary EGB and SCG measurements."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

from tools.cle_followup_protocol import SEEDS,write_json
from tools.cle_followup_screen import small


GROUPS={"native":(0,), "quartet":(0,1,2,3), "d4":tuple(range(8))}
SOURCES={"semantics":("semantic",), "phase":("correlation","locality"),
         "strip":("anisotropy","amplitude"),"module":("correlation","locality","anisotropy","amplitude"),
         "phase_semantic":("semantic","correlation"),"gain":("gate_strength","amplitude")}


def input_features(d,keys,ids):
    return np.concatenate([d[k][:,ids].mean(1,dtype=np.float64) for k in keys],1)


def normalized(x,center,scale):
    return np.clip((x-center)/scale,-8.,8.)/np.sqrt(x.shape[1])


def anchor(d,ids,bias):
    z=d["logits"][:,ids].astype(np.float64)
    w=np.full(len(ids),.5/(len(ids)-1)) if len(ids)>1 else np.ones(1)
    w[0]=.5 if len(ids)>1 else 1.
    p=np.einsum("nvc,v->nc",softmax(z,axis=2),w)
    return np.log(p.clip(1e-12))+bias


def fit(x,z,y,penalty,balance):
    class_mass=np.bincount(y)[y].astype(float)**-balance
    class_mass/=class_mass.sum()
    ids=np.arange(len(y))
    labels=np.eye(3)[y]
    d=x.shape[1]
    def objective(v):
        w,b=v[:-3].reshape(d,3),v[-3:]
        scores=z+x@w+b
        logp=scores-logsumexp(scores,axis=1,keepdims=True)
        err=(np.exp(logp)-labels)*class_mass[:,None]
        nll=-np.sum(logp[ids,y]*class_mass)+.5*penalty*np.sum(w*w)+.035*np.sum(b*b)
        return nll,np.r_[(x.T@err+penalty*w).flatten(),err.sum(0)+.07*b]
    opt=minimize(objective,np.zeros(d*3+3),jac=True,method="L-BFGS-B",options={"gtol":1e-5,"maxiter":400})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x[:-3].reshape(d,3),opt.x[-3:]


def predict(bank,row,head):
    ids=GROUPS[row["views"]]
    x=normalized(input_features(bank,row["keys"],ids),head["center"],head["scale"])
    z=anchor(bank,ids,np.asarray(row["bias"]))
    return softmax(row["anchor"]*z+x@head["weights"]+head["intercept"],axis=1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    root=Path("runs/followup/evidence")/str(a.seed)
    bias=np.asarray(json.loads((root/"source.json").read_text())["prior_bias"])
    data={}
    for split in ("train","val","test"):
        with np.load(root/f"{split}.npz") as f:
            data[split]={k:f[k] for k in f.files}
    train=data["train"]
    rows=[]
    for name,train_group in itertools.product(SOURCES,("native","quartet")):
        keys=SOURCES[name]
        ids=GROUPS[train_group]
        x=input_features(train,keys,ids)
        center=x.mean(0)
        scale=x.std(0).clip(.015)
        x=normalized(x,center,scale)
        z=anchor(train,ids,bias)
        for prior,penalty,balance in itertools.product((0.,1.),(.012,.08,.40),(0.,.65)):
            w,b=fit(x,z*prior,train["labels"],penalty,balance)
            dest=a.out/f"{a.seed}_{name}_{train_group}_{prior:g}_{penalty:g}_{balance:g}.npz"
            head={"center":center,"scale":scale,"weights":w,"intercept":b}
            np.savez_compressed(dest,**head)
            for view in GROUPS:
                row={"seed":a.seed,"source":name,"train_views":train_group,"views":view,
                     "keys":keys,"anchor":prior,"penalty":penalty,"balance":balance,
                     "bias":bias.tolist(),"head":str(dest)}
                for split in ("val","test"):
                    row[split]=small(data[split]["labels"],predict(data[split],row,head))
                rows.append(row)
        print(a.seed,name,train_group,flush=True)
    write_json(a.out/f"{a.seed}.json",rows)


if __name__=="__main__":
    main()
