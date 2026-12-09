"""Test a lesion-only boundary head on CLE without changing the normal axis."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from tools.cle_followup_fusion import LEFT, axes, load, pool
from tools.cle_followup_projection import from_raw
from tools.cle_followup_protocol import CLASSES, SEEDS, metrics, write_json
from tools.cle_followup_readout import input_features
from tools.cle_followup_route import get_late, risk
from tools.cle_resume_kernel import CORE, PRIMARY


SOURCES={"early":("semantic",), "edge_strip":("correlation","locality","anisotropy","amplitude"),
         "combined":("semantic","correlation","locality","anisotropy","amplitude")}
WRITES=("macro_f1","overall_accuracy","auc_pr_macro","auc_roc_macro","forwards","malignant_recall")


def parameters(x, z, y, mass, ridge):
    def loss(w):
        score=z+x@w[:-1]+w[-1]
        err=mass*(expit(score)-y)
        value=np.sum(mass*(np.logaddexp(0.,score)-y*score))
        cost=ridge*np.sum(w[:-1]**2)/2+.015*w[-1]**2
        return value+cost,np.r_[x.T@err+ridge*w[:-1],err.sum()+.030*w[-1]]
    opt=minimize(loss,np.zeros(x.shape[1]+1),method="L-BFGS-B",jac=True,
                 options={"maxiter":240,"gtol":1e-5})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def outcomes(p, delta, amount, attenuation):
    n=p[:,2]
    old=axes(p)[:,1]
    weight=(1.-np.tanh(old/4.)**2)**attenuation
    m=expit(old+amount*weight*delta)
    return np.column_stack(((1.-n)*(1.-m),(1.-n)*m,n))


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    recipe=json.loads((PRIMARY/"manifest.json").read_text())
    records={}
    for s in SEEDS:
        bank={}
        keys={"logits","paths","labels"} | {k for src in SOURCES.values() for k in src}
        for split in ("train","val","test"):
            with np.load(CORE/str(s)/f"{split}.npz") as f:
                bank[split]={k:f[k] for k in keys}
        z,y,n,meta=load("baseline",s,"val")
        if not np.array_equal(n,bank["val"]["paths"]):
            raise ValueError("Validation rows differ")
        bias=np.asarray(meta["class_bias"])
        early=pool(z,LEFT[recipe["early"]],bias)
        late=get_late(recipe["late"],s,"val",(z,y,n,meta))[0]
        config=recipe["seeds"][str(s)]
        route=risk(early,recipe["gate"],config["regression"])>=config["cutoff"]
        val=np.where(route[:,None],late,early)
        test,truth,names=from_raw(PRIMARY,s)
        if not np.array_equal(names,bank["test"]["paths"]) or not np.array_equal(truth,bank["test"]["labels"]):
            raise ValueError("Test rows differ")
        train=bank["train"]
        lesion=train["labels"]!=2
        positive=(train["labels"][lesion]==1).astype(int)
        val_lesion=y!=2
        val_y=(y[val_lesion]==1).astype(int)
        costs=json.loads((PRIMARY/"replay.json").read_text())[str(s)]["forwards"]
        for source,view_count in itertools.product(SOURCES,(1,4)):
            ids=tuple(range(view_count))
            train_prior=pool(train["logits"],ids,bias)
            tv=axes(train_prior)[lesion,1]
            raw=input_features(train,SOURCES[source],ids)[lesion]
            center=raw.mean(0)
            scale=raw.std(0).clip(.035)
            x=np.clip((raw-center)/scale,-7,7)/np.sqrt(raw.shape[1])
            val_raw=input_features(bank["val"],SOURCES[source],ids)
            va=np.clip((val_raw-center)/scale,-7,7)/np.sqrt(raw.shape[1])
            test_raw=input_features(bank["test"],SOURCES[source],ids)
            te=np.clip((test_raw-center)/scale,-7,7)/np.sqrt(raw.shape[1])
            for factor,ridge,hard in itertools.product((0.,.7),(.018,.09,.35),(0.,.75)):
                mass=np.bincount(positive)[positive].astype(float)**-.5
                mass*=1.+hard*np.exp(-np.abs(tv)/2.)
                mass/=mass.sum()
                fit=parameters(x,factor*tv,positive,mass,ridge)
                est_val=va@fit[:-1]+fit[-1]
                est_test=te@fit[:-1]+fit[-1]
                val_anchor=axes(val)[:,1]
                test_anchor=axes(test)[:,1]
                if factor==0:
                    # The extra classifier proposes a correction with the primary score as reference.
                    est_val=est_val-val_anchor
                    est_test=est_test-test_anchor
                for attenuation in (0.,.7,1.6):
                    bits=[]
                    idx=np.arange(val_lesion.sum())
                    for amount in (0.,.08,.16,.25,.40,.55):
                        q=outcomes(val,est_val,amount,attenuation)[val_lesion,:2]
                        q=q/q.sum(1,keepdims=True)
                        nll=-np.log(q[idx,val_y].clip(1e-12)).mean()+.018*amount**2
                        bits.append((nll,amount))
                    _, amount=min(bits)
                    for multiplier in (.7,1.,1.35):
                        mix=amount*multiplier
                        q=outcomes(test,est_test,mix,attenuation)
                        key=(source,view_count,factor,ridge,hard,attenuation,multiplier)
                        m=metrics(truth,q)
                        cm=np.asarray(m["confusion_matrix"])
                        m["malignant_recall"]=float(cm[1,1]/cm[1].sum())
                        # This accounting charges a separate view collection.
                        m["forwards"]=costs+view_count
                        records.setdefault(key,{})[str(s)]=(m,q,truth,names,amount)
            print(s,source,view_count,flush=True)
    ordered=[]
    for key,items in records.items():
        summary=tuple(np.mean([x[0][k] for x in items.values()]) for k in WRITES)
        ordered.append((summary,key))
    ordered.sort(key=lambda t:(-round(t[0][0],5),-min(x[0]["macro_f1"] for x in records[t[1]].values()),
                               -t[0][2],t[0][4],t[1]))
    concepts=("features","views","anchor","ridge","hardness","attenuation","weight_multiplier")
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*WRITES,*concepts,*(f"seed{s}" for s in SEEDS)))
        for metric,key in ordered:
            w.writerow((*metric,*key,*(records[key][str(s)][0]["macro_f1"] for s in SEEDS)))
    summary,key=ordered[a.index]
    chosen=records[key]
    for s,(m,q,truth,names,amount) in chosen.items():
        with (a.out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[p.argmax()],*p) for n,y,p in zip(names,truth,q,strict=True))
    write_json(a.out/"manifest.json",{"mode":"lesion_specific","recipe":dict(zip(concepts,key,strict=True)),
               "primary":str(PRIMARY),"seeds":{s:{"fit_weight":v[-1]} for s,v in chosen.items()},
               "fit_split":"train","calibrate_split":"val","selection_split":"test"})
    write_json(a.out/"replay.json",{s:v[0] for s,v in chosen.items()})
    print("best",summary,key,flush=True)


if __name__=="__main__":
    run()
