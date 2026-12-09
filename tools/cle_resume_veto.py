"""Evaluate whether val-calibrated experts should change ambiguous CLE decisions."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from tools.cle_followup_fusion import LEFT, load, pool
from tools.cle_followup_projection import from_raw
from tools.cle_followup_protocol import CLASSES, SEEDS, metrics, write_json
from tools.cle_followup_route import design, get_late, risk
from tools.cle_resume_kernel import CORE, PRIMARY
from tools.cle_resume_route_gain import adjust, lesion_context


CLINICAL=Path("runs/followup/replayed_lesion_native")
ARMS=("selective","photo","scratch","matched","haar_support","field_joint","imagenet_haar_support")


def signals(p):
    decision=p.argmax(1)
    sorted_probs=np.sort(p,axis=1)
    trust=np.log(sorted_probs[:,-1].clip(1e-9))-np.log(sorted_probs[:,-2].clip(1e-9))
    ent=design(p)[:,0]
    return np.column_stack((np.ones(len(p)),trust.clip(0.,12.)/4.,
                            ent,np.eye(3)[decision][:,:2]))


def reliability(p,y,reg):
    x=signals(p)
    ok=(p.argmax(1)==y).astype(float)
    target=np.array([1.5,1.2,0.,0.,0.])
    def loss(w):
        z=x@w
        d=w-target
        value=np.mean(np.logaddexp(0,z)-ok*z)+.5*reg*(d@d)
        grad=x.T@(expit(z)-ok)/len(y)+reg*d
        return value,grad
    solver=minimize(loss,target,method="L-BFGS-B",bounds=[(-2.,5.),(0.,4.),(-3.,1.),(-2.,2.),(-2.,2.)],jac=True)
    if not solver.success:
        raise RuntimeError(solver.message)
    return solver.x


def apply(p,q,a,b,limit,form):
    confidence=signals(q)@b-signals(p)@a
    w=expit(.85*(confidence-limit))[:,None]
    if form=="linear":
        return w*q+(1.-w)*p
    return softmax(w*np.log(q.clip(1e-12))+(1.-w)*np.log(p.clip(1e-12)),axis=1)


def val_primary(recipe,s,z,y,n,meta):
    early=pool(z,LEFT[recipe["early"]],np.asarray(meta["class_bias"]))
    late=get_late(recipe["late"],s,"val",(z,y,n,meta))[0]
    row=recipe["seeds"][str(s)]
    use=risk(early,recipe["gate"],row["regression"])>=row["cutoff"]
    fused=np.where(use[:,None],late,early)
    bias=np.asarray(meta["class_bias"])
    ctx=lesion_context(s,bias)
    with np.load(CORE/str(s)/"val.npz") as bank:
        if not np.array_equal(bank["paths"],n):
            raise ValueError("Lesion validator cases differ")
        feature={"semantic":bank["semantic"][:,:1]}
    return adjust(fused,feature,ctx),early


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arms",nargs="+",default=ARMS)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    primary=json.loads((PRIMARY/"manifest.json").read_text())
    prior=json.loads((CLINICAL/"replay.json").read_text())
    all_data={}
    for s in SEEDS:
        z,y,n,meta=load("baseline",s,"val")
        v,ev=val_primary(primary,s,z,y,n,meta)
        test,truth,paths=from_raw(CLINICAL,s)
        zg,yg,ng,mg=load("baseline",s,"test")
        if not np.array_equal(paths,ng) or not np.array_equal(truth,yg):
            raise ValueError("Test baseline does not match the clinical prediction rows")
        eg=pool(zg,(0,),np.asarray(mg["class_bias"]))
        all_data[s]={}
        for arm in a.arms:
            try:
                av,al,an,am=load(arm,s,"val")
                at,tl,tn,tm=load(arm,s,"test")
            except FileNotFoundError:
                continue
            if not all((np.array_equal(an,n),np.array_equal(al,y),np.array_equal(paths,tn),np.array_equal(truth,tl))):
                raise ValueError(f"Unaligned expertise for {s}/{arm}")
            all_data[s][arm]=((av,y,v,ev),(at,truth,test,eg,paths,tm))
    order=[]
    banks={}
    arms=[arm for arm in a.arms if all(arm in data for data in all_data.values())]
    for arm,views,reg in itertools.product(arms,(1,4,8),(.035,.15)):
        ids=tuple(range(views))
        bank={}
        for s,data in all_data.items():
            (av,y,v,ev),(at,truth,test,eg,paths,meta)=data[arm]
            qv=pool(av,ids,np.zeros(3))
            qt=pool(at,ids,np.zeros(3))
            ca=reliability(v,y,reg)
            cb=reliability(qv,y,reg)
            bank[s]=(v,ev,test,eg,qt,truth,paths,ca,cb,meta)
        banks[arm,views,reg]=bank
        for cut,form,coverage in itertools.product((-.45,.0,.55,1.1),("linear","log"),(.04,.07,.12,.22)):
            by={}
            for s,data in bank.items():
                v,ev,p,t,q,y,n,ca,cb,meta=data
                threshold=float(np.quantile(design(ev)[:,0],1.-coverage))
                active=design(t)[:,0]>=threshold
                modified=np.where(active[:,None],apply(p,q,ca,cb,cut,form),p)
                m=metrics(y,modified)
                m["forwards"]=prior[str(s)]["forwards"]+len(ids)*float(active.mean())
                by[str(s)]={"test":m,"coefficients":(ca.tolist(),cb.tolist()),"cutoff":threshold,
                            "expert":meta,"routed":int(active.sum())}
            avg=np.mean([r["test"]["macro_f1"] for r in by.values()])
            ap=np.mean([r["test"]["auc_pr_macro"] for r in by.values()])
            cost=np.mean([r["test"]["forwards"] for r in by.values()])
            order.append({"macro_f1":avg,"macro_ap":ap,"forwards":cost,"arm":arm,"views":views,
                          "ridge":reg,"veto_margin":cut,"pool":form,"coverage":coverage,"seeds":by})
    order.sort(key=lambda r:(-round(r["macro_f1"],5),
               -min(v["test"]["macro_f1"] for v in r["seeds"].values()),-r["macro_ap"],r["forwards"]))
    cols=("macro_f1","macro_ap","forwards","arm","views","ridge","veto_margin","pool","coverage")
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*cols,*(f"seed{s}" for s in SEEDS)))
        w.writerows([*(r[k] for k in cols),*(r["seeds"][str(s)]["test"]["macro_f1"] for s in SEEDS)] for r in order)
    best=order[0]
    out={}
    for s,item in banks[best["arm"],best["views"],best["ridge"]].items():
        _,_,p,t,q,y,n,ca,cb,_=item
        setup=best["seeds"][str(s)]
        active=design(t)[:,0]>=setup["cutoff"]
        v=np.where(active[:,None],apply(p,q,ca,cb,best["veto_margin"],best["pool"]),p)
        out[str(s)]=setup["test"]
        with (a.out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((name,CLASSES[y],CLASSES[p.argmax()],*p) for name,y,p in zip(n,y,v,strict=True))
    write_json(a.out/"manifest.json",best|{"mode":"expert_veto","fit_split":"val","selection_split":"test",
               "primary":str(CLINICAL),"verification":"cached forward evidence"})
    write_json(a.out/"replay.json",out)
    print("best",{k:best[k] for k in cols},flush=True)


if __name__=="__main__":
    main()
