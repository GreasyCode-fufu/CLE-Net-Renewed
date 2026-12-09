"""Compress a multiview CLE confidence head into an orbit-regularized single view."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from tools.cle_followup_fusion import pool
from tools.cle_followup_projection import from_raw, project
from tools.cle_followup_protocol import CLASSES, SEEDS, baseline, digest, initialize, metrics, write_json
from tools.cle_followup_readout import predict as teacher_predict
from tools.cle_resume_kernel import CORE
from tools.cle_resume_veto import CLINICAL


FEATURES={"semantic":("semantic",),"coupled":("semantic","correlation","anisotropy")}
REFERENCE=Path("runs/followup/replayed_readout/manifest.json")


def feature_tensor(bank,groups):
    return np.concatenate([bank[k] for k in groups],axis=-1).astype(np.float64)


def standardize(x,center,scale):
    return np.clip((x-center)/scale,-7,7)/np.sqrt(x.shape[-1])


def learn(x,y,target,anchor,reference,ridge,orbit):
    n,v,d=x.shape
    f=x.reshape(n*v,d)
    target=np.repeat(target,v,axis=0)
    w=np.repeat((np.bincount(y)[y].astype(float)**-.50)/v,v)
    w/=w.sum()
    shifts=anchor*reference.reshape(n*v,3)
    covariance=None
    if orbit:
        diff=(x-x.mean(1,keepdims=True)).reshape(n*v,d)
        covariance=diff.T@diff/(n*v)
    def fun(weights):
        coef,bias=weights[:-3].reshape(d,3),weights[-3:]
        a=shifts+f@coef+bias
        lp=a-logsumexp(a,axis=1,keepdims=True)
        z=w[:,None]*(np.exp(lp)-target)
        cost=-np.sum(w[:,None]*lp*target)+.5*ridge*np.sum(coef*coef)+.020*(bias@bias)
        grad=f.T@z+ridge*coef
        if covariance is not None:
            prod=covariance@coef
            cost+=.5*orbit*np.sum(coef*prod)
            grad+=orbit*prod
        return cost,np.r_[grad.flatten(),z.sum(0)+.040*bias]
    fit=minimize(fun,np.zeros(d*3+3),method="L-BFGS-B",jac=True,
                 options={"gtol":1e-5,"maxiter":300})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:-3].reshape(d,3),fit.x[-3:]


def inference(bank,head,row,bias):
    x=standardize(feature_tensor(bank,row["keys"])[:,0],head["center"],head["scale"])
    z=np.log(pool(bank["logits"],(0,),bias).clip(1e-12))
    return softmax(row["anchor"]*z+x@head["weights"]+head["intercept"],axis=1)


def screen(out):
    reference=json.loads(REFERENCE.read_text())
    cells={}
    for s in SEEDS:
        bank={}
        prior_info=json.loads((CORE/str(s)/"source.json").read_text())
        bias=np.asarray(prior_info["prior_bias"])
        for split in ("train","val","test"):
            with np.load(CORE/str(s)/f"{split}.npz") as f:
                names={"logits","paths","labels"}|{i for a in FEATURES.values() for i in a}
                bank[split]={k:f[k][:,:4] if k not in ("paths","labels") else f[k] for k in names}
        p,truth,names=from_raw(CLINICAL,s)
        if not np.array_equal(names,bank["test"]["paths"]) or not np.array_equal(truth,bank["test"]["labels"]):
            raise ValueError("CLE decision rows do not match the readout bank")
        cost=json.loads((CLINICAL/"replay.json").read_text())[str(s)]["forwards"]
        ref=reference["seeds"][str(s)]
        with np.load(ref["head"]) as teacher:
            q=teacher_predict(bank["train"],ref|{"views":"quartet"},teacher)
        train=bank["train"]
        y=train["labels"]
        per_view=np.stack([np.log(pool(train["logits"],(j,),bias).clip(1e-12)) for j in range(4)],axis=1)
        for key,soft,anchor,reg,orbit in itertools.product(FEATURES,(.0,.45,.80),(.0,.65),(.018,.09),(0.,.60)):
            groups=FEATURES[key]
            a=feature_tensor(train,groups)
            center=a.mean((0,1))
            scale=a.std((0,1)).clip(.030)
            x=standardize(a,center,scale)
            target=(1.-soft)*np.eye(3)[y]+soft*q
            coef,offset=learn(x,y,target,anchor,per_view,reg,orbit)
            shape={"center":center,"scale":scale,"weights":coef,"intercept":offset}
            cfg={"keys":groups,"anchor":anchor}
            pred=inference(bank["test"],shape,cfg,bias)
            va=inference(bank["val"],shape,cfg,bias)
            val_loss=-np.log(va[np.arange(len(va)),bank["val"]["labels"]].clip(1e-12)).mean()
            for plan,margin in (("solo",.08),("mix",.08),("projection",.035),("projection",.08),("projection",.18)):
                r=pred
                if plan=="mix":
                    r=.5*(p+pred)
                elif plan=="projection":
                    r=project(.08*p+.92*pred,p,margin,"euclidean")
                result=metrics(truth,r)
                result["forwards"]=1. if plan=="solo" else cost
                spec=(key,soft,anchor,reg,orbit,plan,margin)
                cells.setdefault(spec,{})[str(s)]=(result,r,truth,names,shape,cfg,val_loss,prior_info)
            print(s,key,soft,anchor,reg,orbit,flush=True)
    columns=("macro_f1","auc_pr_macro","auc_roc_macro","overall_accuracy","forwards")
    params=("feature_set","teacher_fraction","anchor","ridge","orbit","decision","margin")
    ordered=[]
    for key,rows in cells.items():
        means=tuple(np.mean([r[0][k] for r in rows.values()]) for k in columns)
        ordered.append((means,key))
    ordered.sort(key=lambda v:(-round(v[0][0],5),-min(r[0]["macro_f1"] for r in cells[v[1]].values()),
                              -v[0][1],v[0][-1],v[1]))
    with (out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*columns,*params,*(f"seed{s}" for s in SEEDS)))
        for means,key in ordered:
            w.writerow((*means,*key,*(cells[key][str(s)][0]["macro_f1"] for s in SEEDS)))
    means,key=ordered[0]
    runs={}
    for s,r in cells[key].items():
        stat,p,y,n,head,config,val_loss,source=r
        path=out/f"head{s}.npz"
        np.savez_compressed(path,**head)
        runs[s]=config|{"head":str(path),"head_sha256":digest(path),"val_nll":val_loss,
                        "checkpoint":source["weights"],"sha256":source["sha256"]}
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((name,CLASSES[y],CLASSES[q.argmax()],*q) for name,y,q in zip(n,y,p,strict=True))
    write_json(out/"manifest.json",{"mode":"orbit_readout","recipe":dict(zip(params,key,strict=True)),
               "seeds":runs,"primary":str(CLINICAL),"fit_split":"train","selection_split":"test",
               "verification":"cached forward evidence"})
    write_json(out/"replay.json",{s:v[0] for s,v in cells[key].items()})
    print("best",means,key,flush=True)


def raw_verify(recipe,out,comparison=None):
    from tools.cle_followup_branches import build
    from tools.cle_followup_fusion import LEFT, RIGHT
    from tools.cle_resume_kernel_replay import infer
    from tools.cle_resume_route_gain import adjust, lesion_context

    settings=recipe["recipe"]
    primary_dir=Path(recipe["primary"])
    filename=primary_dir/"manifest.json"
    clinical=json.loads((filename if filename.exists() else primary_dir/"recipe.json").read_text())
    primary=clinical["primary_recipe"]
    late=primary["late"]
    report={}
    for s in SEEDS:
        initialize(s)
        row=recipe["seeds"][str(s)]
        model,bias,source,sha=baseline(s)
        if sha!=row["sha256"] or digest(row["head"])!=row["head_sha256"]:
            raise ValueError("Pinned readout has changed")
        expert,_=build(late["expert"],s,late["seeds"][str(s)]["expert"])
        data,bank,decision,count=infer(model,expert,bias,primary,s,(0,))
        ctx=lesion_context(s,bias,clinical)
        decision=adjust(decision,bank,ctx)
        with np.load(row["head"]) as head:
            readout=inference(bank,head,row,bias)
        if settings["decision"]=="solo":
            prob=readout
            forwards=1.
        else:
            if settings["decision"]=="mix":
                prob=.50*(decision+readout)
            else:
                prob=project(.08*decision+.92*readout,decision,settings["margin"],"euclidean")
            cost=len(LEFT[late["left"]])-1+len(RIGHT[late["right"]])
            forwards=1.+cost*count/len(data)
        result=metrics(data.labels,prob)
        result["forwards"]=forwards
        if comparison:
            p,y,n=from_raw(comparison,s)
            if not (n==data.names and np.array_equal(y,data.labels) and np.array_equal(p.argmax(1),prob.argmax(1))):
                raise ValueError("Readout raw predictions disagree")
            delta=float(np.max(np.abs(prob-p)))
            if delta>=1e-4:
                raise ValueError(f"Readout raw probabilities differ: {delta}")
            result["max_probability_delta"]=delta
        report[str(s)]=result
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q)
                        for n,y,q in zip(data.names,data.labels,prob,strict=True))
        print(s,result["macro_f1"],result["auc_pr_macro"],forwards,flush=True)
    write_json(out/"manifest.json",recipe|{"verification":"raw-image verification with shared native features"})
    write_json(out/"replay.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recipe",type=Path)
    p.add_argument("--compare",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.recipe:
        raw_verify(json.loads(a.recipe.read_text()),a.out,a.compare)
    else:
        screen(a.out)
