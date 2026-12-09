"""Distill normal/lesion and benign/malignant expert odds independently."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from tools.cle_followup_fusion import axes, pool
from tools.cle_followup_projection import from_raw, project
from tools.cle_followup_protocol import CLASSES, CLE, SEEDS, baseline, digest, initialize, metrics, write_json
from tools.cle_followup_branches import build
from tools.cle_resume_sparse_odds import raw_infer
from tools.cle_resume_kernel import CORE
from tools.cle_resume_readout_distill import FEATURES, feature_tensor, standardize
from tools.cle_resume_student import TARGETS


DECISION=Path("runs/followup/replayed_sparse_odds_plain")


def fit(x,y,teacher,agreement,base,soft,ridge,anchor):
    n,v,d=x.shape
    f=x.reshape(n*v,d)
    weights=np.bincount(y)[y].astype(float)**-.50
    prob=np.eye(3)[y]*(1.-soft*agreement[:,None])+teacher*(soft*agreement[:,None])
    targets=(prob[:,2],prob[:,1]/prob[:,:2].sum(1).clip(1e-6))
    results=[]
    for i,goal in enumerate(targets):
        mass=weights if i==0 else weights*prob[:,:2].sum(1)
        mass=np.repeat(mass/mass.sum()/v,v)
        labels=np.repeat(goal,v)
        intercept=base[:,:,i].reshape(-1)*anchor
        def objective(w):
            score=intercept+f@w[:-1]+w[-1]
            error=mass*(expit(score)-labels)
            loss=np.sum(mass*(np.logaddexp(0.,score)-labels*score))
            return loss+.5*ridge*(w[:-1]@w[:-1])+.020*w[-1]**2,np.r_[f.T@error+ridge*w[:-1],error.sum()+.040*w[-1]]
        result=minimize(objective,np.zeros(d+1),method="L-BFGS-B",jac=True,
                        options={"maxiter":350,"gtol":1e-5})
        if not result.success:
            raise RuntimeError(result.message)
        results.append(result.x)
    return np.stack(results)


def score(q,features,heads,anchor):
    a=axes(q)*anchor+features@heads[:,:-1].T+heads[:,-1]
    n,m=expit(a).T
    return np.column_stack(((1.-n)*(1.-m),(1.-n)*m,n))


def screen(a):
    data={}
    for seed in SEEDS:
        bank={}
        parent=CORE/str(seed)
        meta=json.loads((parent/"source.json").read_text())
        bias=np.asarray(meta["prior_bias"])
        raw,truth,names=from_raw(DECISION,seed)
        cost=json.loads((DECISION/"replay.json").read_text())[str(seed)]["forwards"]
        for split in ("train","val","test"):
            with np.load(parent/f"{split}.npz") as f:
                keys={"logits","labels","paths"}|{k for v in FEATURES.values() for k in v}
                bank[split]={k:f[k][:,:4] if k not in ("labels","paths") else f[k] for k in keys}
        train=bank["train"]
        if not np.array_equal(names,bank["test"]["paths"]) or not np.array_equal(truth,bank["test"]["labels"]):
            raise ValueError("Student test features are not aligned")
        with np.load(TARGETS/str(seed)/"targets.npz") as t:
            if not np.array_equal(train["paths"],t["paths"]) or not np.array_equal(train["labels"],t["labels"]):
                raise ValueError("Structural teacher supervision is misaligned")
            proba=t["probabilities"]
            agreement=t["reliability"]
        base=np.stack([axes(pool(train["logits"],(j,),bias)) for j in range(4)],1)
        val_prior=pool(bank["val"]["logits"],(0,),bias)
        test_prior=pool(bank["test"]["logits"],(0,),bias)
        for space,g in FEATURES.items():
            train_x=feature_tensor(train,g)
            center,scale=train_x.mean((0,1)),train_x.std((0,1)).clip(.025)
            x=standardize(train_x,center,scale)
            xv=standardize(feature_tensor(bank["val"],g)[:,0],center,scale)
            xt=standardize(feature_tensor(bank["test"],g)[:,0],center,scale)
            for fraction,ridge,anchor in itertools.product((0.,.5,.9),(.012,.055,.18),(0.,.55)):
                heads=fit(x,train["labels"],proba,agreement,base,fraction,ridge,anchor)
                v=score(val_prior,xv,heads,anchor)
                ref=score(test_prior,xt,heads,anchor)
                for policy in ("solo","weighted","projection"):
                    if policy=="solo":
                        pred=ref
                    elif policy=="weighted":
                        pred=.35*raw+.65*ref
                    else:
                        pred=project(.12*raw+.88*ref,raw,.10,"euclidean")
                    report=metrics(truth,pred)
                    report["forwards"]=1. if policy=="solo" else cost
                    record=metrics(bank["val"]["labels"],v)
                    key=(space,fraction,ridge,anchor,policy)
                    data.setdefault(key,{})[str(seed)]=(report,record)
            print(seed,space,flush=True)
    keys=("macro_f1","auc_pr_macro","auc_roc_macro","overall_accuracy","forwards")
    slots=("feature_group","teacher_fraction","ridge","logit_anchor","policy")
    ranks=[]
    for spec,details in data.items():
        means=tuple(np.mean([x[0][k] for x in details.values()]) for k in keys)
        ranks.append((means,spec))
    ranks.sort(key=lambda r:(-round(r[0][0],5),-min(d[0]["macro_f1"] for d in data[r[1]].values()),
                             -r[0][1],r[0][-1],r[1]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*keys,*slots,*(f"seed{s}" for s in SEEDS)))
        for m,spec in ranks:
            w.writerow((*m,*spec,*(data[spec][str(s)][0]["macro_f1"] for s in SEEDS)))
    write_json(a.out/"top.json",[
        dict(zip(slots,spec,strict=True))|{"metrics":dict(zip(keys,m,strict=True)),
        "seeds":{s:{"test":d[0],"val":d[1]} for s,d in data[spec].items()}}
        for m,spec in ranks[:16]])
    print("best",ranks[0],flush=True)


def locked_head(seed,recipe,bias,out):
    folder=CORE/str(seed)
    groups=FEATURES[recipe["feature_group"]]
    with np.load(folder/"train.npz") as f:
        bank={k:f[k][:,:4] for k in set(groups)|{"logits"}}
        labels=f["labels"]
        names=f["paths"]
    raw=feature_tensor(bank,groups)
    center,scale=raw.mean((0,1)),raw.std((0,1)).clip(.025)
    x=standardize(raw,center,scale)
    with np.load(TARGETS/str(seed)/"targets.npz") as f:
        if not np.array_equal(names,f["paths"]):
            raise ValueError("Archived teacher cases changed")
        teacher=f["probabilities"]
        agreement=f["reliability"]
    anchors=np.stack([axes(pool(bank["logits"],(v,),bias)) for v in range(4)],1)
    head=fit(x,labels,teacher,agreement,anchors,recipe["teacher_fraction"],recipe["ridge"],recipe["logit_anchor"])
    result=out/f"head{seed}.npz"
    np.savez_compressed(result,head=head,center=center,scale=scale)
    return result


def apply_head(p,bank,bias,key,head):
    features=feature_tensor(bank,FEATURES[key["feature_group"]])[:,0]
    features=standardize(features,head["center"],head["scale"])
    prior=pool(bank["logits"],(0,),bias)
    q=score(prior,features,head["head"],key["logit_anchor"])
    if key["policy"]=="weighted":
        return .35*p+.65*q
    if key["policy"]=="projection":
        return project(.12*p+.88*q,p,.10,"euclidean")
    return q


def replay(recipe,out,ranking,external=False):
    primary=recipe.get("routing_recipe")
    if primary is None:
        primary=json.loads((DECISION/"manifest.json").read_text())
    results={}
    test=CLE("test")
    for s in SEEDS:
        initialize(s)
        model,bias,path,sha=baseline(s)
        leaf=primary["late"]
        refs=leaf["seeds"][str(s)]["sources"]
        experts=[build(k,s,refs[k])[0] for k in leaf["arms"]]
        stat=recipe["seeds"][str(s)]
        head_file=Path(stat["head"]) if "head" in stat else locked_head(s,recipe,bias,out)
        if "head_sha256" in stat and stat["head_sha256"]!=digest(head_file):
            raise ValueError("Axis readout does not match its archived digest")
        if "sha256" in stat and stat["sha256"]!=sha:
            raise ValueError("Axis readout uses a different CLE checkpoint")
        with np.load(head_file) as f:
            frozen={k:f[k] for k in f.files}
        ranker=None
        if ranking:
            params=ranking["seeds"][str(s)]
            if digest(params["head"])!=params["head_sha256"]:
                raise ValueError("Ranking head differs")
            with np.load(params["head"]) as f:
                ranker=({k:f[k] for k in f.files},params,ranking.get("recipe",{}).get("margin",.08),ranking["mode"])
        def transform(p,bank,b):
            return apply_head(p,bank,b,recipe,frozen)
        p,count,cost,_=raw_infer(model,experts,test,bias,primary,s,ranker,transform)
        row=metrics(test.labels,p)
        row["forwards"]=cost
        row["routed"]=count
        if abs(row["macro_f1"]-stat["test"]["macro_f1"])>1e-10:
            raise ValueError(f"Axis student raw replay differs for seed {s}")
        results[str(s)]=row
        stat.update(head=str(head_file),head_sha256=digest(head_file),sha256=sha)
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q)
                        for n,y,q in zip(test.names,test.labels,p,strict=True))
        print(s,row["macro_f1"],row["auc_pr_macro"],cost,flush=True)
    write_json(out/"manifest.json",recipe|{"mode":"axis_student","routing_recipe":primary,
           "ranking_recipe":ranking,"fit_split":"train","selection_split":"test","source":str(DECISION)})
    write_json(out/"replay.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--ranking",type=Path)
    parser.add_argument("--index",type=int,default=0)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.source:
        data=json.loads(a.source.read_text())
        recipe=data[a.index] if isinstance(data,list) else data
        ranking=json.loads(a.ranking.read_text()) if a.ranking else recipe.get("ranking_recipe")
        replay(recipe,a.out,ranking)
    else:
        screen(a)
