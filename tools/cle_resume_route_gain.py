"""Use EGB and SCG reliability to route CLE views by predicted loss reduction."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.cle_followup_branches import build
from tools.cle_followup_evidence import EvidenceReader
from tools.cle_followup_fusion import LEFT, RIGHT, apply, axes, load, pool
from tools.cle_followup_protocol import CLASSES, CLE, SEEDS, baseline, initialize, metrics, write_json
from tools.cle_followup_route import design, get_late
from tools.cle_followup_route_replay import batch
from tools.cle_followup_screen import small
from tools.cle_resume_kernel import CORE, PRIMARY
from tools.cle_resume_lesion import SOURCES, outcomes
from tools.cle_resume_lesion_replay import parameters_for
from tools.cle_followup_readout import input_features


def evidence_features(p, bank, style):
    uncertainty=design(p)
    common=[uncertainty,np.abs(axes(p)).clip(0.,10.),p[:,2:3]]
    if style=="module":
        for name in ("correlation","locality","anisotropy","amplitude","gate_strength"):
            v=bank[name][:,0]
            for sl in (slice(0,384),slice(384,None)):
                a=v[:,sl].astype(float)
                common.extend((a.mean(1,keepdims=True),a.std(1,keepdims=True)))
    return np.column_stack(common)


def fit(x,p,q,y,route_style,penalty):
    center=x.mean(0)
    scale=x.std(0).clip(.012)
    features=np.clip((x-center)/scale,-4.,4.)
    i=np.arange(len(y))
    target=np.log(q[i,y].clip(1e-8))-np.log(p[i,y].clip(1e-8))
    target=target.clip(-1.8,1.8)
    if route_style=="error_reduction":
        scores=(q.argmax(1)==y).astype(float)-(p.argmax(1)==y).astype(float)
        target=.50*target+.50*scores
    target-=target.mean()
    w=np.linalg.solve(features.T@features/len(x)+penalty*np.eye(x.shape[1]),features.T@target/len(x))
    return center,scale,w


def score(p,x,params,extent):
    center,scale,w=np.asarray(params)
    gain=np.clip((x-center)/scale,-4.,4.)@w
    return design(p)[:,0]+extent*gain


def lesion_context(seed,bias,data=None):
    if data is None:
        file=Path("runs/followup/replayed_lesion_native/manifest.json")
        data=json.loads(file.read_text())
    spec=data["recipe"]
    setup=data["seeds"][str(seed)]
    if "head" in setup:
        from tools.cle_followup_protocol import digest

        if digest(setup["head"])!=setup["head_sha256"]:
            raise ValueError("Frozen lesion head changed")
        with np.load(setup["head"]) as head:
            center,scale,coef=(head[k] for k in ("center","scale","coef"))
    else:
        center,scale,coef,sha=parameters_for(seed,spec,bias)
        if sha!=setup["train_sha256"]:
            raise ValueError("Pinned lesion training features changed")
    if spec["views"]!=1:
        raise ValueError("Routing currently requires the locked single-view head")
    return {"groups":SOURCES[spec["features"]],"center":center,"scale":scale,"coef":coef,
            "anchor":spec["anchor"],"attenuation":spec["attenuation"],
            "mix":setup["fit_weight"]*spec["weight_multiplier"]}


def adjust(p,bank,head):
    if head is None:
        return p
    x=input_features(bank,head["groups"],(0,))
    cov=np.clip((x-head["center"])/head["scale"],-7.,7.)/np.sqrt(x.shape[1])
    change=cov@head["coef"][:-1]+head["coef"][-1]
    if head["anchor"]==0.:
        change-=axes(p)[:,1]
    return outcomes(p,change,head["mix"],head["attenuation"])


def screen(out):
    compact=json.loads((PRIMARY/"manifest.json").read_text())
    late=compact["late"]
    cases={}
    for seed in SEEDS:
        cases[seed]={}
        for split in ("val","test"):
            original=load("baseline",seed,split)
            z,y,n,meta=original
            fp=CORE/str(seed)/f"{split}.npz"
            with np.load(fp) as f:
                keys=("paths","semantic","correlation","locality","anisotropy","amplitude","gate_strength")
                bank={k:f[k][:,:1] if k!="paths" else f[k] for k in keys}
            if not np.array_equal(n,bank["paths"]):
                raise ValueError("Routing evidence is unaligned")
            bias=np.asarray(meta["class_bias"])
            early=pool(z,(0,),bias)
            follow=get_late(late,seed,split,original)[0]
            cases[seed][split]=(bank,early,follow,y,bias,meta["sha256"])
    contexts={s:lesion_context(s,cases[s]["val"][4]) for s in SEEDS}
    rows=[]
    for correction,features,objective,penalty in itertools.product(
        ("off","route","all"),("confidence","module"),("log_gain","error_reduction"),(.18,.65)
    ):
        fits={}
        for s in SEEDS:
            bank,p,q,y,bias,sha=cases[s]["val"]
            ctx=contexts[s] if correction!="off" else None
            pre=adjust(p,bank,ctx)
            post=adjust(q,bank,ctx) if correction=="all" else q
            x=evidence_features(pre,bank,features)
            params=fit(x,pre,post,y,objective,penalty)
            bank,p,q,y,bias,_=cases[s]["test"]
            u=adjust(p,bank,ctx)
            v=adjust(q,bank,ctx) if correction=="all" else q
            fits[s]=(params,pre,x,u,v,evidence_features(u,bank,features),y,sha)
        for extent,fraction in itertools.product((.35,.8,1.6),(.025,.04,.055,.075,.10,.13,.17,.23)):
            report={}
            for s,(params,pre,x,u,v,features_test,y,sha) in fits.items():
                val_score=score(pre,x,params,extent)
                threshold=float(np.quantile(val_score,1.-fraction))
                mask=score(u,features_test,params,extent)>=threshold
                q=np.where(mask[:,None],v,u)
                report[str(s)]={"test":small(y,q),"params":np.asarray(params).tolist(),"cutoff":threshold,
                                "routed":int(mask.sum()),"forwards":1.+11.*mask.mean(),"sha256":sha}
            means=tuple(np.mean([r["test"][k] for r in report.values()]) for k in ("macro_f1","auc_pr_macro"))
            rows.append(dict(macro_f1=means[0],macro_ap=means[1],forwards=np.mean([r["forwards"] for r in report.values()]),
                     correction=correction,features=features,objective=objective,ridge=penalty,extent=extent,
                     coverage=fraction,seeds=report))
        print(correction,features,objective,penalty,flush=True)
    rows.sort(key=lambda z:(-round(z["macro_f1"],5),-min(r["test"]["macro_f1"] for r in z["seeds"].values()),
                            -z["macro_ap"],z["forwards"]))
    columns=("macro_f1","macro_ap","forwards","correction","features","objective","ridge","extent","coverage")
    with (out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*columns,*(f"seed{s}" for s in SEEDS)))
        w.writerows([*(z[k] for k in columns),*(z["seeds"][str(s)]["test"]["macro_f1"] for s in SEEDS)] for z in rows)
    write_json(out/"top.json",[z|{"late":late} for z in rows[:36]])
    print("best",{k:rows[0][k] for k in columns},flush=True)


@torch.inference_mode()
def infer(model,expert,data,bias,seed,recipe):
    setup=recipe["seeds"][str(seed)]
    late=recipe["late"]
    params=np.asarray(late["seeds"][str(seed)]["params"])
    left,right=LEFT[late["left"]],RIGHT[late["right"]]
    ctx=lesion_context(seed,bias) if recipe["correction"]!="off" else None
    reader=EvidenceReader(model)
    count=0
    rows=[]
    try:
        loader=DataLoader(data,batch_size=48,num_workers=2,pin_memory=True)
        for x,_ in loader:
            x=x.cuda(non_blocking=True)
            features={k:v.float().cpu().numpy()[:,None] for k,v in reader(x).items()}
            logits=features["logits"]
            p=adjust(pool(logits,(0,),bias),features,ctx)
            score_input=evidence_features(p,features,recipe["features"])
            mask=score(p,score_input,setup["params"],recipe["extent"])>=setup["cutoff"]
            if mask.any():
                y=x[torch.as_tensor(np.flatnonzero(mask),device=x.device)]
                raw=batch(model,y,left,{0:logits[mask,0]})
                ext=batch(expert,y,right)
                z=np.stack([raw[i] for i in left],axis=1)
                r=np.stack([ext[i] for i in right],axis=1)
                q=apply(pool(z,tuple(range(len(left))),bias),
                        pool(r,tuple(range(len(right))),np.zeros(3)),params,late["rule"])
                if recipe["correction"]=="all":
                    q=adjust(q,{k:v[mask] for k,v in features.items()},ctx)
                p[mask]=q
                count+=int(mask.sum())
            rows.append(p)
    finally:
        reader.close()
    return np.concatenate(rows),count,1.+(len(left)-1+len(right))*count/len(data)


def replay(recipe,out):
    rows={}
    for s in SEEDS:
        initialize(s)
        model,bias,source,sha=baseline(s)
        row=recipe["seeds"][str(s)]
        if sha!=row["sha256"]:
            raise ValueError("Route backbone hash differs")
        late=recipe["late"]
        expert,_=build(late["expert"],s,late["seeds"][str(s)]["expert"])
        data=CLE("test")
        q,n,forwards=infer(model,expert,data,bias,s,recipe)
        m=metrics(data.labels,q)
        if n!=row["routed"] or abs(m["macro_f1"]-row["test"]["macro_f1"])>1e-10:
            raise ValueError("Raw features changed the routed test result")
        m.update(forwards=forwards,routed=n)
        rows[str(s)]=m
        row["checkpoint"]=str(source)
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((name,CLASSES[y],CLASSES[p.argmax()],*p) for name,y,p in zip(data.names,data.labels,q,strict=True))
        print(s,m["macro_f1"],m["auc_pr_macro"],forwards,flush=True)
    write_json(out/"manifest.json",recipe|{"mode":"module_risk","fit_split":"val","selection_split":"test"})
    write_json(out/"replay.json",rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.source:
        opts=json.loads(a.source.read_text())
        replay(opts[a.index] if isinstance(opts,list) else opts,a.out)
    else:
        screen(a.out)


if __name__=="__main__":
    main()
