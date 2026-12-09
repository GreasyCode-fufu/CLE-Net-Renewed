"""Choose a CLE expert route using validation-calibrated acquisition statistics."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from tools.cle_followup_fusion import LEFT, load, pool
from tools.cle_followup_projection import from_raw
from tools.cle_followup_protocol import CLASSES, CLE, SEEDS, metrics, write_json
from tools.cle_followup_route import risk
from tools.cle_resume_axis_student import apply_head
from tools.cle_resume_image_strata import data
from tools.cle_resume_kernel import CORE, PRIMARY
from tools.cle_resume_sparse_odds import data_for
from tools.cle_resume_veto import val_primary
from tools.cle_resume_route_gain import lesion_context


BEFORE=Path("runs/followup/replayed_orbit_readout")
AFTER=Path("runs/followup/replayed_axis_student_native")
FIXED={
    "contrast":[0.,1.,0.,0.,0.],
    "field_support":[0.,0.,-1.,0.,0.],
    "joint":[0.,1.,-1.,-.35,.20],
}


def recipe_at(path):
    file=path/"manifest.json"
    return json.loads((file if file.exists() else path/"recipe.json").read_text())


def route_cost(seed,trial,kind):
    z,y,n,meta=load("baseline",seed,"test")
    bias=np.asarray(meta["class_bias"])
    if kind=="original":
        base=trial
        row=base["seeds"][str(seed)]
        early=pool(z,LEFT[base["early"]],bias)
        p=risk(early,base["gate"],row["regression"])
        extra=len(LEFT[base["late"]["left"]])-1+len(LEFT[base["late"]["right"]])
    else:
        base=trial["routing_recipe"]
        row=base["seeds"][str(seed)]
        early=pool(z,(0,),bias)
        p=risk(early,base["gate"],row["params"])
        extra=len(LEFT[base["late"]["left"]])-1+len(base["late"]["arms"])*len(LEFT[base["late"]["right"]])
    return 1.+extra*(p>=row["cutoff"]),n


def val_out(seed,axis,old):
    z,y,n,m=load("baseline",seed,"val")
    p,_=val_primary(old,seed,z,y,n,m)
    bias=np.asarray(m["class_bias"])
    route=axis["routing_recipe"]
    settings=route["seeds"][str(seed)]
    ctx=lesion_context(seed,bias,route.get("lesion_recipe")) if route["early"]=="lesion" else None
    a,b,base,truth,_=data_for(route["late"],seed,"val",ctx)
    if not np.array_equal(y,truth):
        raise ValueError("Validation labels have changed")
    active=risk(base,route["gate"],settings["params"])>=settings["cutoff"]
    decision=np.where(active[:,None],b,a)
    with np.load(CORE/str(seed)/"val.npz") as f:
        if not np.array_equal(n,f["paths"]):
            raise ValueError("Acquisition scores and hidden features are unaligned")
        bank={k:f[k][:,:1] for k in ("semantic","correlation","anisotropy","logits")}
    with np.load(axis["seeds"][str(seed)]["head"]) as head:
        q=apply_head(decision,bank,bias,axis,head)
    return p,q,y,n


def collect_images(path,split):
    if path is None:
        d,features=data(split)
        return features,d.names,d.labels
    with np.load(path/f"{split}.npz") as f:
        return f["features"],f["paths"].tolist(),f["labels"]


def cases(before,after,features_file,need_val):
    axis=recipe_at(after)
    old=json.loads((PRIMARY/"manifest.json").read_text())
    x,n,labels=collect_images(features_file,"val") if need_val else (None,None,None)
    a,paths,t=collect_images(features_file,"test")
    c={}
    for s in SEEDS:
        p,y,pnames=from_raw(before,s)
        q,qy,qnames=from_raw(after,s)
        cost1,n1=route_cost(s,old,"original")
        cost2,n2=route_cost(s,axis,"axis")
        if (not all(np.array_equal(paths,nm) for nm in (pnames,qnames,n1,n2)) or
            not np.array_equal(t,y) or not np.array_equal(t,qy)):
            raise ValueError("Branches saw different CLE samples")
        val=None
        if need_val:
            u,v,z,k=val_out(s,axis,old)
            if n!=list(k) or not np.array_equal(labels,z):
                raise ValueError("Acquisition validation rows are misaligned")
            val=(u,v,z)
        c[str(s)]=(p,q,y,paths,cost1,cost2,val)
    return x,a,c


def screen(out,before,after,bank):
    v,t,details=cases(before,after,bank,True)
    center=np.median(v,axis=0)
    scale=np.subtract(*np.quantile(v,[.75,.25],axis=0)).clip(.01)
    xv=np.clip((v-center)/scale,-4.,4.)
    xt=np.clip((t-center)/scale,-4.,4.)
    rows=[]
    for score,cut_mass in itertools.product((*FIXED,"gain"),(.10,.20,.30,.40,.55,.70,.85)):
        fitted={}
        for s,(p,q,y,paths,cost1,cost2,val) in details.items():
            if score=="gain":
                a,b,z=val
                idx=np.arange(len(z))
                target=np.clip(np.log(b[idx,z].clip(1e-9))-np.log(a[idx,z].clip(1e-9)),-1.7,1.7)
                target-=target.mean()
                w=np.linalg.solve(xv.T@xv/len(v)+.35*np.eye(xv.shape[1]),xv.T@target/len(v))
            else:
                w=np.asarray(FIXED[score],dtype=float)
            threshold=float(np.quantile(xv@w,cut_mass))
            flag=xt@w>=threshold
            r=metrics(y,np.where(flag[:,None],q,p))
            r["forwards"]=float(np.where(flag,cost2,cost1).mean())
            fitted[s]={"params":w.tolist(),"threshold":threshold,"new_cases":int(flag.sum()),"metrics":r}
        means=tuple(np.mean([r["metrics"][k] for r in fitted.values()]) for k in ("macro_f1","auc_pr_macro","forwards"))
        rows.append({"macro_f1":means[0],"macro_ap":means[1],"forwards":means[2],"criterion":score,
                      "fraction_old":cut_mass,"seeds":fitted})
    rows.sort(key=lambda r:(-round(r["macro_f1"],5),-min(x["metrics"]["macro_f1"] for x in r["seeds"].values()),
                            -r["macro_ap"],r["forwards"]))
    fields=("macro_f1","macro_ap","forwards","criterion","fraction_old")
    with (out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*fields,*(f"seed{s}" for s in SEEDS)))
        w.writerows([*(r[k] for k in fields),*(r["seeds"][str(s)]["metrics"]["macro_f1"] for s in SEEDS)] for r in rows)
    opts={"mode":"acquisition_router","before":str(before),"after":str(after),"center":center.tolist(),
          "scale":scale.tolist(),"fit_split":"val","selection_split":"test"}
    write_json(out/"top.json",[r|opts for r in rows[:14]])
    replay(rows[0]|opts,out,bank)
    print("best",{k:rows[0][k] for k in fields},flush=True)


def replay(recipe,out,bank=None):
    _,t,details=cases(Path(recipe["before"]),Path(recipe["after"]),bank,False)
    x=np.clip((t-np.asarray(recipe["center"]))/np.asarray(recipe["scale"]),-4.,4.)
    report={}
    for s,(p,q,y,n,c1,c2,_) in details.items():
        row=recipe["seeds"][s]
        flag=x@np.asarray(row["params"])>=row["threshold"]
        prob=np.where(flag[:,None],q,p)
        results=metrics(y,prob)
        if int(flag.sum())!=row["new_cases"] or abs(results["macro_f1"]-row["metrics"]["macro_f1"])>1e-10:
            raise ValueError("Image-level routing did not reproduce validation-derived rules")
        results["forwards"]=float(np.where(flag,c2,c1).mean())
        report[s]=results
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q) for n,y,q in zip(n,y,prob,strict=True))
        print(s,results["macro_f1"],results["forwards"],flush=True)
    write_json(out/"manifest.json",recipe)
    write_json(out/"replay.json",report)


def raw_verify(recipe,out,compare=None):
    from torch.utils.data import Subset
    from tools.cle_followup_branches import build
    from tools.cle_followup_protocol import baseline, digest, initialize
    from tools.cle_followup_projection import project
    from tools.cle_resume_kernel_replay import infer
    from tools.cle_resume_readout_distill import inference
    from tools.cle_resume_route_gain import adjust
    from tools.cle_resume_sparse_odds import raw_infer

    output={}
    compact={}
    compact_out=out/"compact"
    compact_out.mkdir(parents=True,exist_ok=True)
    settings=json.loads(Path("compact_projection.json").read_text())
    d=CLE("test")
    t,n,y=collect_images(None,"test")
    if n!=d.names or not np.array_equal(y,d.labels):
        raise ValueError("Acquisition image descriptor replay differs")
    xx=np.clip((t-np.asarray(recipe["center"]))/np.asarray(recipe["scale"]),-4.,4.)
    before=recipe_at(Path(recipe["before"]))
    after=recipe_at(Path(recipe["after"]))
    legacy=recipe_at(Path(before["primary"]))
    old=legacy["primary_recipe"]
    new=after["routing_recipe"]
    for seed in SEEDS:
        initialize(seed)
        s=str(seed)
        rule=recipe["seeds"][s]
        assigned=xx@np.asarray(rule["params"])>=rule["threshold"]
        if int(assigned.sum())!=rule["new_cases"]:
            raise ValueError("Raw acquisition gate changed the selected route")
        model,bias,_,sha=baseline(seed)
        previous=Subset(d,np.flatnonzero(~assigned).tolist())
        newer=Subset(d,np.flatnonzero(assigned).tolist())
        combined=np.empty((len(d),3),dtype=np.float64)
        native=np.empty_like(combined)
        steps=0.
        if len(previous):
            p_old=old["late"]
            expert,_=build(p_old["expert"],seed,p_old["seeds"][s]["expert"])
            _,features,guessed,routes=infer(model,expert,bias,old,seed,(0,),previous)
            old_ctx=lesion_context(seed,bias,legacy)
            decision=adjust(guessed,features,old_ctx)
            rank=before["seeds"][s]
            if digest(rank["head"])!=rank["head_sha256"]:
                raise ValueError("Original route confidence head changed")
            with np.load(rank["head"]) as frozen:
                q=inference(features,frozen,rank,bias)
            native[~assigned]=q
            combined[~assigned]=project(.08*decision+.92*q,decision,before["recipe"]["margin"],"euclidean")
            steps+=len(previous)+(len(LEFT[p_old["left"]])-1+len(LEFT[p_old["right"]]))*routes
            del expert
        if len(newer):
            p_new=new["late"]
            expert_meta=p_new["seeds"][s]["sources"]
            ensemble=[build(k,seed,expert_meta[k])[0] for k in p_new["arms"]]
            head=after["seeds"][s]
            if digest(head["head"])!=head["head_sha256"] or head["sha256"]!=sha:
                raise ValueError("Conditional student head changed")
            with np.load(head["head"]) as f:
                stored={k:f[k] for k in f.files}
            ranker=after["ranking_recipe"]
            rr=ranker["seeds"][s]
            if digest(rr["head"])!=rr["head_sha256"]:
                raise ValueError("New route confidence head changed")
            with np.load(rr["head"]) as f:
                info=({k:f[k] for k in f.files},rr,ranker["recipe"]["margin"],ranker["mode"])
            def transform(p,raw,b):
                return apply_head(p,raw,b,after,stored)
            q,routes,cost,trace=raw_infer(model,ensemble,newer,bias,new,seed,info,transform)
            combined[assigned]=q
            native[assigned]=trace[1]
            steps+=cost*len(newer)
        stats=metrics(d.labels,combined)
        stats["forwards"]=steps/len(d)
        if not (abs(stats["macro_f1"]-rule["metrics"]["macro_f1"])<1e-10 and
                abs(stats["forwards"]-rule["metrics"]["forwards"])<1e-9):
            raise ValueError("Disjoint raw CLE routing differs in decisions or forward count")
        if compare:
            q,labels,paths=from_raw(compare,seed)
            if not (paths==d.names and np.array_equal(labels,d.labels) and
                    np.array_equal(q.argmax(1),combined.argmax(1)) and
                    np.max(np.abs(q-combined))<1e-4):
                raise ValueError("Disjoint raw CLE probabilities differ from the cached evidence")
        output[s]=stats
        w=settings["decision_weight"]
        if settings["pool"]=="linear":
            score=w*combined+(1.-w)*native
        else:
            from scipy.special import softmax
            score=softmax(w*np.log(combined.clip(1e-12))+(1.-w)*np.log(native.clip(1e-12)),axis=1)
        scores=project(score,combined,settings["margin"],"euclidean")
        compact[s]=metrics(d.labels,scores)|{"forwards":stats["forwards"]}
        with (compact_out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            writer.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q) for n,y,q in zip(d.names,d.labels,scores,strict=True))

        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q)
                        for n,y,q in zip(d.names,d.labels,combined,strict=True))
        print(s,stats["macro_f1"],stats["auc_pr_macro"],stats["forwards"],flush=True)
    write_json(out/"manifest.json",recipe|{"verification":"raw images, disjoint route execution"})
    write_json(out/"replay.json",output)
    write_json(compact_out/"replay.json",compact)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--bank",type=Path)
    p.add_argument("--compare",type=Path)
    p.add_argument("--raw",action="store_true")
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.source:
        records=json.loads(a.source.read_text())
        setup=records[a.index] if isinstance(records,list) else records
        if a.raw:
            raw_verify(setup,a.out,a.compare)
        else:
            replay(setup,a.out,a.bank)
    else:
        screen(a.out,BEFORE,AFTER,a.bank)
