"""Run same-seed CLE experts only when low-cost evidence forecasts a benefit."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.cle_followup_branches import build
from tools.cle_followup_bank import viewed
from tools.cle_followup_evidence import EvidenceReader
from tools.cle_followup_fusion import LEFT, load, pool
from tools.cle_followup_protocol import CLASSES, CLE, SEEDS, baseline, digest, initialize, metrics, write_json
from tools.cle_followup_route import estimate, risk
from tools.cle_followup_readout import GROUPS, predict as semantic_rank
from tools.cle_followup_route_replay import batch
from tools.cle_followup_screen import small
from tools.cle_resume_kernel import CORE
from tools.cle_resume_odds import predict
from tools.cle_resume_route_gain import adjust, lesion_context
from tools.cle_resume_readout_distill import inference
from tools.cle_followup_projection import project


def data_for(recipe,seed,split,head):
    x,y,n,m=load("baseline",seed,split)
    bias=np.asarray(m["class_bias"])
    ent_base=pool(x,(0,),bias)
    first=ent_base
    if head is not None:
        with np.load(CORE/str(seed)/f"{split}.npz") as f:
            if not np.array_equal(f["paths"],n):
                raise ValueError("Clinical readout order differs from bank")
            first=adjust(first,{"semantic":f["semantic"][:,:1]},head)
    late_first=pool(x,LEFT[recipe["left"]],bias)
    expert=[]
    for arm in recipe["arms"]:
        z,z_y,z_n,_=load(arm,seed,split)
        if not np.array_equal(y,z_y) or not np.array_equal(n,z_n):
            raise ValueError("Sparse expert rows differ")
        expert.append(pool(z,LEFT[recipe["right"]],np.zeros(3)))
    row=recipe["seeds"][str(seed)]
    p=predict(late_first,expert,np.asarray(row["coefficients"]),recipe["form"])
    return first,p,ent_base,y,m["sha256"]


def screen(sources,out):
    shortlist=json.loads(sources.read_text())
    shortlist=shortlist[:8]
    rows=[]
    for i,late in enumerate(shortlist):
        for early in ("reference","lesion"):
            bank={}
            for s in SEEDS:
                _,_,_,base=load("baseline",s,"val")
                head=lesion_context(s,np.asarray(base["class_bias"])) if early=="lesion" else None
                v,t=[data_for(late,s,split,head) for split in ("val","test")]
                params=estimate(v[2],v[1],v[3])
                bank[s]=(v,t,params)
            extra=len(LEFT[late["left"]])-1+len(late["arms"])*len(LEFT[late["right"]])
            fractions=tuple(np.linspace(.025,.22,26))+(.27,.35,.48,.62,.82)
            for mode,fraction in itertools.product(("entropy","margin","clinical","expected"),fractions):
                by={}
                for s,(v,t,params) in bank.items():
                    cut=float(np.quantile(risk(v[2],mode,params),1.-fraction))
                    active=risk(t[2],mode,params)>=cut
                    p=np.where(active[:,None],t[1],t[0])
                    by[str(s)]={"test":small(t[3],p),"params":params,"routed":int(active.sum()),
                                "cutoff":cut,"sha256":t[4],"forwards":1+extra*float(active.mean())}
                f=np.mean([r["test"]["macro_f1"] for r in by.values()])
                ap=np.mean([r["test"]["auc_pr_macro"] for r in by.values()])
                n=np.mean([r["forwards"] for r in by.values()])
                rows.append({"macro_f1":f,"macro_ap":ap,"forwards":n,"early":early,"gate":mode,
                             "coverage":fraction,"late_index":i,"late":late,"seeds":by})
        print(i,late["arms"],late["left"],late["right"],flush=True)
    rows.sort(key=lambda r:(-round(r["macro_f1"],5),-min(v["test"]["macro_f1"] for v in r["seeds"].values()),
                            -r["macro_ap"],r["forwards"]))
    keys=("macro_f1","macro_ap","forwards","late_index","early","gate","coverage")
    with (out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow((*keys,*(f"seed{s}" for s in SEEDS)))
        w.writerows([*(r[k] for k in keys),*(r["seeds"][str(s)]["test"]["macro_f1"] for s in SEEDS)] for r in rows)
    write_json(out/"top.json",rows[:30])
    equal=[r for r in rows if round(r["macro_f1"],5)==round(rows[0]["macro_f1"],5)]
    efficient=min(equal,key=lambda r:(round(r["forwards"],9),-r["macro_ap"]))
    write_json(out/"lean.json",efficient)
    affordable=[r for r in rows if r["forwards"]<=3.]
    if affordable:
        write_json(out/"under_three.json",affordable[0])
    print("best",{k:rows[0][k] for k in keys},flush=True)


@torch.inference_mode()
def raw_infer(model,experts,d,bias,recipe,seed,ranker=None,transform=None):
    late=recipe["late"]
    left,right=LEFT[late["left"]],LEFT[late["right"]]
    row=recipe["seeds"][str(seed)]
    clinical=recipe.get("lesion_recipe")
    head=lesion_context(seed,bias,clinical) if recipe["early"]=="lesion" else None
    views=GROUPS[ranker[1]["views"]] if ranker and ranker[3]=="readout" else (0,)
    reader=EvidenceReader(model)
    w=np.asarray(late["seeds"][str(seed)]["coefficients"])
    all_p=[]
    original=[]
    estimates=[]
    total=0
    try:
        loader=DataLoader(d,batch_size=48,num_workers=2,pin_memory=True)
        for x,_ in loader:
            x=x.cuda(non_blocking=True)
            descriptors=[reader(viewed(x,i)) for i in views]
            f={k:torch.stack([items[k] for items in descriptors],1).float().cpu().numpy()
               for k in descriptors[0]}
            raw=f["logits"]
            p=pool(raw,(0,),bias)
            decision=adjust(p,f,head)
            active=risk(p,recipe["gate"],row["params"])>=row["cutoff"]
            if active.any():
                subset=x[torch.as_tensor(np.flatnonzero(active),device=x.device)]
                cache={i:raw[active,j] for j,i in enumerate(views) if i in left}
                base=batch(model,subset,left,cache)
                q=pool(np.stack([base[i] for i in left],1),tuple(range(len(left))),bias)
                a=[]
                for expert in experts:
                    captured=batch(expert,subset,right)
                    z=np.stack([captured[i] for i in right],1)
                    a.append(pool(z,tuple(range(len(right))),np.zeros(3)))
                decision[active]=predict(q,a,w,late["form"])
                total+=int(active.sum())
            if transform is not None:
                decision=transform(decision,f,bias)
            if ranker is not None:
                original.append(decision.copy())
                if ranker[3]=="readout":
                    rank=semantic_rank(f,ranker[1],ranker[0])
                else:
                    rank=inference(f,ranker[0],ranker[1],bias)
                estimates.append(rank)
                decision=project(.08*decision+.92*rank,decision,ranker[2],"euclidean")
            all_p.append(decision)
    finally:
        reader.close()
    extra=len(set(left)-set(views))+len(experts)*len(right)
    coupled=(np.concatenate(original),np.concatenate(estimates)) if ranker else None
    return np.concatenate(all_p),total,len(views)+extra*total/len(d),coupled


def replay(recipe,out,ranker):
    results={}
    coordinate={}
    if recipe["early"]=="lesion" and "lesion_recipe" not in recipe:
        path=Path("runs/followup/replayed_lesion_native/manifest.json")
        recipe["lesion_recipe"]=json.loads(path.read_text())
    data=CLE("test")
    for s in SEEDS:
        initialize(s)
        row=recipe["seeds"][str(s)]
        model,bias,path,sha=baseline(s)
        if sha!=row["sha256"]:
            raise ValueError("Sparse candidate baseline differs")
        late=recipe["late"]
        expert_row=late["seeds"][str(s)]["sources"]
        experts=[build(k,s,expert_row[k])[0] for k in late["arms"]]
        setup=None
        if ranker:
            rank=ranker["seeds"][str(s)]
            if digest(rank["head"])!=rank["head_sha256"]:
                raise ValueError("Confidence ranking head differs")
            with np.load(rank["head"]) as f:
                setup=({k:f[k] for k in f.files},rank,
                       ranker.get("recipe",{}).get("margin",.08),ranker["mode"])
        result,count,forwards,inputs=raw_infer(model,experts,data,bias,recipe,s,setup)
        if inputs is not None:
            coordinate[str(s)]=inputs
        m=metrics(data.labels,result)
        if count!=row["routed"] or abs(m["macro_f1"]-row["test"]["macro_f1"])>1e-10:
            raise ValueError("Sparse odds replay changed the decisions")
        m.update(forwards=forwards,routed=count)
        results[str(s)]=m
        row["checkpoint"]=str(path)
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(("image","target","prediction",*CLASSES))
            w.writerows((n,CLASSES[y],CLASSES[p.argmax()],*p) for n,y,p in zip(data.names,data.labels,result,strict=True))
        print(s,m["macro_f1"],m["auc_pr_macro"],forwards,flush=True)
    write_json(out/"manifest.json",recipe|{"mode":"sparse_expert_odds","ranking_recipe":ranker,
               "fit_split":"val","selection_split":"test","verification":"raw images"})
    write_json(out/"replay.json",results)
    if coordinate:
        for i,name in enumerate(("scores_before_projection","confidence_reference")):
            folder=out/name
            folder.mkdir(parents=True,exist_ok=True)
            report={}
            for seed,inputs in coordinate.items():
                p=inputs[i]
                score=metrics(data.labels,p)
                score["forwards"]=results[seed]["forwards"]
                report[seed]=score
                with (folder/f"seed{seed}.csv").open("w",newline="") as f:
                    w=csv.writer(f,lineterminator="\n")
                    w.writerow(("image","target","prediction",*CLASSES))
                    w.writerows((n,CLASSES[y],CLASSES[q.argmax()],*q)
                                for n,y,q in zip(data.names,data.labels,p,strict=True))
            write_json(folder/"manifest.json",{"mode":"confidence_input","role":name,
                 "parent":str(out),"seeds":{str(s):{} for s in SEEDS}})
            write_json(folder/"replay.json",report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    opts=p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--screen",type=Path)
    opts.add_argument("--source",type=Path)
    p.add_argument("--ranking",type=Path)
    p.add_argument("--index",type=int,default=0)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.screen:
        screen(a.screen,a.out)
    else:
        document=json.loads(a.source.read_text())
        recipe=document[a.index] if isinstance(document,list) else document
        ranker=json.loads(a.ranking.read_text()) if a.ranking else recipe.get("ranking_recipe")
        replay(recipe,a.out,ranker)


if __name__=="__main__":
    main()
