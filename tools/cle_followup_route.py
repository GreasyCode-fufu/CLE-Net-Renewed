"""Spend extra CLE-Net views only when the expected decision benefit is positive."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

import numpy as np

from tools.cle_followup_fusion import LEFT,RIGHT,apply,load,pool
from tools.cle_followup_protocol import SEEDS,write_json
from tools.cle_followup_screen import VIEWS,evidence,predict,small


def design(p):
    normal=p[:,2]
    a=np.sort(p,axis=1)
    entropy=-(p*np.log(p.clip(1e-12))).sum(1)
    axes=np.column_stack((np.minimum(normal,1.-normal),np.minimum(p[:,0],p[:,1])))
    return np.column_stack((entropy,1.-(a[:,-1]-a[:,-2]),axes))


def risk(p,mode,params):
    x=design(p)
    if mode=="entropy":
        return x[:,0]
    if mode=="margin":
        return x[:,1]
    if mode=="clinical":
        return x[:,2]+.85*x[:,3]
    m,v,w=np.asarray(params)
    return x[:,0]+.65*((x-m)/v).clip(-4.,4.)@w


def estimate(p,r,y):
    x=design(p)
    m,s=x.mean(0),x.std(0).clip(.025)
    x=((x-m)/s).clip(-4.,4.)
    index=np.arange(len(y))
    gain=np.log(r[index,y].clip(1e-10))-np.log(p[index,y].clip(1e-10))
    target=np.clip(gain,-1.5,1.5)
    target-=target.mean()
    w=np.linalg.solve(x.T@x/len(x)+.30*np.eye(x.shape[1]),x.T@target/len(x))
    return np.stack((m,s,w)).tolist()


def get_late(recipe,seed,split,base):
    row=recipe["seeds"][str(seed)]
    raw,y,n,m=base
    if "expert" not in recipe:
        q=predict(evidence(raw,recipe["groups"],recipe["style"]),np.asarray(row["params"]),
                  recipe["style"],recipe["variance"])
        views={i for v in recipe["groups"] for i in VIEWS[v]}
        return q,views,0
    x,ey,en,meta=load(recipe["expert"],seed,split)
    if not (np.array_equal(en,n) and np.array_equal(ey,y)):
        raise ValueError("Late CLE cases and early cases differ")
    left,right=LEFT[recipe["left"]],RIGHT[recipe["right"]]
    u=pool(raw,left,np.asarray(m["class_bias"]))
    v=pool(x,right,np.zeros(3),"logits" if recipe["rule"]=="adaptive" else "probs")
    return apply(u,v,np.asarray(row["params"]),recipe["rule"]),set(left),len(right)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dense-budget",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    baseline={s:{sp:load("baseline",s,sp) for sp in ("val","test")} for s in SEEDS}
    all_recipes=[]
    for src in a.sources:
        opts=json.loads(src.read_text())
        seen=set()
        for ix,r in enumerate(opts):
            key=(r.get("groups",r.get("expert")),r.get("left"),r.get("right"),r.get("rule",r.get("style")))
            key=str(key)
            if key in seen:
                continue
            seen.add(key)
            all_recipes.append((str(src),ix,r))
            if len(seen)>=5:
                break
    rows=[]
    fractions=tuple(np.linspace(.025,.16,28)) if a.dense_budget else (.025,.04,.065,.09,.12,.18,.28,.45,.65)
    for src,idx,recipe in all_recipes:
        for first in ("native","prior4"):
            plan=LEFT[first]
            data={}
            for seed in SEEDS:
                samples=[]
                for sp in ("val","test"):
                    r,y,n,meta=baseline[seed][sp]
                    b=np.asarray(meta["class_bias"])
                    early=pool(r,plan,b)
                    late,views,expert=get_late(recipe,seed,sp,baseline[seed][sp])
                    samples.append((early,late,y,n.tolist(),len(views-set(plan))+expert))
                data[seed]=(samples,estimate(*samples[0][:3]))
            for rule,fraction in itertools.product(("entropy","margin","clinical","expected"),fractions):
                out={}
                for s in SEEDS:
                    ((first_v,slow_v,y,_,_),(first_t,slow_t,t,names,inc)),params=data[s]
                    cutoff=float(np.quantile(risk(first_v,rule,params),1.-fraction))
                    flag=risk(first_t,rule,params)>=cutoff
                    score=small(t,np.where(flag[:,None],slow_t,first_t))
                    out[str(s)]={"cutoff":cutoff,"regression":params,"routes":int(flag.sum()),
                                 "cost":len(plan)+inc*flag.mean(),"test":score}
                f=mean(x["test"]["macro_f1"] for x in out.values())
                ap=mean(x["test"]["auc_pr_macro"] for x in out.values())
                c=mean(x["cost"] for x in out.values())
                rows.append((f,ap,c,src,idx,first,rule,fraction,out,data))
    if a.dense_budget:
        rows.sort(key=lambda t:(-t[0],t[1]<.99369,t[2],-t[1],t[3:8]))
    else:
        rows.sort(key=lambda t:(-t[0],-t[1],t[2:8]))
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("macro_f1","macro_ap","forwards","late_source","late_index","early","gate","coverage",
                    *(f"seed{s}" for s in SEEDS)))
        for *cols,z,_ in rows:
            w.writerow((*cols,*(x["test"]["macro_f1"] for x in z.values())))
    top=[]
    for f,ap,c,src,idx,first,rule,fraction,cells,data in rows[:24]:
        for s in SEEDS:
            (_, (p,q,_,names,_)),params=data[s]
            rec=cells[str(s)]
            gate=risk(p,rule,params)>=rec["cutoff"]
            rec["paths"]=names
            rec["probabilities"]=np.where(gate[:,None],q,p).tolist()
        late=next(r for p,i,r in all_recipes if (p,i)==(src,idx))
        late={k:v for k,v in late.items() if k!="seeds"}|{"seeds":{
            s:{k:v for k,v in rr.items() if k not in ("probabilities","paths")} for s,rr in late["seeds"].items()}}
        top.append({"macro_f1":f,"macro_ap":ap,"forwards":c,"late_source":src,"late_index":idx,"late":late,
                    "early":first,"gate":rule,"coverage":fraction,"seeds":cells})
    write_json(a.out/"top.json",top)
    for row in rows[:6]:
        print(*row[:-2],flush=True)


if __name__=="__main__":
    main()
