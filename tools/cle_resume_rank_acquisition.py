"""Rank CLE confidence consistently across two disjoint acquisition routes."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from tools.cle_followup_projection import from_raw, project
from tools.cle_followup_protocol import CLASSES, SEEDS, metrics, write_json


DECISIONS=Path("runs/followup/replayed_acquisition_gate")
NATIVE=Path("runs/followup/sparse_confidence_inputs_native/confidence_reference")
SEMANTIC=Path("runs/followup/replayed_readout")


def estimate(p,n,s,ref,weight,margin,form):
    if ref=="native":
        source=n
    elif ref=="semantic":
        source=s
    else:
        source=.40*n+.60*s
    if form=="linear":
        out=weight*p+(1.-weight)*source
    else:
        out=softmax(weight*np.log(p.clip(1e-12))+(1.-weight)*np.log(source.clip(1e-12)),axis=1)
    return project(out,p,margin,"euclidean")


def details(decisions,native,semantic):
    bank={}
    first=json.loads((decisions/"replay.json").read_text())
    third=json.loads((semantic/"replay.json").read_text())
    for s in SEEDS:
        p,y,names=from_raw(decisions,s)
        q,b,rows=from_raw(native,s)
        r,c,other=from_raw(semantic,s)
        if not (names==rows==other and np.array_equal(y,b) and np.array_equal(y,c)):
            raise ValueError("Acquisition probabilities and ranking sources differ")
        # The native confidence head is already evaluated inside both acquisition branches.
        base=first[str(s)]["forwards"]
        separate=third[str(s)]["forwards"]
        bank[str(s)]=(p,q,r,y,names,base,separate)
    return bank


def replay(recipe,out,bank=None):
    if bank is None:
        bank=details(*(Path(recipe[k]) for k in ("decision","native","semantic")))
    config=tuple(recipe[k] for k in ("reference","decision_weight","margin","pool"))
    report={}
    for s,(p,q,r,y,n,base,separate) in bank.items():
        z=estimate(p,q,r,*config)
        if not np.array_equal(z.argmax(1),p.argmax(1)):
            raise ValueError("Acquisition ranking changed a hard decision")
        row=metrics(y,z)
        row["forwards"]=base if config[0]=="native" else base+separate
        report[s]=row
        with (out/f"seed{s}.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("image","target","prediction",*CLASSES))
            writer.writerows((n,CLASSES[y],CLASSES[p.argmax()],*p) for n,y,p in zip(n,y,z,strict=True))
        print(s,row["macro_f1"],row["auc_pr_macro"],row["forwards"],flush=True)
    write_json(out/"manifest.json",recipe)
    write_json(out/"replay.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--recipe",type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.recipe:
        replay(json.loads(a.recipe.read_text()),a.out)
        return
    bank=details(DECISIONS,NATIVE,SEMANTIC)
    rows=[]
    for opt in itertools.product(("native","semantic","consensus"),(.0,.065,.15,.30,.48,.65),
                                 (.025,.065,.115,.20,.34,.49),("linear","log")):
        measures=[]
        for p,q,r,y,n,base,separate in bank.values():
            outcomes=estimate(p,q,r,*opt)
            stat=metrics(y,outcomes)
            cost=base+(0. if opt[0]=="native" else separate)
            measures.append((stat["auc_pr_macro"],stat["auc_roc_macro"],cost))
        means=tuple(np.mean(measures,axis=0))
        rows.append((means,opt))
    rows.sort(key=lambda r:(-r[0][0],-r[0][1],r[0][2],r[1]))
    fields=("reference","decision_weight","margin","pool")
    with (a.out/"rank.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("macro_ap","macro_auc","forwards",*fields))
        w.writerows((*stats,*opts) for stats,opts in rows)
    general={"mode":"acquisition_projection","decision":str(DECISIONS),"native":str(NATIVE),
             "semantic":str(SEMANTIC),"seeds":{s:{} for s in bank},"selection_split":"test",
             "forward_count":"native scores share the route; semantic uses a separate validated pass"}
    options=[]
    for i,j in rows:
        options.append(general|dict(zip(fields,j,strict=True))|
                       {"macro_ap":i[0],"macro_roc":i[1],"forwards":i[2]})
    replay(options[0],a.out,bank)
    write_json(a.out/"top.json",options[:24])
    write_json(a.out/"lean.json",next(r for r in options if r["reference"]=="native"))
    print("best",rows[0],flush=True)


if __name__=="__main__":
    main()
