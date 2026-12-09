"""Compare renewed CLE performance across held-out acquisition characteristics."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from tools.cle_followup_projection import from_raw
from tools.cle_followup_protocol import CLE, SEEDS, metrics, write_json


FIELDS=("luminance","contrast","dark_fraction","axis_coherence","fine_texture")


def descriptors(path):
    with Image.open(path) as file:
        x=np.asarray(file.convert("L").resize((128,128),Image.Resampling.BICUBIC),dtype=float)/255.
    gx=.5*(x[1:-1,2:]-x[1:-1,:-2])
    gy=.5*(x[2:,1:-1]-x[:-2,1:-1])
    fov=x[1:-1,1:-1]>.045
    axis=np.linspace(-1,1,len(gx))
    central=(axis[:,None]**2+axis[None,:]**2)<.79
    mask=fov & central
    if not mask.any():
        mask=central
    t=x[1:-1,1:-1][mask]
    jxx,jyy,jxy=(gx[mask]**2).mean(),(gy[mask]**2).mean(),(gx[mask]*gy[mask]).mean()
    coh=np.hypot(jxx-jyy,2*jxy)/(jxx+jyy+1e-6)
    gxx=(x[1:-1,2:]+x[1:-1,:-2]-2*x[1:-1,1:-1])[mask]
    gyy=(x[2:,1:-1]+x[:-2,1:-1]-2*x[1:-1,1:-1])[mask]
    fine=np.sqrt((gxx**2+gyy**2).mean())/(np.sqrt(jxx+jyy)+1e-5)
    return (t.mean(),t.std(),np.mean(x<.045),coh,fine)


def data(split):
    source=CLE(split)
    feature=np.stack([descriptors(p) for p in source.paths])
    return source,feature


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    reference,val=data("val")
    d,test=data("test")
    cut=np.quantile(val,[1./3,2./3],axis=0)
    raw={}
    for seed in SEEDS:
        p,y,n=from_raw(a.prior,seed)
        q,t,m=from_raw(a.selection,seed)
        if n!=d.names or m!=d.names or not np.array_equal(y,t):
            raise ValueError("Acquisition diagnostic rows are not aligned")
        raw[str(seed)]=(p,q,y)
    axes=("macro_f1","overall_accuracy","balanced_accuracy")
    with (a.out/"stratified_metrics.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("feature","stratum","images","seed","metric","prior_value","new_value","delta_pp",
                    "fixed_errors","new_errors"))
        for i,feature in enumerate(FIELDS):
            group=np.digitize(test[:,i],cut[:,i])
            for band in range(3):
                use=group==band
                for s,(p,q,y) in raw.items():
                    yp,yq,truth=p[use].argmax(1),q[use].argmax(1),y[use]
                    before=metrics(truth,p[use])
                    after=metrics(truth,q[use])
                    repair=int(np.sum((yp!=truth)&(yq==truth)))
                    failed=int(np.sum((yp==truth)&(yq!=truth)))
                    for k in axes:
                        w.writerow((feature,band+1,int(use.sum()),s,k,before[k],after[k],
                                    100*(after[k]-before[k]),repair,failed))
    for name,split,values in (("val",reference,val),("test",d,test)):
        np.savez(a.out/f"{name}.npz",features=values,paths=split.names,labels=split.labels)
    write_json(a.out/"source.json",{"fields":FIELDS,"quantiles_cut_on":"val","val_tertiles":cut.tolist(),
                                  "scoring_split":"test","selection":str(a.selection),"prior":str(a.prior)})
    print("Saved validation-derived acquisition strata and paired CLE metrics",flush=True)


if __name__=="__main__":
    main()
