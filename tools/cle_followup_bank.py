"""Collect geometry and exposure controls around the pinned bicubic CLE-Net."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from tools.cle_followup_protocol import CLE,MEAN,SEEDS,STD,baseline,initialize,write_json


PLANS=(
    ("identity",0.),("flip_h",0.),("flip_v",0.),("flip_b",0.),
    ("transpose",0.),("transpose",1.),("transpose",2.),("transpose",3.),
    ("shift_x",-.035),("shift_x",.035),("shift_y",-.035),("shift_y",.035),
    ("scale",.94),("scale",1.06),("gamma",.85),("gamma",1.18),
    ("smooth",.32),("smooth",.62),
)


def viewed(x,i):
    if i<8:
        if i>=4:
            x=x.transpose(-1,-2)
        if i&1:
            x=x.flip((-1,))
        if i&2:
            x=x.flip((-2,))
        return x
    name,r=PLANS[i]
    if name in ("shift_x","shift_y","scale"):
        t=r if name=="scale" else 1.
        a=r if name=="shift_x" else 0.
        b=r if name=="shift_y" else 0.
        affine=x.new_tensor(((t,0.,a),(0.,t,b))).expand(len(x),2,3)
        grid=F.affine_grid(affine,x.shape,align_corners=False)
        return F.grid_sample(x,grid,padding_mode="reflection",align_corners=False)
    if name=="gamma":
        m=x.new_tensor(MEAN)[None,:,None,None]
        s=x.new_tensor(STD)[None,:,None,None]
        return ((x*s+m).clamp(0.,1.).pow(r)-m)/s
    low=F.avg_pool2d(F.pad(x,(1,1,1,1),mode="reflect"),3,1)
    return torch.lerp(x,low,r)


@torch.inference_mode()
def extract(model,split,view_ids):
    d=CLE(split)
    loader=DataLoader(d,batch_size=48,num_workers=2,pin_memory=True)
    arrays=[]
    for x,_ in loader:
        x=x.cuda(non_blocking=True)
        arrays.append(torch.stack([model(viewed(x,i)).float() for i in view_ids],1).cpu().numpy())
    return np.concatenate(arrays),d.labels,d.names


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    initialize(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    model,bias,path,hashcode=baseline(a.seed)
    for sp in ("val","test"):
        logits,y,n=extract(model,sp,range(len(PLANS)))
        np.savez(a.out/f"{sp}.npz",logits=logits,paths=n,labels=y)
        print(a.seed,sp,logits.shape,flush=True)
    write_json(a.out/"source.json",{"views":PLANS,"seed":a.seed,"weights":str(path),"sha256":hashcode,
                                     "class_bias":bias.tolist()})


if __name__=="__main__":
    main()
