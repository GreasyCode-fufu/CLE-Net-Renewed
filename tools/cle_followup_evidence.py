"""Measure local agreement between the EGB gate and the SCG residual."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.cle_followup_bank import viewed
from tools.cle_followup_protocol import CLE,SEEDS,baseline,initialize,write_json


def descriptors(gate,strip):
    gate=gate.float()
    strip=strip.float()
    axes=(-1,-2)
    z=gate-gate.mean(axes,keepdim=True)
    x=strip-strip.mean(axes,keepdim=True)
    zz=z.square().mean(axes)
    xx=x.square().mean(axes)
    cov=(z*x).mean(axes)/(zz*xx+1e-6).sqrt()
    detail=(z*x.abs()).mean(axes)/(zz*xx+1e-6).sqrt()
    dx=(x[:,:,:,1:]-x[:,:,:,:-1]).square().mean(axes)
    dy=(x[:,:,1:,:]-x[:,:,:-1,:]).square().mean(axes)
    anis=(dx-dy)/(dx+dy+1e-5)
    return dict(correlation=cov,locality=detail,amplitude=torch.log1p(xx.sqrt()),
                anisotropy=anis.abs(),gate_strength=gate.mean(axes))


class EvidenceReader:
    def __init__(self,model):
        self.model=model
        self.captured={}
        self.hooks=[]
        for i in (2,3):
            end=model.stages[i][-1]
            for name,branch in (("egb",end.egb),("scg",end.scg)):
                self.hooks.append(branch.register_forward_hook(
                    lambda _,inputs,out,i=i,name=name:self.captured.__setitem__((i,name),out)))
        for i in (1,2,3):
            self.hooks.append(model.stages[i][-1].register_forward_hook(
                lambda _,inputs,out,i=i:self.captured.__setitem__((i,"semantic"),out)))

    def close(self):
        for h in self.hooks:
            h.remove()

    def __call__(self,x):
        self.captured.clear()
        z=self.model(x)
        evidence=[descriptors(self.captured[i,"egb"],self.captured[i,"scg"]) for i in (2,3)]
        q={k:torch.cat([item[k] for item in evidence],1) for k in evidence[0]}
        q["semantic"]=torch.cat([self.captured[i,"semantic"].float().mean((-1,-2)) for i in (1,2,3)],1)
        q["logits"]=z.float()
        return q


@torch.inference_mode()
def collect(model,d,views):
    reader=EvidenceReader(model)
    loader=DataLoader(d,batch_size=48,num_workers=2,pin_memory=True)
    arrays={}
    try:
        for x,_ in loader:
            x=x.cuda(non_blocking=True)
            blocks=[reader(viewed(x,i)) for i in views]
            for k in blocks[0]:
                arrays.setdefault(k,[]).append(torch.stack([r[k] for r in blocks],1).cpu().numpy())
    finally:
        reader.close()
    return {k:np.concatenate(a) for k,a in arrays.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    initialize(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    model,bias,path,sha=baseline(a.seed)
    for split in ("val","test","train"):
        d=CLE(split)
        views=tuple(range(4 if split=="train" else 8))
        x=collect(model,d,views)
        np.savez(a.out/f"{split}.npz",paths=d.names,labels=d.labels,**x)
        print(a.seed,split,flush=True)
    write_json(a.out/"source.json",{"seed":a.seed,"weights":str(path),"sha256":sha,"prior_bias":bias.tolist()})


if __name__=="__main__":
    main()
