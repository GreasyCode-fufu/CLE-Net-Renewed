"""Distill the same-seed CLE structural ensemble into a single-view student."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from models.optimize.cle_phase_strips import adapt
from models.optimize.cle_covariance_bridge import bridge
from tools.cle_followup_bank import extract
from tools.cle_followup_branches import build
from tools.cle_followup_fusion import LEFT, pool
from tools.cle_followup_protocol import CLE, MEAN, SEEDS, STD, baseline, digest, initialize, metrics, write_json
from tools.cle_resume_odds import predict


ARMS={"student_control":"matched","student_haar_support":"haar_support","student_covariance":"matched"}
REFERENCE=Path("runs/followup/replayed_imagenet_odds/manifest.json")
TARGETS=Path("runs/followup/resumed_distillation_teacher")


def save_teacher(out):
    recipe=json.loads(REFERENCE.read_text())
    for seed in SEEDS:
        initialize(seed)
        loc=out/str(seed)
        loc.mkdir(parents=True,exist_ok=True)
        row=recipe["seeds"][str(seed)]
        model,bias,source,sha=baseline(seed)
        left,right=LEFT[recipe["left"]],LEFT[recipe["right"]]
        z,y,n=extract(model,"train",left)
        del model
        p=pool(z,tuple(range(len(left))),bias)
        q=[]
        lineage={}
        for arm in recipe["arms"]:
            model,stamp=build(arm,seed,row["sources"][arm])
            z,labels,names=extract(model,"train",right)
            del model
            if not np.array_equal(y,labels) or n!=names:
                raise ValueError("Teacher evidence does not match training images")
            q.append(pool(z,tuple(range(len(right))),np.zeros(3)))
            lineage[arm]=stamp
        result=predict(p,q,np.asarray(row["coefficients"]),recipe["form"])
        all_probs=np.stack([p,*q],axis=1).clip(1e-12)
        consensus=all_probs.mean(1,keepdims=True)
        divergence=(all_probs*(np.log(all_probs)-np.log(consensus))).sum(2).mean(1)
        reliability=np.exp(-3.*divergence)
        np.savez(loc/"targets.npz",probabilities=result,reliability=reliability,
                 labels=y,paths=n)
        write_json(loc/"source.json",{"seed":seed,"baseline":str(source),"sha256":sha,
                   "experts":lineage,"recipe_sha256":digest(REFERENCE),
                   "fit_split":"val","teacher_image_split":"train"})
        print("teacher",seed,flush=True)


class DistillData(CLE):
    def __init__(self,seed):
        t=transforms
        process=t.Compose([t.Resize(256,interpolation=t.InterpolationMode.BICUBIC),
                           t.RandomCrop(224),t.RandomHorizontalFlip(),t.RandomVerticalFlip(),
                           t.RandomApply([t.ColorJitter(brightness=.11,contrast=.13)],p=.65),
                           t.ToTensor(),t.Normalize(MEAN,STD)])
        super().__init__("train",process)
        path=TARGETS/str(seed)/"targets.npz"
        with np.load(path) as f:
            if self.names!=f["paths"].tolist() or not np.array_equal(self.labels,f["labels"]):
                raise ValueError("Distillation target cases do not match")
            p=f["probabilities"].astype(np.float64).clip(1e-10)
            p=p**(1./1.8)
            p=p/p.sum(1,keepdims=True)
            self.probs=p.astype(np.float32)
            self.reliability=f["reliability"].astype(np.float32)

    def __getitem__(self,index):
        x,y=super().__getitem__(index)
        return x,y,self.probs[index],self.reliability[index]


def train(mode,seed,out,epochs):
    initialize(seed)
    base,bias,source,sha=baseline(seed)
    model=adapt(base,ARMS[mode]).cuda()
    if mode=="student_covariance":
        model=bridge(model)
    parts=[[],[]]
    for name,v in model.named_parameters():
        altered=name.endswith((".mix",".cov_mix"))
        late=name.startswith(("stages.3.","downsample_layers.3.","head.","norm."))
        spatial=name.endswith(".egb_g") or (".scg." in name and ".c3." in name)
        v.requires_grad_(altered or late or spatial)
        if v.requires_grad:
            parts[int(altered)].append(v)
    parameters=[v for group in parts for v in group]
    opt=torch.optim.AdamW([{"params":group,"lr":lr} for group,lr in zip(parts,(8e-5,.008),strict=True)
                           if group],weight_decay=.035)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=2e-6)
    d=DistillData(seed)
    loader=DataLoader(d,batch_size=20,shuffle=True,num_workers=2,pin_memory=True,persistent_workers=True,
                      generator=torch.Generator().manual_seed(seed))
    best=(-1.,float("-inf"))
    checkpoint=out/"best.pth"
    with (out/"history.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("epoch","train_loss","val_native_f1","val_quartet_f1","val_nll"))
        for epoch in range(epochs+1):
            total=0.
            if epoch:
                model.train()
                for x,y,p,reliability in loader:
                    x,y,p,r=(item.cuda(non_blocking=True) for item in (x,y,p,reliability))
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        z=model(x).float()
                        kl=F.kl_div((z/1.8).log_softmax(1),p,reduction="none").sum(1)*1.8**2
                        ce=F.cross_entropy(z,y,label_smoothing=.015)
                        loss=ce+.80*(r*kl).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters,3.,error_if_nonfinite=True)
                    opt.step()
                    total+=float(loss.detach())*len(y)
                schedule.step()
            model.eval()
            z,y,_=extract(model,"val",range(4))
            p=pool(z,(0,),bias)
            q=pool(z,tuple(range(4)),bias)
            f1=metrics(y,p)["macro_f1"]
            nll=-float(np.log(p[np.arange(len(y)),y].clip(1e-12)).mean())
            row=(epoch,total/len(d),f1,metrics(y,q)["macro_f1"],nll)
            w.writerow(row)
            f.flush()
            print(seed,mode,*row,flush=True)
            if (f1,-nll)>best:
                best,chosen=(f1,-nll),epoch
                temp=out/"best.tmp"
                torch.save(model.state_dict(),temp)
                temp.replace(checkpoint)
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    for split in ("val","test"):
        z,y,n=extract(model,split,range(8))
        np.savez(out/f"{split}.npz",logits=z,labels=y,paths=n)
    write_json(out/"source.json",{"seed":seed,"mode":mode,"epoch":chosen,
        "class_bias":bias.tolist(),"weight":str(checkpoint),"sha256":digest(checkpoint),
        "source":str(source),"source_sha256":sha,"teacher_sha256":digest(TARGETS/str(seed)/"targets.npz"),
        "teacher":json.loads((TARGETS/str(seed)/"source.json").read_text())})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--mode",choices=ARMS)
    parser.add_argument("--epochs",type=int,default=7)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        save_teacher(args.out)
    elif args.seed is not None and args.mode:
        train(args.mode,args.seed,args.out,args.epochs)
    else:
        parser.error("Specify --prepare or both --seed and --mode")
