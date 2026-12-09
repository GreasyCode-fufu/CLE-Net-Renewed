"""Read independently trained, same-seed CLE-Net checkpoints into a matched view bank."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tools.cle_followup_bank import extract
from tools.cle_followup_protocol import SEEDS,baseline,checked_checkpoint,initialize,write_json
from models.optimize.cle_followup import upgrade
from models.optimize.cle_covariance_bridge import bridge
from models.optimize.cle_dct_coupling import DCT_MODES, apply_dct
from models.optimize.cle_band_pyramid import PYRAMID_MODES, attach_pyramid
from models.optimize.cle_contrast_fields import FIELD_MODES, attach
from models.optimize.cle_phase_strips import NEW_MODES, adapt


IMAGENET={"imagenet_control":"matched","imagenet_haar_support":"haar_support",
          "ema_control":"matched","ema_haar_support":"haar_support",
          "student_control":"matched","student_haar_support":"haar_support"}


HISTORICAL={
 "distilled":("continuous_kd","cle_kd_s4"),
 "selective":("continuous_selectivekd","cle_kd_selective"),
 "photo":("continuous_retrain","cle_full_photometric"),
 "scratch":("continuous_retrain","cle_full_retrain"),
 "soup":("continuous_fullsoup","cle_full_soup_anchor"),
}


def build(name,seed,metadata=None):
    model,bias,source,sha=baseline(seed)
    if name=="baseline":
        return model,{"seed":seed,"arm":name,"weight":str(source),"sha256":sha,"bias":bias.tolist()}
    if name not in ("scratch","imagenet_haar_support"):
        raise ValueError(f"Unsupported public inference expert: {name}")
    weights,actual=checked_checkpoint(seed,name)
    if metadata is not None and actual!=metadata["sha256"]:
        raise ValueError(f"Checkpoint digest mismatch for {seed}/{name}")
    if name=="imagenet_haar_support":
        model=adapt(model,"haar_support").cuda()
        bias=np.zeros(3)
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model.eval(),{"seed":seed,"arm":name,"weight":str(weights),"sha256":actual,
                         "bias":bias.tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=tuple(HISTORICAL),default=tuple(HISTORICAL))
    a=p.parse_args()
    initialize(a.seed)
    for arm in a.arms:
        loc=a.out/arm/str(a.seed)
        loc.mkdir(parents=True,exist_ok=True)
        model,meta=build(arm,a.seed)
        for split in ("val","test"):
            z,y,n=extract(model,split,range(8))
            np.savez(loc/f"{split}.npz",logits=z,labels=y,paths=n)
        write_json(loc/"source.json",meta)
        print(arm,a.seed,flush=True)


if __name__=="__main__":
    main()
