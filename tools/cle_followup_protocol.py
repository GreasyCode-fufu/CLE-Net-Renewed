"""Dataset and checkpoint lineage for the second CLE-Net tuning round."""
import hashlib
import json
from pathlib import Path
import os
import random
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import compute_metrics,load_test_data
from models.optimize.cle_pfesa import cle_pfesa_contrast_scharr

LOCK=json.loads((ROOT/"protocol_lock.json").read_text())
DATA=Path(os.environ.get("CLE_DATA_ROOT",ROOT/"data/cle_ac_v1")).resolve()
CHECKPOINTS=Path(os.environ.get("CLE_CHECKPOINT_DIR",ROOT/"checkpoints")).resolve()
ARTIFACTS=json.loads((ROOT/"artifacts.json").read_text())
SEEDS=(42,43,44)
CLASSES=("Benign_lesions","Malignant_lesions","body_of_stomach_normal")
MEAN=(.485,.456,.406)
STD=(.229,.224,.225)


def initialize(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def image_transform(side=256):
    return transforms.Compose([transforms.Resize(side,interpolation=transforms.InterpolationMode.BICUBIC),
                               transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])


class CLE(Dataset):
    def __init__(self,split,process=None):
        self.root=DATA/split
        self.paths,self.labels=load_test_data(self.root,CLASSES)
        self.names=[str(Path(p).relative_to(self.root)) for p in self.paths]
        self.process=process or image_transform()
        if len(self.paths)!={"train":2077,"val":427,"test":576}[split]:
            raise ValueError(f"CLE image count differs for {split}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,index):
        with Image.open(self.paths[index]) as image:
            return self.process(image.convert("RGB")),int(self.labels[index])


def checked_checkpoint(seed, arm):
    weights=CHECKPOINTS/f"seed{seed}"/f"{arm}.pth"
    if not weights.is_file():
        raise FileNotFoundError(f"Provide {weights} from an authorized checkpoint collection")
    actual=digest(weights)
    if actual!=ARTIFACTS[str(seed)][arm]:
        raise ValueError(f"Checkpoint digest differs for {seed}/{arm}")
    return weights,actual


def baseline(seed,device="cuda"):
    weights,actual=checked_checkpoint(seed,"baseline")
    state=torch.load(weights,map_location="cpu",weights_only=True)
    bias=state.pop("fitted_class_bias")
    model=cle_pfesa_contrast_scharr(3)
    model.load_state_dict(state)
    return model.to(device).eval(),bias.numpy(),weights,actual


def metrics(y,p):
    row=compute_metrics(y,p.argmax(1),p,len(CLASSES),CLASSES)
    row["confusion_matrix"]=row["confusion_matrix"].tolist()
    return row


def write_json(path,value):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)
