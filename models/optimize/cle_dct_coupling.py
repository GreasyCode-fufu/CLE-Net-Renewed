"""Fixed DCT-axis statistics for adaptive CLE edge gates and strips."""
import math
import torch
from torch import nn

from models.optimize.cle_phase_strips import mean_map


DCT_MODES=("dct_edge","dct_context","dct_joint")


def axis_basis(extent,x):
    orders=torch.arange(1,4,device=x.device,dtype=torch.float32)
    samples=torch.arange(extent,device=x.device,dtype=torch.float32)+.5
    return (samples[:,None]*orders[None,:]*(math.pi/extent)).cos()*math.sqrt(2./extent)


def band_statistics(x):
    """Compute relative low axial energy and a signed horizontal/vertical difference."""
    field=x.float()
    height,width=field.shape[-2:]
    h=axis_basis(height,field)
    w=axis_basis(width,field)
    with torch.autocast(x.device.type,enabled=False):
        horizontal=field.mean(-2) @ w * math.sqrt(height)
        vertical=field.mean(-1) @ h * math.sqrt(width)
    ex=horizontal.square().sum(-1)[...,None,None]
    ey=vertical.square().sum(-1)[...,None,None]
    centered=field-mean_map(field)
    total=centered.square().sum((-2,-1),keepdim=True)
    low=((ex+ey)/(total+1e-5)).clamp(0.,1.)
    signed=((ex-ey)/(total+1e-5)).clamp(-1.,1.)
    return low,signed


class DCTEdge(nn.Module):
    def __init__(self,base,channels,reference):
        super().__init__()
        self.base=base
        self.mix=nn.Parameter(reference.new_zeros(1,channels,1,1))

    def forward(self,x):
        core=self.base(x)
        low,_=band_statistics(x)
        # In an almost constant channel the band energy is zero, as is the correction.
        taper=((low+1e-6).sqrt()-1e-3)*torch.tanh(4.*(low-.16))
        return core+.70*self.mix.tanh()*taper*core*(1.-core)


class DCTStrip(nn.Module):
    def __init__(self,base,channels,reference):
        super().__init__()
        self.base=base
        self.mix=nn.Parameter(reference.new_zeros(1,channels,1,1))

    def forward(self,x):
        branch=self.base
        local=branch.c0(x)
        horizontal=branch.c1(local)
        vertical=branch.c2(local)
        cross=branch.c2(horizontal)
        _,signed=band_statistics(local)
        # Both the score and the signed strip difference invert when the axes and strip kernels are exchanged together.
        contrast=(vertical-horizontal).float()
        contrast=contrast-mean_map(contrast)
        correction=.55*self.mix.tanh()*signed*contrast
        return branch.c3(cross+correction.to(cross.dtype))


def apply_dct(model,mode):
    if mode not in DCT_MODES:
        raise ValueError(mode)
    for stage in model.stages[2:]:
        for block in (stage[-1],):
            weight=block.dwconv.weight
            channels=weight.shape[0]
            if block.use_egb and mode in ("dct_edge","dct_joint"):
                block.egb=DCTEdge(block.egb,channels,weight)
            if block.use_scg and mode in ("dct_context","dct_joint"):
                block.scg=DCTStrip(block.scg,channels,weight)
    return model
