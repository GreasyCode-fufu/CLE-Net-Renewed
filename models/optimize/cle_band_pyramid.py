"""Spatial frequency selection for CLE-Net with a short/long strip partition."""
import torch
from torch import nn
from torch.nn import functional as F

from models.optimize.cle_phase_strips import mean_map


PYRAMID_MODES=("pyramid_edge","pyramid_context","pyramid_joint")


def average(x,k):
    m=F.avg_pool2d(x,(1,k),stride=1,padding=(0,k//2),count_include_pad=False)
    return F.avg_pool2d(m,(k,1),stride=1,padding=(k//2,0),count_include_pad=False)


def decompose(x):
    local=average(x,3)
    low=average(local,5)
    return x-local,local-low,low


def local_energy(x):
    return average(x.square(),3).clamp_min(0.)


class PyramidEdge(nn.Module):
    def __init__(self,base,channels,reference):
        super().__init__()
        self.base=base
        self.mix=nn.Parameter(reference.new_zeros(1,channels,1,1))
        self.band_logits=nn.Parameter(reference.new_zeros(1,2,channels,1,1))

    def forward(self,x):
        gate=self.base(x)
        very_high,band,low=decompose(x.float())
        detail=torch.stack((local_energy(very_high),local_energy(band)),1)
        baseline=mean_map(detail)
        relative=(detail-baseline)/(detail+baseline+1e-5)
        # Estimate scale support from a normalized neighborhood, independent of common exposure gain.
        q=(detail+1e-5).log()-(baseline+1e-5).log()
        allocation=(self.band_logits+.5*q.clamp(-4.,4.)).softmax(1)
        structure=local_energy(low-mean_map(low))
        support=structure/(structure+mean_map(detail.sum(1))+1e-5)
        boost=(allocation*relative).sum(1)*support
        return gate+.65*self.mix.tanh()*boost*gate*(1.-gate)


class PyramidStrip(nn.Module):
    def __init__(self,base,channels,reference):
        super().__init__()
        self.base=base
        self.mix=nn.Parameter(reference.new_zeros(1,channels,1,1))

    def forward(self,x):
        branch=self.base
        local=branch.c0(x)
        standard=branch.c2(branch.c1(local))
        high,mid,deep=decompose(local.float())
        bulk=(mid+deep).to(local.dtype)
        context=branch.c2(branch.c1(bulk))
        # Bias is shared and cancels in subtracting the ordinary branch.
        diff=(context-standard).float()
        centered=diff-mean_map(diff)
        support=local_energy(mid)/(local_energy(high)+local_energy(mid)+1e-5)
        delta=.50*self.mix.tanh()*centered*(.35+.65*support)
        return branch.c3(standard+delta.to(standard.dtype))


def attach_pyramid(model,mode):
    if mode not in PYRAMID_MODES:
        raise ValueError(mode)
    for stage in model.stages[1:]:
        block=stage[-1]
        weight=block.dwconv.weight
        channels=weight.shape[0]
        if block.use_egb and mode in ("pyramid_edge","pyramid_joint"):
            block.egb=PyramidEdge(block.egb,channels,weight)
        if block.use_scg and mode in ("pyramid_context","pyramid_joint"):
            block.scg=PyramidStrip(block.scg,channels,weight)
    return model
