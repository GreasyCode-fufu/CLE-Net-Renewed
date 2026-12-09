"""EGB signed spectral agreement and SCG boundary adaptation for CLE-Net."""
import torch
from torch import nn
from torch.nn import functional as F


def local_average(x):
    return F.avg_pool2d(x,3,1,1,count_include_pad=False)


def spectral_evidence(x,coherence):
    """Separate a real low-frequency component and a phase-aligned residual."""
    h,w=x.shape[-2:]
    dy=torch.fft.fftfreq(h,device=x.device)[:,None]
    dx=torch.fft.rfftfreq(w,device=x.device)[None,:]
    radius=dx.square()+dy.square()
    s=torch.fft.rfft2(x.float())
    low=torch.fft.irfft2(s*torch.exp(-radius/(2*.07**2)),s=(h,w))
    high=x.float()-low
    squared=low.square()
    structure=(squared-squared.mean((-1,-2),keepdim=True))/(squared.var((-1,-2),keepdim=True,correction=0)+1e-5).sqrt()
    high=high-high.mean((-1,-2),keepdim=True)
    edge=high.square()/(high.var((-1,-2),keepdim=True,correction=0)+1e-5)
    if coherence:
        smooth=torch.fft.irfft2(s*torch.exp(-radius/(2*.16**2)),s=(h,w))
        middle=smooth-low
        cross=local_average(high*middle)
        denominator=(local_average(high.square())*local_average(middle.square())+1e-6).sqrt()
        reliability=(cross/denominator).clamp(0.,1.)
        edge=edge*(.45+.55*reliability)
    return (structure.sigmoid()+edge.clamp_max(9.)).sigmoid()


class EGBResidual(nn.Module):
    def __init__(self,base,coherence):
        super().__init__()
        self.base=base
        self.coherence=coherence
        self.gate=nn.Parameter(torch.zeros(()))

    def forward(self,x):
        old=self.base(x)
        correction=spectral_evidence(x,self.coherence)-old
        return old+.70*self.gate.tanh()*correction


def reflected_indices(size,pad,device):
    if size==1:
        return torch.zeros(1+2*pad,dtype=torch.long,device=device)
    p=torch.arange(-pad,size+pad,device=device)
    p=p.remainder(2*(size-1))
    return torch.minimum(p,2*(size-1)-p)


def reflect_conv(op,x):
    py,px=op.padding
    if py:
        x=x.index_select(-2,reflected_indices(x.shape[-2],py,x.device))
    if px:
        x=x.index_select(-1,reflected_indices(x.shape[-1],px,x.device))
    return F.conv2d(x,op.weight,op.bias,groups=op.groups)


class SCGBoundary(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.gate=nn.Parameter(torch.zeros(()))

    def forward(self,x):
        base=self.base
        short=base.c0(x)
        ordinary=base.c2(base.c1(short))
        reflected=reflect_conv(base.c2,reflect_conv(base.c1,short))
        # Both branches use the same learned kernels. Only the extension differs.
        w=.60*self.gate.tanh()
        return base.c3(ordinary+w*(reflected-ordinary))


MODES=("control","signed","coherence","boundary","joint")


def upgrade(model,mode):
    if mode not in MODES:
        raise ValueError(mode)
    for stage in model.stages[1:]:
        for block in stage:
            if mode in ("signed","coherence","joint") and block.use_egb:
                block.egb=EGBResidual(block.egb,mode!="signed")
            if mode in ("boundary","joint") and block.use_scg:
                block.scg=SCGBoundary(block.scg)
    return model
