"""A grouped EGB/SCG correlation bridge with a zero-initialized residual."""
import torch
from torch import nn
from torch.nn import functional as F


def centered(x):
    return x-x.mean(-1,keepdim=True)


class CovarianceBridge(nn.Module):
    def __init__(self,base,group_size=16):
        super().__init__()
        self.base=base
        channels=base.dwconv.out_channels
        if channels%group_size:
            raise ValueError("Channel count must partition into complete covariance groups")
        self.group_size=group_size
        self.groups=channels//group_size
        self.cov_mix=nn.Parameter(base.dwconv.weight.new_zeros(1,self.groups,1,1))

    def transfer(self,gate,residual):
        size=residual.shape
        x=residual.float().reshape(size[0],self.groups,self.group_size,-1)
        e=gate.float().reshape_as(x)
        x=centered(x)
        e=centered(e)
        with torch.autocast(residual.device.type,enabled=False):
            q=F.normalize(x,dim=-1,eps=1e-4)
            k=F.normalize(e,dim=-1,eps=1e-4)
            alignment=((q@k.transpose(-2,-1))/.35).softmax(-1)
            update=alignment@x-x
        variation=.45*self.cov_mix.tanh()*update
        return residual+variation.reshape(size).to(residual.dtype)

    def forward(self,x):
        b=self.base
        dw=b.dwconv(x)
        e=b.egb(dw)
        gated=dw+b.egb_g*e*dw
        response=b.scg(gated)
        out=gated+self.transfer(e,response)
        out=b.pwconv2(b.act(b.pwconv1(b.norm(out.permute(0,2,3,1)))))
        if b.gamma is not None:
            out=b.gamma*out
        return x+b.drop_path(out.permute(0,3,1,2))


def bridge(model):
    for stage in model.stages[2:]:
        stage[-1]=CovarianceBridge(stage[-1])
    return model
