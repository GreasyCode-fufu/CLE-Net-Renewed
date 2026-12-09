"""Stationary Haar edge guidance and finite-support strip adaptation for CLE-Net."""
import torch
from torch import nn
from torch.nn import functional as F


def mean_map(x):
    return x.mean((-2, -1), keepdim=True)


def local(x, window=3):
    return F.avg_pool2d(x, window, 1, window // 2, count_include_pad=False)


def haar_components(x):
    # Average over overlapping windows to keep the edge evidence on the input lattice.
    p = F.pad(x.float(), (0, 1, 0, 1), mode="replicate")
    a, b = p[..., :-1, :-1], p[..., :-1, 1:]
    c, d = p[..., 1:, :-1], p[..., 1:, 1:]
    return .5 * (a - b + c - d), .5 * (a + b - c - d), .5 * (a - b - c + d)


def modulation(x):
    dx, dy, diagonal = haar_components(x)
    xx, yy, xy = local(dx.square()), local(dy.square()), local(dx * dy)
    trace = xx + yy
    coherence = ((xx - yy).square() + 4 * xy.square() + 1e-10).sqrt() / (trace + 1e-5)
    energy = trace + .4 * local(diagonal.square())
    prominence = (energy - mean_map(energy)) / (energy + mean_map(energy) + 1e-5)
    return prominence * coherence.clamp(0., 1.)


class HaarEGB(nn.Module):
    def __init__(self, base, channels):
        super().__init__()
        self.base = base
        self.mix = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        old = self.base(x)
        # For a in [-1,1], a p(1-p) stays inside the original [0,1] gate range.
        change = self.mix.tanh() * modulation(x)
        return old + .65 * change * old * (1. - old)


def supported(op, x):
    raw = op(x)
    bias = op.bias[None, :, None, None] if op.bias is not None else 0.
    absolute = op.weight.float().abs()
    height,width = x.shape[-2:]
    field = torch.ones((1, x.shape[1], height, width), device=x.device, dtype=torch.float32)
    with torch.autocast(x.device.type, enabled=False):
        mass = F.conv2d(field, absolute, padding=op.padding, groups=op.groups)
    total = absolute.sum((1, 2, 3))[None, :, None, None]
    correction = ((total + 1e-7) / (mass + 1e-7)).clamp(1., 1.45)
    return ((raw.float() - bias) * correction + bias).to(raw.dtype)


class SupportSCG(nn.Module):
    def __init__(self, base, channels):
        super().__init__()
        self.base = base
        self.mix = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        branch = self.base
        short = branch.c0(x)
        old = branch.c2(branch.c1(short))
        support = supported(branch.c2, supported(branch.c1, short))
        extra = (support - old).float()
        change = .55 * self.mix.tanh() * (extra - mean_map(extra))
        return branch.c3(old + change.to(old.dtype))


NEW_MODES = ("matched", "haar", "support", "haar_support")


def adapt(model, mode):
    if mode not in NEW_MODES:
        raise ValueError(mode)
    for stage in model.stages[1:]:
        for block in stage:
            channels = block.dwconv.weight.shape[0]
            if block.use_egb and mode in ("haar", "haar_support"):
                block.egb = HaarEGB(block.egb, channels)
            if block.use_scg and mode in ("support", "haar_support"):
                block.scg = SupportSCG(block.scg, channels)
    return model
