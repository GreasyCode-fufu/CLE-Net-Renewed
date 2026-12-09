"""Contrast-selective CLE residuals with local DC cancellation."""
import torch
from torch import nn
from torch.nn import functional as F

from models.optimize.cle_phase_strips import haar_components, local, mean_map


def contrast_field(x):
    x = x.float()
    # First and second scale horizontal and vertical responses are on the same lattice.
    dx, dy, _ = haar_components(x)
    sx, sy, _ = haar_components(local(x))
    energy = local(dx.square() + dy.square())
    coarse = local(sx.square() + sy.square())
    inner = local(dx * sx + dy * sy)
    agreement = (inner / (energy * coarse + 1e-8).sqrt()).clamp(0., 1.)
    texture = torch.log1p(energy / (mean_map(energy) + 1e-5))
    contrast = agreement * (texture - mean_map(texture))
    return (contrast - mean_map(contrast)).tanh()


def dc_free(x, op):
    weight = op.weight.float()
    # For each available output support, use the same nonnegative mass to estimate its local mean.
    mass_kernel = weight.abs() + 1e-5
    image = x.float()
    field = torch.ones_like(image[:1])
    with torch.autocast(x.device.type, enabled=False):
        def convolve(value, kernel):
            return F.conv2d(value, kernel, padding=op.padding, groups=op.groups)
        mass = convolve(field, mass_kernel)
        center = convolve(image, mass_kernel) / mass
        detail = convolve(image, weight) - center * convolve(field, weight)
    return detail.to(x.dtype)


class ContrastFieldBlock(nn.Module):
    def __init__(self, block, edge, strip):
        super().__init__()
        self.base = block
        channels = block.dwconv.out_channels
        self.edge_mix = nn.Parameter(block.dwconv.weight.new_zeros(1, channels, 1, 1)) if edge else None
        self.strip_mix = nn.Parameter(block.dwconv.weight.new_zeros(1, channels, 1, 1)) if strip else None

    def forward(self, x):
        base = self.base
        spatial = base.dwconv(x)
        if base.use_egb:
            edge = base.egb(spatial)
            if self.edge_mix is None:
                spatial = spatial + base.egb_g * edge * spatial
            else:
                change = .30 * self.edge_mix.tanh() * contrast_field(spatial)
                spatial = spatial + (base.egb_g * edge + change) * spatial
        if base.use_scg:
            detail = base.scg(spatial)
            if self.strip_mix is not None:
                short = base.scg.c0(spatial)
                h = dc_free(short, base.scg.c1)
                v = dc_free(short, base.scg.c2)
                channel_scale = (mean_map(short.float().square()) + 1e-5).sqrt()
                # Keep the correction on the same activation scale as the existing strip branch.
                compensated = (.5 * (h.float()+v.float())/channel_scale).tanh() * channel_scale
                detail = detail + (.35 * self.strip_mix.tanh() * compensated).to(detail.dtype)
            spatial = spatial + detail
        features = base.norm(spatial.permute(0, 2, 3, 1))
        features = base.pwconv2(base.act(base.pwconv1(features)))
        if base.gamma is not None:
            features = base.gamma * features
        return x + base.drop_path(features.permute(0, 3, 1, 2))


FIELD_MODES = ("field_control", "field_edge", "field_strip", "field_joint")


def attach(model, mode):
    if mode not in FIELD_MODES:
        raise ValueError(mode)
    for index in (1, 2):
        for i, block in enumerate(model.stages[index]):
            edge = mode in ("field_edge", "field_joint")
            strip = block.use_scg and mode in ("field_strip", "field_joint")
            if edge or strip:
                model.stages[index][i] = ContrastFieldBlock(block, edge, strip)
    return model
