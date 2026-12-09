"""Small, checkpoint-initialized PFESA variants for the CLE-Net EGB."""
import torch
from torch import nn
from torch.nn import functional as F

from models.optimize.convnext_cle2 import _PFECore, convnext_egb_scg


class TunedPFESA(_PFECore):
    def __init__(self, frequency, scharr, contrast=0, edge_consensus=0):
        super().__init__()
        self.frequency = frequency
        self.scharr = scharr
        self.contrast = contrast
        self.edge_consensus = edge_consensus
        if scharr is not None or edge_consensus:
            horizontal = torch.tensor([[3., 0., -3.], [10., 0., -10.], [3., 0., -3.]])
            self.register_buffer("scharr_kernel", torch.stack((horizontal, horizontal.T))[:, None] / 32,
                                 persistent=False)

    def _low_mask(self, h, w, device):
        if self.frequency is None:
            return super()._low_mask(h, w, device)
        ratio = self.base_ratio * (1 + 0.5 * self.frequency[0].tanh())
        ratio = ratio * min(h, w) / max(h, w)
        y = torch.linspace(-1, 1, h, device=device)
        x = torch.linspace(-1, 1, w, device=device)
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        return torch.exp(-(gy.square() + gx.square()) / (2 * ratio.square()))

    def _spatial_edges(self, x):
        batch, channels, h, w = x.shape
        grad = F.conv2d(F.pad(x.reshape(-1, 1, h, w), (1, 1, 1, 1), mode="reflect"),
                        self.scharr_kernel)
        edge = grad.abs().sum(dim=1).reshape(batch, channels, h, w)
        reference = edge.mean(dim=(-2, -1), keepdim=True)
        return (edge - reference) / (edge + reference + self.eps)

    def forward(self, feat):
        if self.frequency is None and self.scharr is None and not (self.contrast or self.edge_consensus):
            return super().forward(feat)
        x = feat.float()
        dims = (-2, -1)
        spectrum = torch.fft.fftshift(torch.fft.fftn(x, dim=dims), dim=dims)
        mask = self._low_mask(*x.shape[-2:], x.device)
        low = torch.fft.ifftn(torch.fft.ifftshift(spectrum * mask, dim=dims), dim=dims).abs()
        high = torch.fft.ifftn(torch.fft.ifftshift(spectrum * (1 - mask), dim=dims), dim=dims).abs()
        energy = low.square()
        centered = energy - energy.mean(dim=dims, keepdim=True)
        variance = energy.var(dim=dims, keepdim=True) + self.eps
        structure = torch.sigmoid(centered / variance)
        if self.contrast:
            structure = torch.lerp(structure, torch.sigmoid(centered / variance.sqrt()),
                                   self.contrast)
        edge = (high - high.mean(dim=dims, keepdim=True)).square() / (
            high.var(dim=dims, keepdim=True) + self.eps
        )
        if self.frequency is not None:
            structure = structure * (1 + self.frequency[1].tanh())
            edge = edge * (1 + self.frequency[2].tanh())
        if self.scharr is not None:
            edge = edge + self.scharr.tanh() * self._spatial_edges(x)
        if self.edge_consensus:
            edge = edge * (1 + self.edge_consensus * self._spatial_edges(x))
        return torch.sigmoid(structure + edge)


def _model(num_classes, frequency=False, scharr=False):
    model = convnext_egb_scg(num_classes)
    for index, stage in enumerate(model.stages):
        spectral = nn.Parameter(torch.zeros(3)) if frequency and index in (1, 2, 3) else None
        spatial = nn.Parameter(torch.zeros(())) if scharr and index == 1 else None
        if spectral is not None or spatial is not None:
            for block in stage:
                block.egb = TunedPFESA(spectral, spatial)
    return model


def cle_pfesa_frequency(num_classes):
    return _model(num_classes, frequency=True)


def cle_pfesa_scharr(num_classes):
    return _model(num_classes, scharr=True)


def cle_pfesa_combined(num_classes):
    return _model(num_classes, frequency=True, scharr=True)



class DCCenteredPFESA(_PFECore):
    """Align the Gaussian center to the zero-frequency bin."""

    def __init__(self, strength):
        super().__init__()
        self.strength = strength

    def _low_mask(self, h, w, device):
        # Keep the legacy grid spacing while moving its center to FFT's DC bin.
        step_y = 2 / (h - 1)
        step_x = 2 / (w - 1)
        y = (torch.arange(h, device=device) - h // 2) * step_y
        x = (torch.arange(w, device=device) - w // 2) * step_x
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        ratio = self.base_ratio * min(h, w) / max(h, w)
        centered = torch.exp(-(gy.square() + gx.square()) / (2 * ratio ** 2))
        return torch.lerp(super()._low_mask(h, w, device), centered, self.strength)


def _dc_model(num_classes, strength):
    model = convnext_egb_scg(num_classes)
    for stage in model.stages[1:3]:
        for block in stage:
            block.egb = DCCenteredPFESA(strength)
    return model


def cle_pfesa_dc_half(num_classes):
    return _dc_model(num_classes, 0.5)


def cle_pfesa_dc_full(num_classes):
    return _dc_model(num_classes, 1.0)



def _contrast_model(num_classes, contrast=0, edge_consensus=0, stages=(1, 2, 3)):
    model = convnext_egb_scg(num_classes)
    for index, stage in enumerate(model.stages[1:], start=1):
        amount = edge_consensus if index == 1 else 0
        amount_structure = contrast if index in stages else 0
        if amount_structure or amount:
            for block in stage:
                block.egb = TunedPFESA(None, None, contrast=amount_structure, edge_consensus=amount)
    return model


def cle_pfesa_contrast_half(num_classes):
    return _contrast_model(num_classes, contrast=0.5)


def cle_pfesa_contrast_full(num_classes):
    return _contrast_model(num_classes, contrast=1.0)


def cle_pfesa_scharr_confirm(num_classes):
    return _contrast_model(num_classes, edge_consensus=0.5)



class ChannelPFESA(TunedPFESA):
    """Learn which channels benefit from edge and structure guidance."""

    def __init__(self, channel_mix, edge_consensus):
        super().__init__(None, None, edge_consensus=edge_consensus)
        self.channel_mix = channel_mix
        self.original = _PFECore()

    def forward(self, feat):
        base = super().forward(feat) if self.edge_consensus else self.original(feat)
        # A channel can raise or lower its PFESA response by up to 40%.
        return base * (1 + 0.4 * self.channel_mix.tanh())


def _channel_model(num_classes, spatial=False):
    model = convnext_egb_scg(num_classes)
    for index, stage in enumerate(model.stages[1:], start=1):
        channels = stage[0].dwconv.out_channels
        mix = nn.Parameter(torch.zeros(1, channels, 1, 1))
        for block in stage:
            block.egb = ChannelPFESA(mix, edge_consensus=0.5 if spatial and index == 1 else 0)
    return model


def cle_pfesa_channel(num_classes):
    return _channel_model(num_classes)


def cle_pfesa_channel_scharr(num_classes):
    return _channel_model(num_classes, spatial=True)



def cle_pfesa_contrast_scharr(num_classes):
    return _contrast_model(num_classes, contrast=1.0, edge_consensus=0.5)



def cle_pfesa_contrast_shallow(num_classes):
    return _contrast_model(num_classes, contrast=1.0, stages=(1,))


def cle_pfesa_contrast_deep(num_classes):
    return _contrast_model(num_classes, contrast=1.0, stages=(2, 3))
