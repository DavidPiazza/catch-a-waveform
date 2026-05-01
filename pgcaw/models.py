from __future__ import annotations
import torch
from torch import nn
from .pqmf import PQMF
from .granular import LearnedBasisGranularRenderer, ParametricGranularRenderer, SourceDictionaryRenderer


class PatchDiscriminator(nn.Module):
    def __init__(self, channels: int = 1):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv1d(channels, 16, 7, padding=3),
            nn.Conv1d(16, 32, 7, padding=3),
            nn.Conv1d(32, 1, 3, padding=1),
        ])

    def forward(self, x):
        feats = []
        h = x
        for l in self.layers[:-1]:
            h = torch.relu(l(h))
            feats.append(h)
        logits = self.layers[-1](h)
        return logits, feats


class PQMFGranularCAW(nn.Module):
    def __init__(self, bands: int = 4, renderer: str = "learned_basis", use_fullband_disc: bool = False):
        super().__init__()
        self.pqmf = PQMF(bands=bands)
        if renderer == "learned_basis":
            self.renderer = LearnedBasisGranularRenderer(bands=bands)
        elif renderer == "parametric":
            self.renderer = ParametricGranularRenderer(bands=bands)
        else:
            self.renderer = SourceDictionaryRenderer()
        self.band_discriminators = nn.ModuleList([PatchDiscriminator(1) for _ in range(bands)])
        self.fullband_discriminator = PatchDiscriminator(1) if use_fullband_disc else None

    def forward(self, x):
        bands = self.pqmf.analysis(x)
        rendered = self.renderer(bands)
        recon = self.pqmf.synthesis(rendered)
        diagnostics = {
            "bands": bands,
            "rendered_bands": rendered,
            "fixed_noise_recon": self.pqmf.synthesis(bands.detach()),
        }
        return recon, diagnostics
