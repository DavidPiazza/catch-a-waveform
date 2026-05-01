from __future__ import annotations
import torch
from torch import nn


class LearnedBasisGranularRenderer(nn.Module):
    def __init__(self, bands: int = 4, basis_size: int = 32, grain_size: int = 64):
        super().__init__()
        self.bands = bands
        self.grain_size = grain_size
        self.basis = nn.Parameter(torch.randn(bands, basis_size, grain_size) * 0.01)
        self.proj = nn.Conv1d(bands, bands * basis_size, kernel_size=1)

    def forward(self, band_audio: torch.Tensor) -> torch.Tensor:
        # [B,C,T] -> [B,C,T]
        b, c, t = band_audio.shape
        weights = self.proj(band_audio).view(b, c, -1, t).softmax(dim=2)
        atoms = self.basis.unsqueeze(0).unsqueeze(-1)  # [1,C,K,G,1]
        grains = (weights.unsqueeze(3) * atoms).sum(dim=2)  # [B,C,G,T]
        out = grains.mean(dim=2)
        return out


class ParametricGranularRenderer(nn.Module):
    def __init__(self, bands: int = 4):
        super().__init__()
        self.net = nn.Conv1d(bands, bands, 3, padding=1)

    def forward(self, x):
        return self.net(x)


class SourceDictionaryRenderer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x
