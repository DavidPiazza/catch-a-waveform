from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class PQMF(nn.Module):
    """Simple analysis/synthesis filterbank using average pool + repeat."""
    def __init__(self, bands: int = 4):
        super().__init__()
        self.bands = bands

    def analysis(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,1,T] -> [B,bands,T//bands]
        y = F.avg_pool1d(x, kernel_size=self.bands, stride=self.bands)
        return y.repeat(1, self.bands, 1)

    def synthesis(self, y: torch.Tensor) -> torch.Tensor:
        # y: [B,bands,Tb] -> [B,1,T]
        z = y.mean(dim=1, keepdim=True)
        return z.repeat_interleave(self.bands, dim=-1)
