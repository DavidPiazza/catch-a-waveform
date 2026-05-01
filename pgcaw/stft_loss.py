from __future__ import annotations
import torch
from torch import nn


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(256, 512), hop_sizes=(64, 128), win_lengths=(256, 512)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            wx = torch.stft(x.squeeze(1), n_fft=n_fft, hop_length=hop, win_length=win, return_complex=True)
            wy = torch.stft(y.squeeze(1), n_fft=n_fft, hop_length=hop, win_length=win, return_complex=True)
            loss = loss + (wx.abs() - wy.abs()).abs().mean()
        return loss / len(self.fft_sizes)
