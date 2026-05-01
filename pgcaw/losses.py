from __future__ import annotations
import torch
from .stft_loss import MultiResolutionSTFTLoss


def feature_matching_loss(real_feats, fake_feats):
    loss = 0.0
    for r, f in zip(real_feats, fake_feats):
        loss = loss + (r.mean(dim=-1) - f.mean(dim=-1)).abs().mean()
    return loss


def reconstruction_loss(pred: torch.Tensor, target: torch.Tensor):
    return (pred - target).abs().mean()


class CompositeLoss:
    def __init__(self):
        self.stft = MultiResolutionSTFTLoss()

    def __call__(self, pred, target):
        return reconstruction_loss(pred, target) + self.stft(pred, target)
