import torch
from pgcaw.stft_loss import MultiResolutionSTFTLoss


def test_stft_loss_identity_and_gradient():
    loss_fn = MultiResolutionSTFTLoss()
    x = torch.randn(1, 1, 2048, requires_grad=True)
    loss0 = loss_fn(x, x)
    assert loss0.item() < 1e-6
    y = x * 0.5
    loss = loss_fn(x, y)
    loss.backward()
    assert x.grad is not None
