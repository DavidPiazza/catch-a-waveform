import torch
from pgcaw.granular import LearnedBasisGranularRenderer


def test_granular_shape_and_gradient():
    m = LearnedBasisGranularRenderer(bands=4)
    x = torch.randn(2, 4, 128, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape
    y.mean().backward()
    assert x.grad is not None
