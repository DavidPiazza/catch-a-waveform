import torch
from pgcaw.pqmf import PQMF


def test_pqmf_reconstruction():
    pqmf = PQMF(4)
    x = torch.randn(2, 1, 1024)
    y = pqmf.synthesis(pqmf.analysis(x))
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
