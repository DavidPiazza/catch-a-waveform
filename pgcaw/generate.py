from __future__ import annotations
import torch
from .models import PQMFGranularCAW
from .audio import write_wav


def generate_to_wav(path: str, length: int = 4096, sample_rate: int = 16000):
    model = PQMFGranularCAW().eval()
    x = torch.randn(1, 1, length) * 0.05
    with torch.no_grad():
        y, _ = model(x)
    write_wav(path, y, sample_rate=sample_rate)


if __name__ == "__main__":
    generate_to_wav("generated.wav")
