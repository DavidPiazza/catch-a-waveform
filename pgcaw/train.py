from __future__ import annotations
import torch
from .audio import choose_device
from .models import PQMFGranularCAW
from .trainer import Trainer


def run_smoke_train(steps: int = 2, length: int = 2048):
    device = choose_device("auto")
    model = PQMFGranularCAW()
    trainer = Trainer(model, device)
    for _ in range(steps):
        t = torch.linspace(0, 20, length).unsqueeze(0).unsqueeze(0)
        x = torch.sin(t).to(device)
        trainer.train_step(x)
    return trainer


if __name__ == "__main__":
    run_smoke_train()
