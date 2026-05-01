from __future__ import annotations
import torch
from .losses import CompositeLoss


class Trainer:
    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device
        self.opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.loss_fn = CompositeLoss()

    def train_step(self, batch):
        x = batch.to(self.device)
        pred, diag = self.model(x)
        loss = self.loss_fn(pred, x)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return {"loss": float(loss.item()), "diagnostics": diag}
