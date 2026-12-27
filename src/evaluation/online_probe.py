from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.methods.base import BaseJEPAMethod
from src.utils.device import autocast_context


class OnlineLinearProbe(nn.Module):
    """Detached online linear classifier updated jointly during SSL pretraining."""

    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features.detach())


@torch.inference_mode()
def evaluate_online_probe(
    model: BaseJEPAMethod,
    probe: OnlineLinearProbe,
    val_loader: DataLoader,
    device: torch.device,
    precision: str = "fp32",
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    probe.eval()
    correct = 0
    total = 0
    for imgs, labels in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast_context(device, precision):
            feats = model.extract_features(imgs)
            logits = probe(feats)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    if was_training:
        model.train()
    probe.train()
    return {"online_probe_top1": 100.0 * correct / max(1, total)}
