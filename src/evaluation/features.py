from typing import Tuple
import torch
from torch.utils.data import DataLoader

from src.methods.base import BaseJEPAMethod
from src.utils.device import autocast_context


@torch.inference_mode()
def extract_dataset_features(
    model: BaseJEPAMethod,
    dataloader: DataLoader,
    device: torch.device,
    precision: str = "fp32",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract (N, D) float32 features and (N,) int64 labels on CPU for fair downstream evaluation."""
    was_training = model.training
    model.eval()
    all_feats, all_labels = [], []

    for imgs, labels in dataloader:
        imgs = imgs.to(device, non_blocking=True)
        with autocast_context(device, precision):
            feats = model.extract_features(imgs)
        all_feats.append(feats.float().cpu())
        all_labels.append(labels.long().cpu())

    if was_training:
        model.train()

    return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0)
