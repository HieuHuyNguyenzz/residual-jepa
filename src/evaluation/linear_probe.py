from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def evaluate_linear_probe(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Standardized offline linear probing on frozen extracted features.
    Using LayerNorm + Linear + AdamW + CosineAnnealingLR identically for all methods.
    """
    gen = torch.Generator()
    gen.manual_seed(seed)

    feat_dim = train_features.size(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, num_classes),
        ).to(device)

    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=min(batch_size, len(train_features)),
        shuffle=True,
        generator=gen,
    )
    val_loader = DataLoader(
        TensorDataset(val_features, val_labels),
        batch_size=min(batch_size, len(val_features)),
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_top1 = 0.0
    best_top5 = 0.0
    top5_k = min(5, num_classes)

    for _ in range(epochs):
        classifier.train()
        for feats, labels in train_loader:
            feats = feats.to(device)
            labels = labels.to(device)
            logits = classifier(feats)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        classifier.eval()
        top1_correct = 0
        top5_correct = 0
        total = 0
        with torch.inference_mode():
            for feats, labels in val_loader:
                feats = feats.to(device)
                labels = labels.to(device)
                logits = classifier(feats)
                _, preds = logits.topk(k=top5_k, dim=1)
                correct = preds.eq(labels.unsqueeze(1))
                top1_correct += correct[:, 0].sum().item()
                top5_correct += correct.any(dim=1).sum().item()
                total += labels.size(0)

        top1 = 100.0 * top1_correct / max(1, total)
        top5 = 100.0 * top5_correct / max(1, total)
        if top1 >= best_top1:
            best_top1 = top1
            best_top5 = top5

    return {
        "linear_top1": best_top1,
        "linear_top5": best_top5,
    }
