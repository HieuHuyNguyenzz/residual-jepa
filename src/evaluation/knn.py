from typing import Dict
import torch
import torch.nn.functional as F


@torch.inference_mode()
def evaluate_knn(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int,
    k: int = 20,
    temperature: float = 0.07,
    device: torch.device = torch.device("cpu"),
    chunk_size: int = 512,
) -> Dict[str, float]:
    """Weighted cosine k-NN classifier (standard DINO / I-JEPA / P-IJEPA evaluation)."""
    k = min(int(k), train_features.size(0))
    train_f = F.normalize(train_features.to(device), dim=1)
    train_y = train_labels.to(device)
    val_f = F.normalize(val_features.to(device), dim=1)
    val_y = val_labels.to(device)

    total = val_f.size(0)
    top1_correct = 0
    top5_correct = 0
    top5_k = min(5, num_classes)

    for start in range(0, total, chunk_size):
        vf = val_f[start : start + chunk_size]
        vy = val_y[start : start + chunk_size]
        sim = vf @ train_f.T  # (B, N_train)
        weights, indices = sim.topk(k=k, dim=1, largest=True, sorted=True)
        weights = (weights / temperature).exp()
        retrieved_labels = train_y[indices]  # (B, k)

        probs = torch.zeros(vf.size(0), num_classes, device=device, dtype=weights.dtype)
        probs.scatter_add_(1, retrieved_labels, weights)

        _, preds = probs.topk(k=top5_k, dim=1, largest=True, sorted=True)
        correct = preds.eq(vy.unsqueeze(1))
        top1_correct += correct[:, 0].sum().item()
        top5_correct += correct.any(dim=1).sum().item()

    return {
        "knn_top1": 100.0 * top1_correct / max(1, total),
        "knn_top5": 100.0 * top5_correct / max(1, total),
    }
