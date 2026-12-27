"""VICReg Variance & Covariance Regularization for Contrastive-JEPA (Mo & Tong, NeurIPS 2024)."""

from typing import Tuple
import torch
import torch.nn.functional as F


def vicreg_var_cov_loss(
    z: torch.Tensor,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute VICReg variance hinge loss and off-diagonal covariance penalty.
    Args:
        z: [..., D] representations (flattened to [N, D] along batch/patch dims)
    Returns:
        (var_loss, cov_loss)
    """
    z_flat = z.float().reshape(-1, z.size(-1))
    N, D = z_flat.shape
    if N < 2:
        zero = z_flat.new_tensor(0.0)
        return zero, zero

    # Variance loss: keep per-dimension std >= gamma
    std = torch.sqrt(z_flat.var(dim=0, unbiased=False) + eps)
    var_loss = torch.mean(F.relu(gamma - std))

    # Covariance loss: decorrelate feature dimensions
    z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / float(N - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / float(D)

    return var_loss, cov_loss
