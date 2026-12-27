"""Probabilistic Knowledge Transfer (PKT) loss from Probabilistic I-JEPA (Gogos et al., PRL 2026)."""

from typing import Tuple
import torch
import torch.nn.functional as F


def cosine_similarity_pkt_loss(
    output_net: torch.Tensor,
    target_net: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Compute scalar KL-divergence between pairwise cosine-similarity conditional distributions.
    Args:
        output_net: [M, D] predicted patch embeddings
        target_net: [M, D] target patch embeddings
    """
    output_net = output_net.float()
    target_net = target_net.float()

    output_norm = torch.sqrt(torch.sum(output_net**2, dim=1, keepdim=True) + eps)
    output_net = output_net / output_norm

    target_norm = torch.sqrt(torch.sum(target_net**2, dim=1, keepdim=True) + eps)
    target_net = target_net / target_norm

    model_sim = torch.mm(output_net, output_net.transpose(0, 1))
    target_sim = torch.mm(target_net, target_net.transpose(0, 1))

    # Scale cosine similarity from [-1, 1] to [0, 1]
    model_sim = (model_sim + 1.0) / 2.0
    target_sim = (target_sim + 1.0) / 2.0

    # Normalize rows into conditional probability distributions
    model_prob = model_sim / (torch.sum(model_sim, dim=1, keepdim=True) + eps)
    target_prob = target_sim / (torch.sum(target_sim, dim=1, keepdim=True) + eps)

    # Average row-wise KL-divergence: (1/M) * sum_i sum_j P(j|i) * log(P(j|i) / Q(j|i))
    return torch.sum(target_prob * torch.log((target_prob + eps) / (model_prob + eps)), dim=1).mean()


def chunked_pkt_loss(
    z: torch.Tensor,
    h: torch.Tensor,
    chunks_step: int = 256,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute PKT loss across flattened patch embeddings in memory-bounded chunks."""
    emb_dim = z.size(-1)
    z_flat = z.reshape(-1, emb_dim)
    h_flat = h.reshape(-1, emb_dim)
    n_tokens = z_flat.size(0)
    if n_tokens <= 1:
        return z_flat.new_tensor(0.0)

    step = max(2, int(chunks_step))
    total_pkt = z_flat.new_tensor(0.0)
    n_chunks = 0
    for start in range(0, n_tokens, step):
        z_chunk = z_flat[start : start + step]
        h_chunk = h_flat[start : start + step]
        if z_chunk.size(0) < 2:
            continue
        total_pkt = total_pkt + cosine_similarity_pkt_loss(z_chunk, h_chunk, eps=eps)
        n_chunks += 1

    return total_pkt / max(1, n_chunks)


def l2_pkt_loss(
    z: torch.Tensor,
    h: torch.Tensor,
    pkt_beta: float = 1.0,
    chunks_step: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combined P-IJEPA objective: Smooth L1 + beta * chunked PKT."""
    loss_l2 = F.smooth_l1_loss(z, h)
    loss_pkt = chunked_pkt_loss(z, h, chunks_step=chunks_step)
    return loss_l2 + float(pkt_beta) * loss_pkt, loss_l2, loss_pkt
