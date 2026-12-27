"""Denoising JEPA / D-JEPA (Chen et al., arXiv:2410.03755): I-JEPA + Flow-Matching Denoising Head."""

import math
from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.masking.multiblock import apply_masks, repeat_interleave_batch
from src.methods.ijepa import IJEPAMethod


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding for continuous t in [0, 1]."""

    def __init__(self, hidden_dim: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / max(1, half)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(dtype=t.dtype))


class DenoisingResBlock(nn.Module):
    """AdaLN-style residual MLP block conditioned on predictor output + timestep."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada_ln(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class FlowMatchingHead(nn.Module):
    """Per-token conditional velocity predictor v_theta(x_t, t, c) for continuous latent tokens."""

    def __init__(self, embed_dim: int, hidden_dim: int = 384, depth: int = 3):
        super().__init__()
        self.time_embed = TimestepEmbedder(hidden_dim)
        self.in_proj = nn.Linear(embed_dim, hidden_dim)
        self.cond_proj = nn.Linear(embed_dim, hidden_dim)
        self.blocks = nn.ModuleList([DenoisingResBlock(hidden_dim) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = self.cond_proj(cond) + self.time_embed(t)
        h = self.in_proj(x_t)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(self.final_norm(h))


class DJEPAMethod(IJEPAMethod):
    """
    Replaces pointwise regression with a conditional Flow-Matching denoising head over target
    patch embeddings, modeling continuous per-token distributions in latent space.
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg, probabilistic=False)
        self.method_name = "djepa"

        denoise_cfg = cfg.get("denoising", {})
        embed_dim = self.context_encoder.embed_dim
        raw_hidden = denoise_cfg.get("hidden_dim", "auto")
        hidden_dim = max(256, embed_dim) if raw_hidden in (None, "auto") else int(raw_hidden)
        self.flow_head = FlowMatchingHead(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            depth=int(denoise_cfg.get("depth", 3)),
        )
        self.num_timesteps = int(denoise_cfg.get("num_timesteps", 4))
        self.aux_l1_weight = float(denoise_cfg.get("aux_l1_weight", 0.0))

    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        (imgs, labels), masks_enc, masks_pred = batch
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks_enc = [m.to(device, non_blocking=True) for m in masks_enc]
        masks_pred = [m.to(device, non_blocking=True) for m in masks_pred]

        B = imgs.size(0)

        self.target_encoder.eval()
        with torch.no_grad():
            h_full = self.target_encoder(imgs)
            h_full_norm = F.layer_norm(h_full, (h_full.size(-1),))
            probe_features = h_full.mean(dim=1).detach()
            h_masked = apply_masks(h_full_norm, masks_pred)
            h_masked = repeat_interleave_batch(h_masked, B, repeat=len(masks_enc))

        z_ctx = self.context_encoder(imgs, masks_enc)
        c_pred = self.predictor(z_ctx, masks_enc, masks_pred)  # (B_pred, N_pred, D)

        # Flow matching loss over flattened tokens across `num_timesteps` random draws
        c_flat = c_pred.reshape(-1, c_pred.size(-1))
        h_flat = h_masked.reshape(-1, h_masked.size(-1))

        fm_loss = h_flat.new_tensor(0.0)
        for _ in range(self.num_timesteps):
            t = torch.rand(h_flat.size(0), device=device, dtype=h_flat.dtype)
            noise = torch.randn_like(h_flat)
            t_col = t.unsqueeze(-1)
            x_t = t_col * h_flat + (1.0 - t_col) * noise
            target_v = h_flat - noise
            pred_v = self.flow_head(x_t, t, c_flat)
            fm_loss = fm_loss + F.mse_loss(pred_v, target_v)
        fm_loss = fm_loss / float(max(1, self.num_timesteps))

        if self.aux_l1_weight > 0.0:
            loss_aux = F.smooth_l1_loss(c_pred, h_masked)
            loss = fm_loss + self.aux_l1_weight * loss_aux
            metrics = {
                "loss": float(loss.detach().item()),
                "loss_fm": float(fm_loss.detach().item()),
                "loss_aux_l1": float(loss_aux.detach().item()),
            }
        else:
            loss = fm_loss
            metrics = {
                "loss": float(loss.detach().item()),
                "loss_fm": float(fm_loss.detach().item()),
            }
        return loss, metrics, probe_features, labels
