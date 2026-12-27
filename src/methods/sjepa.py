"""Stochastic JEPA / S-JEPA (Giakoumoglou et al., arXiv:2611.09302): I-JEPA + Per-Patch Stochastic Latent z."""

from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.masking.multiblock import apply_masks, repeat_interleave_batch
from src.methods.ijepa import IJEPAMethod


def _gaussian_kl(mu_q: torch.Tensor, logvar_q: torch.Tensor, mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
    """Analytical KL( N(mu_q, var_q) || N(mu_p, var_p) ) averaged over batch, target patches, and latent dims."""
    mu_q, logvar_q = mu_q.float(), logvar_q.float()
    mu_p, logvar_p = mu_p.float(), logvar_p.float()
    var_q = logvar_q.exp()
    var_p = logvar_p.exp()
    kl = 0.5 * (logvar_p - logvar_q + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)
    return kl.mean()


class SJEPAMethod(IJEPAMethod):
    """
    Generalizes deterministic I-JEPA with a spatially structured per-patch stochastic latent z:
      - Cross-attention conditions each masked target patch position on visible context tokens.
      - Learned Prior p(z_i | context, pos_i): target-blind per-patch distribution.
      - Learned Posterior q(z_i | context, target_i, pos_i): active during training only.
      - Per-patch sampled z_i is projected and injected into each target mask token of Predictor.
      - Objective: Smooth L1 prediction loss + beta_kl * KL(q || p).
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg, probabilistic=False)
        self.method_name = "sjepa"

        stoch_cfg = cfg.get("stochastic", {})
        embed_dim = self.context_encoder.embed_dim
        num_heads = self.context_encoder.num_heads
        pred_dim = self.predictor.predictor_embed.out_features
        self.latent_dim = int(stoch_cfg.get("latent_dim", 64))
        self.kl_beta = float(stoch_cfg.get("kl_beta", 0.01))
        self.kl_warmup_frac = float(stoch_cfg.get("kl_warmup_frac", 0.1))
        self._kl_scale = 0.0 if self.kl_warmup_frac > 0.0 else 1.0

        # Spatial cross-attention: target patch positions query visible context embeddings
        self.q_norm = nn.LayerNorm(embed_dim)
        self.kv_norm = nn.LayerNorm(embed_dim)
        self.ctx_cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        hidden = max(embed_dim, self.latent_dim * 2)
        self.prior_net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * self.latent_dim),
        )
        self.posterior_net = nn.Sequential(
            nn.LayerNorm(2 * embed_dim),
            nn.Linear(2 * embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * self.latent_dim),
        )
        self.latent_proj = nn.Linear(self.latent_dim, pred_dim)

    def _split_gaussian(self, stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = logvar.clamp(min=-6.0, max=2.0)
        return mu, logvar

    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        (imgs, labels), masks_enc, masks_pred = batch
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks_enc = [m.to(device, non_blocking=True) for m in masks_enc]
        masks_pred = [m.to(device, non_blocking=True) for m in masks_pred]

        B = imgs.size(0)
        n_enc = len(masks_enc)
        n_pred = len(masks_pred)

        self.target_encoder.eval()
        with torch.no_grad():
            h_full = self.target_encoder(imgs)
            h_full_norm = F.layer_norm(h_full, (h_full.size(-1),))
            probe_features = h_full.mean(dim=1).detach()
            h_masked = apply_masks(h_full_norm, masks_pred)
            h_masked = repeat_interleave_batch(h_masked, B, repeat=n_enc)  # (B_pred, N_pred, D)

        z_ctx = self.context_encoder(imgs, masks_enc)  # (B * n_enc, N_ctx, D)

        # Target positional embeddings aligned 1-to-1 with h_masked & ctx_rep
        pos_embed = self.context_encoder.pos_embed.repeat(B, 1, 1)
        tgt_pos = apply_masks(pos_embed, masks_pred)
        tgt_pos = repeat_interleave_batch(tgt_pos, B, repeat=n_enc)  # (B_pred, N_pred, D)

        # Per-patch spatial context conditioning via cross-attention
        ctx_rep = z_ctx.repeat(n_pred, 1, 1)  # (B_pred, N_ctx, D)
        kv = self.kv_norm(ctx_rep)
        ctx_attn_out, _ = self.ctx_cross_attn(self.q_norm(tgt_pos), kv, kv, need_weights=False)
        ctx_at_tgt = tgt_pos + ctx_attn_out  # (B_pred, N_pred, D)

        # Per-patch Prior p(z_i | ctx, pos_i) & Posterior q(z_i | ctx, tgt_i, pos_i)
        mu_p, logvar_p = self._split_gaussian(self.prior_net(ctx_at_tgt))
        mu_q, logvar_q = self._split_gaussian(self.posterior_net(torch.cat([ctx_at_tgt, h_masked], dim=-1)))

        # Reparameterization trick per target patch
        std_q = torch.exp(0.5 * logvar_q)
        z_sample = mu_q + std_q * torch.randn_like(std_q)
        cond_embed = self.latent_proj(z_sample)  # (B_pred, N_pred, pred_dim)

        z_pred = self.predictor(z_ctx, masks_enc, masks_pred, cond_embed=cond_embed)

        loss_pred = F.smooth_l1_loss(z_pred, h_masked)
        loss_kl = _gaussian_kl(mu_q, logvar_q, mu_p, logvar_p)
        loss = loss_pred + (self.kl_beta * self._kl_scale) * loss_kl

        metrics = {
            "loss": float(loss.detach().item()),
            "loss_pred": float(loss_pred.detach().item()),
            "loss_kl": float(loss_kl.detach().item()),
        }
        return loss, metrics, probe_features, labels

    def on_step_end(self, step: int, total_steps: int) -> None:
        super().on_step_end(step, total_steps)
        warmup_steps = max(1, int(total_steps * self.kl_warmup_frac))
        self._kl_scale = min(1.0, step / float(warmup_steps))
