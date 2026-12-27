"""Contrastive-JEPA / C-JEPA (Mo & Tong, NeurIPS 2024, arXiv:2410.19560): I-JEPA + VICReg."""

from typing import Any, Dict, Tuple
import torch
import torch.nn.functional as F

from src.losses.vicreg import vicreg_var_cov_loss
from src.masking.multiblock import apply_masks, repeat_interleave_batch
from src.methods.ijepa import IJEPAMethod


class CJEPAMethod(IJEPAMethod):
    """
    Extends I-JEPA with VICReg variance & covariance regularization on context and predicted
    embeddings to prevent representation collapse beyond EMA heuristics.
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg, probabilistic=False)
        self.method_name = "cjepa"
        vicreg_cfg = cfg.get("vicreg", {})
        self.var_weight = float(vicreg_cfg.get("var_weight", 0.025))
        self.cov_weight = float(vicreg_cfg.get("cov_weight", 0.001))
        self.gamma = float(vicreg_cfg.get("gamma", 1.0))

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
        z_pred = self.predictor(z_ctx, masks_enc, masks_pred)

        loss_pred = F.smooth_l1_loss(z_pred, h_masked)

        # VICReg variance + covariance on predicted target patches and pooled context embeddings
        var_pred, cov_pred = vicreg_var_cov_loss(z_pred, gamma=self.gamma)
        var_ctx, cov_ctx = vicreg_var_cov_loss(z_ctx.mean(dim=1), gamma=self.gamma)
        loss_var = 0.5 * (var_pred + var_ctx)
        loss_cov = 0.5 * (cov_pred + cov_ctx)

        loss = loss_pred + self.var_weight * loss_var + self.cov_weight * loss_cov
        metrics = {
            "loss": float(loss.detach().item()),
            "loss_pred": float(loss_pred.detach().item()),
            "loss_var": float(loss_var.detach().item()),
            "loss_cov": float(loss_cov.detach().item()),
        }
        return loss, metrics, probe_features, labels
