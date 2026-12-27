"""Unified I-JEPA (Meta FAIR, 2023) and Probabilistic I-JEPA / P-IJEPA (Gogos et al., PRL 2026)."""

import copy
from typing import Any, Callable, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbones.vit import build_vit, vit_predictor
from src.losses.pkt import l2_pkt_loss
from src.masking.multiblock import PatchMaskCollator, apply_masks, repeat_interleave_batch
from src.methods.base import BaseJEPAMethod
from src.utils.schedulers import ema_momentum_value, update_ema


class IJEPAMethod(BaseJEPAMethod):
    """
    Implements both:
      - I-JEPA (`probabilistic=False`): Smooth L1 latent prediction loss
      - Probabilistic I-JEPA (`probabilistic=True`): Smooth L1 + beta * PKT KL-divergence loss
    """

    def __init__(self, cfg: Dict[str, Any], probabilistic: bool = False):
        super().__init__()
        self.cfg = cfg
        self.probabilistic = bool(probabilistic)
        self.method_name = "pijepa" if self.probabilistic else "ijepa"
        self.requires_multi_view = False

        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        mask_cfg = cfg.get("mask", {})
        ema_cfg = cfg.get("ema", {})
        pkt_cfg = cfg.get("pkt", {})

        self.img_size = int(data_cfg["img_size"])
        self.patch_size = int(model_cfg.get("patch_size", 16))
        if self.img_size % self.patch_size != 0:
            raise ValueError(f"img_size ({self.img_size}) must be divisible by patch_size ({self.patch_size}).")

        self.context_encoder = build_vit(
            name=model_cfg.get("backbone", "vit_tiny"),
            img_size=self.img_size,
            patch_size=self.patch_size,
            drop_path_rate=float(model_cfg.get("drop_path_rate", 0.0)),
            num_register_tokens=int(model_cfg.get("num_register_tokens", 0)),
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        raw_pred_dim = model_cfg.get("predictor_embed_dim", "auto")
        pred_embed_dim = (
            self.context_encoder.embed_dim // 2
            if raw_pred_dim in (None, "auto")
            else int(raw_pred_dim)
        )
        pred_depth = int(model_cfg.get("predictor_depth", 6))
        raw_pred_heads = model_cfg.get("predictor_num_heads", "auto")
        pred_heads = (
            self.context_encoder.num_heads
            if raw_pred_heads in (None, "auto")
            else int(raw_pred_heads)
        )
        if pred_embed_dim % pred_heads != 0:
            pred_heads = self.context_encoder.num_heads
            pred_embed_dim = (pred_embed_dim // pred_heads) * pred_heads

        self.predictor = vit_predictor(
            num_patches=self.context_encoder.patch_embed.num_patches,
            embed_dim=self.context_encoder.embed_dim,
            predictor_embed_dim=pred_embed_dim,
            depth=pred_depth,
            num_heads=pred_heads,
        )

        self.mask_cfg = mask_cfg
        self.ema_start = float(ema_cfg.get("start", 0.996))
        self.ema_end = float(ema_cfg.get("end", 1.0))

        self.pkt_beta = float(pkt_cfg.get("beta", 1.0)) if self.probabilistic else 0.0
        self.pkt_chunks_step = int(pkt_cfg.get("chunks_step", 256))

    @property
    def feature_dim(self) -> int:
        return int(self.context_encoder.embed_dim)

    def build_collate_fn(self) -> Optional[Callable]:
        return PatchMaskCollator(
            input_size=self.img_size,
            patch_size=self.patch_size,
            enc_mask_scale=tuple(self.mask_cfg.get("enc_mask_scale", (0.85, 1.0))),
            pred_mask_scale=tuple(self.mask_cfg.get("pred_mask_scale", (0.15, 0.2))),
            aspect_ratio=tuple(self.mask_cfg.get("aspect_ratio", (0.75, 1.5))),
            nenc=int(self.mask_cfg.get("num_enc_blocks", 1)),
            npred=int(self.mask_cfg.get("num_pred_blocks", 4)),
            min_keep=int(self.mask_cfg.get("min_keep", 4)),
            allow_overlap=bool(self.mask_cfg.get("allow_overlap", False)),
        )

    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        (imgs, labels), masks_enc, masks_pred = batch
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        masks_enc = [m.to(device, non_blocking=True) for m in masks_enc]
        masks_pred = [m.to(device, non_blocking=True) for m in masks_pred]

        B = imgs.size(0)

        # Target encoder (EMA, stop-gradient, deterministic eval mode so DropPath is inactive on targets)
        self.target_encoder.eval()
        with torch.no_grad():
            h_full = self.target_encoder(imgs)
            h_full_norm = F.layer_norm(h_full, (h_full.size(-1),))
            probe_features = h_full.mean(dim=1).detach()
            h_masked = apply_masks(h_full_norm, masks_pred)
            h_masked = repeat_interleave_batch(h_masked, B, repeat=len(masks_enc))

        # Context encoder + Predictor
        z_ctx = self.context_encoder(imgs, masks_enc)
        z_pred = self.predictor(z_ctx, masks_enc, masks_pred)

        if self.probabilistic:
            loss, loss_l2, loss_pkt = l2_pkt_loss(
                z_pred,
                h_masked,
                pkt_beta=self.pkt_beta,
                chunks_step=self.pkt_chunks_step,
            )
            metrics = {
                "loss": float(loss.detach().item()),
                "loss_l2": float(loss_l2.detach().item()),
                "loss_pkt": float(loss_pkt.detach().item()),
            }
        else:
            loss = F.smooth_l1_loss(z_pred, h_masked)
            metrics = {"loss": float(loss.detach().item())}

        return loss, metrics, probe_features, labels

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.target_encoder(x)
        return tokens.mean(dim=1)

    def on_step_end(self, step: int, total_steps: int) -> None:
        m = ema_momentum_value(step, total_steps, start_m=self.ema_start, end_m=self.ema_end)
        update_ema(self.context_encoder, self.target_encoder, momentum=m)
