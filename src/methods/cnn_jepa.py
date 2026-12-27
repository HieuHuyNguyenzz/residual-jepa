"""Sparse ResNet JEPA baselines: CNN-I-JEPA, CNN-P-IJEPA (+PKT), and CNN-C-JEPA (+VICReg)."""

import copy
from typing import Any, Dict, Tuple
from timm.layers import trunc_normal_
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbones.sparse_resnet import build_resnet_backbone, dense_model_to_sparse, set_active_mask
from src.losses.pkt import chunked_pkt_loss
from src.losses.vicreg import vicreg_var_cov_loss
from src.masking.cnn_mask import SpatialMultiBlockMask, sample_cnn_masks
from src.methods.base import BaseJEPAMethod
from src.utils.schedulers import ema_momentum_value, update_ema


def build_conv_predictor(num_features: int, n_layers: int = 3, kernel_size: int = 3, dw_sep: bool = True) -> nn.Sequential:
    layers = []
    for _ in range(n_layers):
        if dw_sep:
            layers.append(nn.Conv2d(num_features, num_features, kernel_size=kernel_size, padding="same", groups=num_features))
            layers.append(nn.Conv2d(num_features, num_features, kernel_size=1, padding="same"))
        else:
            layers.append(nn.Conv2d(num_features, num_features, kernel_size=kernel_size, padding="same"))
        layers.append(nn.BatchNorm2d(num_features))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class CNNJEPAMethod(BaseJEPAMethod):
    """
    Unified Sparse ResNet JEPA supporting:
      - `cnn_ijepa`:  Standard CNN-JEPA (Kalapos & Gyires-Tóth, ICMLA 2024)
      - `cnn_pijepa`: Probabilistic CNN-JEPA + PKT (Gogos et al., PRL 2026)
      - `cnn_cjepa`:  Contrastive CNN-JEPA + VICReg (var + cov regularization)
    """

    requires_multi_view = False

    def __init__(self, cfg: Dict[str, Any], variant: str = "cnn_ijepa"):
        super().__init__()
        self.cfg = cfg
        self.method_name = variant

        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        mask_cfg = cfg.get("mask", {})
        pred_cfg = cfg.get("predictor", {})
        ema_cfg = cfg.get("ema", {})
        pkt_cfg = cfg.get("pkt", {})
        vicreg_cfg = cfg.get("vicreg", {})

        self.img_size = int(data_cfg["img_size"])
        backbone_name = str(model_cfg.get("backbone", "resnet18"))
        drop_path_rate = float(model_cfg.get("drop_path_rate", 0.0))

        dense_backbone, num_features, downsample_ratio = build_resnet_backbone(
            name=backbone_name,
            img_size=self.img_size,
            drop_path_rate=drop_path_rate,
        )
        self._feature_dim = num_features
        self.downsample_ratio = downsample_ratio
        self.fmap_h = self.img_size // self.downsample_ratio
        self.fmap_w = self.img_size // self.downsample_ratio

        self.target_encoder = copy.deepcopy(dense_backbone)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        # Disable stochastic DropPath in EMA target while keeping BatchNorm stats tracking full images
        for m in self.target_encoder.modules():
            if hasattr(m, "drop_prob"):
                m.drop_prob = 0.0

        self.context_encoder = dense_model_to_sparse(dense_backbone)

        self.mask_token = nn.Parameter(torch.zeros(1, num_features, 1, 1))
        trunc_normal_(self.mask_token, mean=0.0, std=0.02, a=-0.02, b=0.02)

        self.predictor = build_conv_predictor(
            num_features=num_features,
            n_layers=int(pred_cfg.get("n_layers", 3)),
            kernel_size=int(pred_cfg.get("kernel_size", 3)),
            dw_sep=bool(pred_cfg.get("dw_sep_conv", True)),
        )

        self.mask_strategy = str(mask_cfg.get("strategy", "mixed"))
        self.mask_ratio = float(mask_cfg.get("mask_ratio", 0.6))
        self.mixed_multi_block_ratio = float(mask_cfg.get("mixed_multi_block_ratio", 0.75))
        self.multi_block_mask = SpatialMultiBlockMask(
            input_size=self.img_size,
            patch_size=self.downsample_ratio,
            enc_mask_scale=tuple(mask_cfg.get("enc_mask_scale", (1.0, 1.0))),
            pred_mask_scale=tuple(mask_cfg.get("pred_mask_scale", (0.15, 0.25))),
            aspect_ratio=tuple(mask_cfg.get("aspect_ratio", (0.75, 1.5))),
            num_enc_blocks=int(mask_cfg.get("num_enc_blocks", 1)),
            num_pred_blocks=int(mask_cfg.get("num_pred_blocks", 4)),
            min_keep=int(mask_cfg.get("min_keep", 4)),
        )

        self.ema_start = float(ema_cfg.get("start", 0.996))
        self.ema_end = float(ema_cfg.get("end", 1.0))

        self.pkt_beta = float(pkt_cfg.get("beta", 1.0 if variant == "cnn_pijepa" else 0.0))
        self.pkt_chunks_step = int(pkt_cfg.get("chunks_step", 256))

        self.var_weight = float(vicreg_cfg.get("var_weight", 0.025 if variant == "cnn_cjepa" else 0.0))
        self.cov_weight = float(vicreg_cfg.get("cov_weight", 0.001 if variant == "cnn_cjepa" else 0.0))
        self.vicreg_gamma = float(vicreg_cfg.get("gamma", 1.0))

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        imgs, labels = batch
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        B = imgs.size(0)
        context_mask, target_mask = sample_cnn_masks(
            batch_size=B,
            fmap_h=self.fmap_h,
            fmap_w=self.fmap_w,
            device=device,
            strategy=self.mask_strategy,
            mask_ratio=self.mask_ratio,
            mixed_multi_block_ratio=self.mixed_multi_block_ratio,
            multi_block_mask=self.multi_block_mask,
        )

        set_active_mask(context_mask)
        active_hw = context_mask.repeat_interleave(self.downsample_ratio, dim=2).repeat_interleave(
            self.downsample_ratio, dim=3
        )
        masked_imgs = imgs * active_hw.to(dtype=imgs.dtype)

        feats = self.context_encoder(masked_imgs)
        mask_tokens = self.mask_token.expand_as(feats).to(dtype=feats.dtype)
        feats_filled = torch.where(context_mask.expand_as(feats), feats, mask_tokens)
        pred_map = self.predictor(feats_filled)

        with torch.no_grad():
            tgt_map = self.target_encoder(imgs)
            probe_features = tgt_map.mean(dim=(2, 3)).detach()

        p_norm = F.normalize(pred_map, dim=1)
        h_norm = F.normalize(tgt_map, dim=1)
        loss_map = F.smooth_l1_loss(p_norm, h_norm, reduction="none").sum(dim=1, keepdim=True)
        loss_l2 = (loss_map * target_mask.to(dtype=loss_map.dtype)).sum() / (target_mask.sum().clamp_min(1) + 1e-8)

        loss = loss_l2
        metrics = {"loss_l2": float(loss_l2.detach().item())}

        if self.pkt_beta > 0.0:
            tgt_idx = target_mask.squeeze(1)
            p_tokens = pred_map.permute(0, 2, 3, 1)[tgt_idx]
            h_tokens = tgt_map.permute(0, 2, 3, 1)[tgt_idx]
            loss_pkt = chunked_pkt_loss(p_tokens, h_tokens, chunks_step=self.pkt_chunks_step)
            loss = loss + self.pkt_beta * loss_pkt
            metrics["loss_pkt"] = float(loss_pkt.detach().item())

        if self.var_weight > 0.0 or self.cov_weight > 0.0:
            tgt_idx = target_mask.squeeze(1)
            p_tokens = pred_map.permute(0, 2, 3, 1)[tgt_idx]
            ctx_pooled = (feats * context_mask.to(dtype=feats.dtype)).sum(dim=(2, 3)) / context_mask.sum(
                dim=(2, 3)
            ).clamp_min(1)
            var_p, cov_p = vicreg_var_cov_loss(p_tokens, gamma=self.vicreg_gamma)
            var_c, cov_c = vicreg_var_cov_loss(ctx_pooled, gamma=self.vicreg_gamma)
            loss_var = 0.5 * (var_p + var_c)
            loss_cov = 0.5 * (cov_p + cov_c)
            loss = loss + self.var_weight * loss_var + self.cov_weight * loss_cov
            metrics["loss_var"] = float(loss_var.detach().item())
            metrics["loss_cov"] = float(loss_cov.detach().item())

        metrics["loss"] = float(loss.detach().item())
        return loss, metrics, probe_features, labels

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(x).mean(dim=(2, 3))

    def on_step_end(self, step: int, total_steps: int) -> None:
        m = ema_momentum_value(step, total_steps, start_m=self.ema_start, end_m=self.ema_end)
        update_ema(self.context_encoder, self.target_encoder, momentum=m)
