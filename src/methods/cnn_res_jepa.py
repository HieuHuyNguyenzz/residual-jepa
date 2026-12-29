"""
CNN-Res-JEPA: Proposed Progressive Context-Expansion JEPA natively on Sparse ResNet.
  - Expands concentric context rings 1x1 -> 3x3 -> 5x5 -> 7x7 across ResNet's 4 natural
    residual stages (layer1 -> layer2 -> layer3 -> layer4) using SparK sparse convolutions.
  - Injects newly revealed border context via residual fusion at each stage boundary.
  - Applies multi-scale layer-wise Conv Predictors (Pred_1 .. Pred_4) with depth-increasing
    deep supervision weights (lambda_1 < ... < lambda_4) against an EMA Target ResNet.
"""

import copy
from typing import Any, Dict, List, Tuple
from timm.layers import trunc_normal_
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbones.sparse_resnet import build_resnet_backbone, dense_model_to_sparse, set_active_mask
from src.methods.base import BaseJEPAMethod
from src.methods.cnn_jepa import build_conv_predictor
from src.masking.cnn_mask import sample_concentric_spatial_masks
from src.utils.schedulers import ema_momentum_value, update_ema


def _expand_mask(mask_b1ff: torch.Tensor, H: int, W: int) -> torch.Tensor:
    return mask_b1ff.repeat_interleave(H // mask_b1ff.shape[-2], dim=2).repeat_interleave(
        W // mask_b1ff.shape[-1], dim=3
    )


class CNNResJEPAMethod(BaseJEPAMethod):
    """Progressive Context-Expansion + Residual Fusion + Deep Supervision on Sparse ResNet."""

    method_name = "cnn_res_jepa"
    requires_multi_view = False

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg

        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        pred_cfg = cfg.get("predictor", {})
        ema_cfg = cfg.get("ema", {})
        res_cfg = cfg.get("res_jepa", {})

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
        self.stage_channels: List[int] = list(dense_backbone.stage_channels)
        self.stem_channels = dense_backbone.stem_channels
        self.num_stages = 4  # ResNet layer1..layer4

        # Dense EMA Target Encoder & Sparse Context Encoder
        self.target_encoder = copy.deepcopy(dense_backbone)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        # Disable stochastic DropPath in EMA target while keeping BatchNorm stats tracking full images
        for m in self.target_encoder.modules():
            if hasattr(m, "drop_prob"):
                m.drop_prob = 0.0
        self.context_encoder = dense_model_to_sparse(dense_backbone)

        # Target-First proportional context expansion across layer1..layer4 (25% -> 50% -> 75% -> 100% non-target)
        self.num_target_blocks = int(res_cfg.get("num_target_blocks", 2))
        self.target_block_scale = tuple(float(x) for x in res_cfg.get("target_block_scale", (0.15, 0.22)))
        self.target_aspect_ratio = tuple(float(x) for x in res_cfg.get("target_aspect_ratio", (0.75, 1.5)))

        self.fusion_mode = str(res_cfg.get("fusion_mode", "add")).lower()
        if self.fusion_mode not in ("add", "concat"):
            raise ValueError(f"fusion_mode must be 'add' or 'concat', got '{self.fusion_mode}'")

        # Lightweight sparse 1x1 adapters projecting stem features to inject newly unveiled border rings
        # into stages 2, 3, 4 (matching input channels C_1, C_2, C_3 respectively)
        self.border_adapters = nn.ModuleList(
            [
                dense_model_to_sparse(
                    nn.Sequential(
                        nn.Conv2d(self.stem_channels, self.stage_channels[k - 1], kernel_size=1, bias=False),
                        nn.BatchNorm2d(self.stage_channels[k - 1]),
                        nn.ReLU(inplace=True),
                    )
                )
                for k in range(1, self.num_stages)
            ]
        )

        # Align each stage k's channels C_k -> C_4 sparsely so masked zeros never corrupt BatchNorm stats
        self.stage_align = nn.ModuleList(
            [
                nn.Identity()
                if c == num_features
                else dense_model_to_sparse(
                    nn.Sequential(
                        nn.Conv2d(c, num_features, kernel_size=1, bias=False),
                        nn.BatchNorm2d(num_features),
                        nn.ReLU(inplace=True),
                    )
                )
                for c in self.stage_channels
            ]
        )

        # Learnable mask token per stage + lightweight Depthwise Separable Conv Predictor per stage
        self.mask_tokens = nn.ParameterList([nn.Parameter(torch.zeros(1, num_features, 1, 1)) for _ in range(self.num_stages)])
        for mt in self.mask_tokens:
            trunc_normal_(mt, mean=0.0, std=0.02, a=-0.02, b=0.02)

        n_pred_layers = int(pred_cfg.get("n_layers", 2))
        kernel_size = int(pred_cfg.get("kernel_size", 3))
        dw_sep = bool(pred_cfg.get("dw_sep_conv", True))
        self.predictors = nn.ModuleList(
            [
                build_conv_predictor(num_features, n_layers=n_pred_layers, kernel_size=kernel_size, dw_sep=dw_sep)
                for _ in range(self.num_stages)
            ]
        )

        raw_weights = res_cfg.get("stage_weights", "auto")
        if raw_weights in (None, "auto") or not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != self.num_stages:
            raw_weights = [float(i + 1) for i in range(self.num_stages)]
        w_sum = sum(float(w) for w in raw_weights)
        self.stage_weights = [float(w) / w_sum for w in raw_weights]
        self.loss_type = str(res_cfg.get("loss_type", "smooth_l1")).lower()

        self.ema_start = float(ema_cfg.get("start", 0.996))
        self.ema_end = float(ema_cfg.get("end", 1.0))

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def _compute_masked_loss(self, pred_map: torch.Tensor, tgt_norm: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        p_norm = F.normalize(pred_map, dim=1)
        if self.loss_type == "mse":
            loss_map = F.mse_loss(p_norm, tgt_norm, reduction="none").sum(dim=1, keepdim=True)
        else:
            loss_map = F.smooth_l1_loss(p_norm, tgt_norm, reduction="none").sum(dim=1, keepdim=True)
        return (loss_map * target_mask.to(dtype=loss_map.dtype)).sum() / (target_mask.sum().clamp_min(1) + 1e-8)

    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        imgs, labels = batch
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        B = imgs.size(0)

        # 1. Dense EMA Target Encoder on full image
        with torch.no_grad():
            tgt_map = self.target_encoder(imgs)  # (B, C_4, H_f, W_f)
            probe_features = tgt_map.mean(dim=(2, 3)).detach()
            tgt_norm = F.normalize(tgt_map, dim=1)

        # 2. Target-First proportional 2D masks (25% -> 50% -> 75% -> 100% of non-target) + compact target_mask
        ring_masks, target_mask = sample_concentric_spatial_masks(
            batch_size=B,
            grid_h=self.fmap_h,
            grid_w=self.fmap_w,
            num_stages=self.num_stages,
            device=device,
            num_target_blocks=self.num_target_blocks,
            target_block_scale=self.target_block_scale,
            target_aspect_ratio=self.target_aspect_ratio,
        )

        # 3. Compute sparse stem features strictly inside max visible window (zero target leakage)
        max_mask = ring_masks[-1]
        set_active_mask(max_mask)
        max_mask_img = _expand_mask(max_mask, self.img_size, self.img_size).to(dtype=imgs.dtype)
        stem_feats = self.context_encoder.forward_stem(imgs * max_mask_img)

        stages = self.context_encoder.get_stages()
        total_loss = imgs.new_tensor(0.0)
        metrics: Dict[str, float] = {}
        h_cur: torch.Tensor | None = None

        # 4. Sequential progressive context expansion across layer1 -> layer2 -> layer3 -> layer4
        for k in range(self.num_stages):
            cur_mask = ring_masks[k]  # (B, 1, H_f, W_f)
            if k == 0:
                mask_s0 = _expand_mask(cur_mask, stem_feats.shape[2], stem_feats.shape[3]).to(dtype=stem_feats.dtype)
                x_k = stem_feats * mask_s0
            else:
                prev_mask = ring_masks[k - 1]
                H_in, W_in = h_cur.shape[2], h_cur.shape[3]
                prev_hw = _expand_mask(prev_mask, H_in, W_in)
                cur_hw = _expand_mask(cur_mask, H_in, W_in)

                # Project fresh stem context sparsely strictly inside cur_mask (causal BN statistics)
                stem_resized = F.adaptive_avg_pool2d(stem_feats, (H_in, W_in))
                set_active_mask(cur_mask)
                border_feats = self.border_adapters[k - 1](stem_resized)

                # Residual fusion: keep/skip inner features inside prev_mask + unveil border ring
                inner = (h_cur + border_feats) if self.fusion_mode == "add" else h_cur
                x_k = torch.where(prev_hw.expand_as(h_cur), inner, border_feats) * cur_hw.to(dtype=h_cur.dtype)

            set_active_mask(cur_mask)
            h_cur = stages[k](x_k)  # (B, C_k, H_k, W_k), strictly active inside cur_mask

            # Deep supervision branch at stage k (stage_align runs sparsely under cur_mask)
            h_aligned = self.stage_align[k](h_cur)
            if h_aligned.shape[2:] != (self.fmap_h, self.fmap_w):
                h_aligned = F.adaptive_avg_pool2d(h_aligned, (self.fmap_h, self.fmap_w))

            mt = self.mask_tokens[k].expand_as(h_aligned).to(dtype=h_aligned.dtype)
            h_filled = torch.where(cur_mask.expand_as(h_aligned), h_aligned, mt)
            pred_k = self.predictors[k](h_filled)

            stage_loss = self._compute_masked_loss(pred_k, tgt_norm, target_mask)
            total_loss = total_loss + self.stage_weights[k] * stage_loss
            metrics[f"loss_s{k + 1}"] = float(stage_loss.detach().item())

        metrics["loss"] = float(total_loss.detach().item())
        return total_loss, metrics, probe_features, labels

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(x).mean(dim=(2, 3))

    def on_step_end(self, step: int, total_steps: int) -> None:
        m = ema_momentum_value(step, total_steps, start_m=self.ema_start, end_m=self.ema_end)
        update_ema(self.context_encoder, self.target_encoder, momentum=m)
