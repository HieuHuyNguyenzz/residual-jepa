"""
Res-JEPA (Progressive Context-Expansion JEPA with Deep Target Supervision):
  - Starts from a 1x1 seed patch and expands concentric context rings by +1 patch border
    after each residual stage: 1 -> 9 -> 25 -> 49 patches (N_k = (2k+1)^2).
  - Applies ResNet-style residual fusion between processed inner tokens and newly revealed
    border patches at each stage boundary.
  - Applies multi-scale layer-wise predictors (Pred_k) with depth-increasing deep supervision
    weights (lambda_1 < ... < lambda_K) against a stop-gradient EMA Target Encoder.
"""

import copy
from typing import Any, Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbones.vit import build_vit, vit_predictor
from src.masking.multiblock import apply_masks
from src.methods.base import BaseJEPAMethod
from src.utils.schedulers import ema_momentum_value, update_ema


def _split_block_indices(total_depth: int, num_stages: int) -> List[Tuple[int, int]]:
    """Partition ViT transformer blocks evenly into `num_stages` sequential residual groups."""
    if num_stages < 1 or num_stages > total_depth:
        raise ValueError(f"num_stages ({num_stages}) must be in [1, depth={total_depth}].")
    base = total_depth // num_stages
    rem = total_depth % num_stages
    ranges = []
    start = 0
    for i in range(num_stages):
        end = start + base + (1 if i < rem else 0)
        ranges.append((start, end))
        start = end
    return ranges


class ResJEPAMethod(BaseJEPAMethod):
    """Progressive Context-Expansion JEPA with Residual Fusion and Deep Supervision."""

    method_name = "res_jepa"
    requires_multi_view = False

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg

        model_cfg = cfg["model"]
        data_cfg = cfg["data"]
        ema_cfg = cfg.get("ema", {})
        res_cfg = cfg.get("res_jepa", {})

        self.img_size = int(data_cfg["img_size"])
        self.patch_size = int(model_cfg.get("patch_size", 16))
        if self.img_size % self.patch_size != 0:
            raise ValueError(f"img_size ({self.img_size}) must be divisible by patch_size ({self.patch_size}).")

        self.grid_size = self.img_size // self.patch_size
        self.num_patches = self.grid_size * self.grid_size

        # Context Encoder (ViT split into K residual stage groups) & EMA Target Encoder
        self.num_register_tokens = int(model_cfg.get("num_register_tokens", 0))
        self.context_encoder = build_vit(
            name=model_cfg.get("backbone", "vit_tiny"),
            img_size=self.img_size,
            patch_size=self.patch_size,
            drop_path_rate=float(model_cfg.get("drop_path_rate", 0.0)),
            num_register_tokens=self.num_register_tokens,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        embed_dim = int(self.context_encoder.embed_dim)
        total_depth = len(self.context_encoder.blocks)

        # Ring radii schedule: default [1, 2, 3, 4] -> 3x3 (9), 5x5 (25), 7x7 (49), 9x9 (81)
        raw_radii = [int(r) for r in res_cfg.get("ring_radii", [1, 2, 3, 4])]
        # Ensure largest ring fits strictly inside grid so unseen outer patches remain for target prediction
        max_allowed_r = max(0, (self.grid_size - 2) // 2)
        self.ring_radii = [min(r, max_allowed_r) for r in raw_radii]
        self.num_stages = len(self.ring_radii)
        self.stage_ranges = _split_block_indices(total_depth, self.num_stages)

        # Fusion mode: "concat" (preserves exact EMA activation scale) or "add" (ablation)
        self.fusion_mode = str(res_cfg.get("fusion_mode", "concat")).lower()
        if self.fusion_mode not in ("add", "concat"):
            raise ValueError(f"fusion_mode must be 'add' or 'concat', got '{self.fusion_mode}'.")

        # Optional learnable ring-level indicator embedding (disabled by default for EMA parity)
        self.use_ring_embed = bool(res_cfg.get("use_ring_embed", False))
        if self.use_ring_embed:
            self.ring_embed = nn.Parameter(torch.zeros(self.num_stages, 1, 1, embed_dim))
            nn.init.normal_(self.ring_embed, std=0.02)
        else:
            self.ring_embed = None

        # Per-stage LayerNorm for intermediate stages (0..K-2); final stage reuses
        # context_encoder.norm so it receives gradients (DDP-safe) and EMA-syncs to target_encoder.norm.
        self.stage_norms = nn.ModuleList([nn.LayerNorm(embed_dim, eps=1e-6) for _ in range(max(0, self.num_stages - 1))])

        # Multi-scale layer-wise predictors (Pred_1 ... Pred_K)
        self.predictor_type = str(res_cfg.get("predictor_type", "transformer")).lower()
        raw_pred_dim = model_cfg.get("predictor_embed_dim", "auto")
        pred_embed_dim = max(96, embed_dim // 2) if raw_pred_dim in (None, "auto") else int(raw_pred_dim)
        pred_depth = int(model_cfg.get("predictor_depth", 2))
        raw_pred_heads = model_cfg.get("predictor_num_heads", "auto")
        pred_heads = self.context_encoder.num_heads if raw_pred_heads in (None, "auto") else int(raw_pred_heads)
        if pred_embed_dim % pred_heads != 0:
            pred_heads = self.context_encoder.num_heads
            pred_embed_dim = (pred_embed_dim // pred_heads) * pred_heads

        if self.predictor_type == "transformer":
            self.predictors = nn.ModuleList(
                [
                    vit_predictor(
                        num_patches=self.num_patches,
                        embed_dim=embed_dim,
                        predictor_embed_dim=pred_embed_dim,
                        depth=pred_depth,
                        num_heads=pred_heads,
                    )
                    for _ in range(self.num_stages)
                ]
            )
        elif self.predictor_type == "mlp":
            self.predictors = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(embed_dim, pred_embed_dim),
                        nn.GELU(),
                        nn.Linear(pred_embed_dim, embed_dim),
                    )
                    for _ in range(self.num_stages)
                ]
            )
        else:
            raise ValueError(f"predictor_type must be 'transformer' or 'mlp', got '{self.predictor_type}'.")

        # Deep supervision weights: lambda_1 < lambda_2 < ... < lambda_K (normalized to sum to 1)
        raw_weights = res_cfg.get("stage_weights", None)
        if raw_weights is None or len(raw_weights) != self.num_stages:
            raw_weights = [float(i + 1) for i in range(self.num_stages)]
        w_sum = sum(float(w) for w in raw_weights)
        self.stage_weights = [float(w) / w_sum for w in raw_weights]

        self.loss_type = str(res_cfg.get("loss_type", "smooth_l1")).lower()  # "smooth_l1" or "mse"
        self.max_target_patches = int(res_cfg.get("max_target_patches", 64))

        self.ema_start = float(ema_cfg.get("start", 0.996))
        self.ema_end = float(ema_cfg.get("end", 1.0))

    @property
    def feature_dim(self) -> int:
        return int(self.context_encoder.embed_dim)

    def _sample_concentric_masks(
        self, batch_size: int, device: torch.device
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Sample a random valid center (cy, cx) per image and build:
          - stage_new_indices: list of K tensors, where stage_new_indices[0] has (B, N_0) seed indices
            and stage_new_indices[k] has (B, N_k - N_{k-1}) newly revealed border ring indices.
          - target_indices: (B, N_tgt) patch indices strictly outside the largest context window.
        """
        G = self.grid_size
        max_r = max(self.ring_radii)
        low = max_r
        high = G - max_r  # exclusive upper bound; guaranteed high > low because max_r <= (G-2)//2

        cy = torch.randint(low, high, (batch_size,), device=device)
        cx = torch.randint(low, high, (batch_size,), device=device)

        # Precompute relative (dy, dx) offsets for each concentric ring shell
        stage_new_indices: List[torch.Tensor] = []
        prev_offsets = set()
        for r in self.ring_radii:
            cur_offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
            new_offsets = [off for off in cur_offsets if off not in prev_offsets]
            prev_offsets.update(cur_offsets)

            if len(new_offsets) == 0:
                stage_new_indices.append(torch.empty((batch_size, 0), dtype=torch.long, device=device))
            else:
                dy_t = torch.tensor([o[0] for o in new_offsets], dtype=torch.long, device=device).unsqueeze(0)
                dx_t = torch.tensor([o[1] for o in new_offsets], dtype=torch.long, device=device).unsqueeze(0)
                idx = (cy.unsqueeze(1) + dy_t) * G + (cx.unsqueeze(1) + dx_t)  # (B, N_new)
                stage_new_indices.append(idx)

        # Target patches: all patches strictly outside the largest visible square
        all_seen = torch.cat(stage_new_indices, dim=1)  # (B, (2*max_r+1)^2)
        seen_mask = torch.zeros((batch_size, self.num_patches), dtype=torch.bool, device=device)
        seen_mask.scatter_(1, all_seen, True)
        unseen_mask = ~seen_mask  # every row has identical count: G^2 - (2*max_r+1)^2
        n_unseen = int(unseen_mask[0].sum().item())
        target_indices = torch.nonzero(unseen_mask, as_tuple=False)[:, 1].view(batch_size, n_unseen)

        # Prefer contiguous nearest outer rings around the visible window instead of scattered patches
        if self.max_target_patches > 0 and n_unseen > self.max_target_patches:
            ty = target_indices // G
            tx = target_indices % G
            cheb = torch.maximum((ty - cy.unsqueeze(1)).abs(), (tx - cx.unsqueeze(1)).abs()).float()
            # Small random jitter (<0.5) breaks ties uniformly within the outermost partial ring
            order = (cheb + torch.rand_like(cheb) * 0.5).argsort(dim=1)[:, : self.max_target_patches]
            target_indices = torch.gather(target_indices, dim=1, index=order)

        return stage_new_indices, target_indices

    def _compute_stage_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "smooth_l1":
            return F.smooth_l1_loss(pred, target)
        # Default: L2 squared (MSE) as specified in the proposal
        return F.mse_loss(pred, target)

    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        imgs, labels = batch
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        B = imgs.size(0)

        # 1. Target Encoder (EMA, stop-gradient, deterministic eval mode) on full image
        self.target_encoder.eval()
        with torch.no_grad():
            h_full = self.target_encoder(imgs)  # (B, N, D)
            h_full_norm = F.layer_norm(h_full, (h_full.size(-1),))
            probe_features = h_full.mean(dim=1).detach()

        # 2. Sample concentric context rings (1 -> 9 -> 25 -> 49) & outer target patches
        stage_new_indices, target_indices = self._sample_concentric_masks(B, device)

        if self.predictor_type == "transformer":
            z_target = apply_masks(h_full_norm, [target_indices])  # (B, N_tgt, D)
        else:
            z_target = h_full_norm.mean(dim=1)  # (B, D) global f_0

        # 3. Embed raw patches once via Context Encoder PatchEmbed + PosEmbed
        raw_tokens = self.context_encoder.patch_embed(imgs)
        raw_tokens = raw_tokens + self.context_encoder.interpolate_pos_encoding(raw_tokens, self.context_encoder.pos_embed)

        # 4. Sequential progressive context expansion across K residual stages + Deep Supervision
        # Learnable [CLS]/register token(s) accompany Stage 0 (N = R + 1 >= 2) so Q/K attention
        # weights in shallow ViT blocks receive non-zero gradients instead of degenerate N=1 softmax.
        total_loss = raw_tokens.new_tensor(0.0)
        metrics: Dict[str, float] = {}

        n_reg = self.num_register_tokens
        regs_cur = (
            self.context_encoder.register_tokens.expand(B, -1, -1)
            if self.context_encoder.register_tokens is not None
            else None
        )
        h_cur: torch.Tensor | None = None
        cur_indices: torch.Tensor | None = None
        raw_inner_so_far: torch.Tensor | None = None

        for k in range(self.num_stages):
            new_idx = stage_new_indices[k]
            if new_idx.size(1) > 0:
                new_tokens = apply_masks(raw_tokens, [new_idx])  # (B, N_new, D)
                if self.ring_embed is not None:
                    new_tokens = new_tokens + self.ring_embed[k]
            else:
                new_tokens = None

            if k == 0:
                patches_k = new_tokens
                cur_indices = new_idx
                raw_inner_so_far = new_tokens
            else:
                # Residual fusion of processed inner patch tokens + newly unveiled border context
                inner = (h_cur + raw_inner_so_far) if self.fusion_mode == "add" else h_cur
                if new_tokens is not None:
                    patches_k = torch.cat([inner, new_tokens], dim=1)
                    cur_indices = torch.cat([cur_indices, new_idx], dim=1)
                    raw_inner_so_far = torch.cat([raw_inner_so_far, new_tokens], dim=1)
                else:
                    patches_k = inner

            # Prepend [CLS]/register tokens before processing stage k blocks
            x_k = torch.cat([regs_cur, patches_k], dim=1) if regs_cur is not None else patches_k

            blk_start, blk_end = self.stage_ranges[k]
            for blk_idx in range(blk_start, blk_end):
                x_k = self.context_encoder.blocks[blk_idx](x_k)

            if regs_cur is not None:
                regs_cur = x_k[:, :n_reg]
                h_cur = x_k[:, n_reg:]
            else:
                h_cur = x_k

            # Deep supervision branch at stage k (final stage uses context_encoder.norm)
            norm_k = self.context_encoder.norm if k == self.num_stages - 1 else self.stage_norms[k]
            if self.predictor_type == "transformer":
                h_normed = norm_k(h_cur)
                pred_k = self.predictors[k](h_normed, [cur_indices], [target_indices])
            else:
                # Pool [CLS]/register + visible patches when predicting global target f_0
                pooled_in = norm_k(x_k).mean(dim=1)
                pred_k = self.predictors[k](pooled_in)

            stage_loss = self._compute_stage_loss(pred_k, z_target)
            total_loss = total_loss + self.stage_weights[k] * stage_loss
            metrics[f"loss_s{k + 1}"] = float(stage_loss.detach().item())

        metrics["loss"] = float(total_loss.detach().item())
        return total_loss, metrics, probe_features, labels

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(x).mean(dim=1)

    def on_step_end(self, step: int, total_steps: int) -> None:
        m = ema_momentum_value(step, total_steps, start_m=self.ema_start, end_m=self.ema_end)
        update_ema(self.context_encoder, self.target_encoder, momentum=m)
