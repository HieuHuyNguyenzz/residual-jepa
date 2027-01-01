"""
Res-JEPA (Progressive Context-Expansion JEPA with Deep Supervision):
  - Target-First Proportional Expansion: samples compact semantic target blocks first, then
    grows concentric context rings outward across K residual stages using uniform fractions
    p_k = k / K of all non-target patches (e.g. 25% -> 50% -> 75% -> 100% for K=4,
    20% -> 40% -> 60% -> 80% -> 100% for K=5), completely resolution- and grid-agnostic.
  - Depth-Aligned Ring Entry: newly unveiled rings traverse shared preceding blocks[0..b_k-1]
    independently before clean concatenation so every token matches dense EMA depth & scale.
  - Weight-Shared 6-layer Stage-Conditioned Predictor with linear depth-increasing supervision
    weights lambda_k = 2k / (K*(K+1)) against a stop-gradient EMA Target Encoder.
"""

import copy
import math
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

        # Progressive stages K: context expands uniformly as p_k = k / K of all non-target patches
        # (e.g. K=4 -> 25%-50%-75%-100%; K=5 -> 20%-40%-60%-80%-100%), resolution- and grid-agnostic.
        self.num_stages = int(res_cfg.get("num_stages", 4))
        self.encoder_mode = str(res_cfg.get("encoder_mode", "split")).lower()
        if self.encoder_mode not in ("split", "loop"):
            raise ValueError(f"encoder_mode must be 'split' or 'loop', got '{self.encoder_mode}'.")
        if self.encoder_mode == "split":
            self.stage_ranges = _split_block_indices(total_depth, self.num_stages)
            self.loop_gate = None
        else:
            # Backbone-agnostic loop mode: run the full encoder (0..total_depth) at every stage k
            self.stage_ranges = [(0, total_depth) for _ in range(self.num_stages)]
            self.loop_gate = (
                nn.Parameter(torch.full((1, 1, embed_dim), 0.1))
                if self.num_stages > 1
                else None
            )
        self.stage_fractions = [(k + 1) / self.num_stages for k in range(self.num_stages)]

        # Fusion mode: "concat" (preserves exact EMA activation scale) or "add" (ablation)
        self.fusion_mode = str(res_cfg.get("fusion_mode", "concat")).lower()
        if self.fusion_mode not in ("add", "concat"):
            raise ValueError(f"fusion_mode must be 'add' or 'concat', got '{self.fusion_mode}'.")

        # Depth-aligned ring entry: pass newly revealed border tokens through shared blocks[0..blk_start-1]
        # independently before fusing at stage k so every token enters blocks[blk_start..] at exact depth blk_start.
        self.depth_aligned_rings = bool(res_cfg.get("depth_aligned_rings", True))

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

        # Multi-scale layer-wise predictors (default: 1 shared 6-layer Transformer predictor matching I-JEPA
        # parameter count + learnable per-stage conditioning embedding, or K separate predictors if disabled)
        self.predictor_type = str(res_cfg.get("predictor_type", "transformer")).lower()
        self.shared_predictor = bool(res_cfg.get("shared_predictor", True))
        raw_pred_dim = model_cfg.get("predictor_embed_dim", "auto")
        pred_embed_dim = max(96, embed_dim // 2) if raw_pred_dim in (None, "auto") else int(raw_pred_dim)
        pred_depth = int(model_cfg.get("predictor_depth", 6))
        raw_pred_heads = model_cfg.get("predictor_num_heads", "auto")
        pred_heads = self.context_encoder.num_heads if raw_pred_heads in (None, "auto") else int(raw_pred_heads)
        if pred_embed_dim % pred_heads != 0:
            pred_heads = self.context_encoder.num_heads
            pred_embed_dim = (pred_embed_dim // pred_heads) * pred_heads

        if self.predictor_type == "transformer":
            if self.shared_predictor:
                self.predictor = vit_predictor(
                    num_patches=self.num_patches,
                    embed_dim=embed_dim,
                    predictor_embed_dim=pred_embed_dim,
                    depth=pred_depth,
                    num_heads=pred_heads,
                )
                self.stage_pred_embed = nn.Parameter(torch.zeros(self.num_stages, 1, 1, pred_embed_dim))
                nn.init.normal_(self.stage_pred_embed, std=0.02)
                self.predictors = None
            else:
                self.predictor = None
                self.stage_pred_embed = None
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
            self.predictor = None
            self.stage_pred_embed = None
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

        # Deep supervision weights: lambda_k = 2k / (K*(K+1)) when "auto"/None (e.g. [0.1, 0.2, 0.3, 0.4] for K=4)
        raw_weights = res_cfg.get("stage_weights", "auto")
        if raw_weights in (None, "auto") or not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != self.num_stages:
            raw_weights = [float(i + 1) for i in range(self.num_stages)]
        w_sum = sum(float(w) for w in raw_weights)
        self.stage_weights = [float(w) / w_sum for w in raw_weights]

        self.loss_type = str(res_cfg.get("loss_type", "smooth_l1")).lower()  # "smooth_l1" or "mse"
        self.max_target_patches = int(res_cfg.get("max_target_patches", 64))
        self.target_mode = str(res_cfg.get("target_mode", "blocks")).lower()  # "blocks" or "outer"
        self.num_target_blocks = int(res_cfg.get("num_target_blocks", 2))
        self.target_block_scale = tuple(float(x) for x in res_cfg.get("target_block_scale", (0.15, 0.22)))
        self.target_aspect_ratio = tuple(float(x) for x in res_cfg.get("target_aspect_ratio", (0.75, 1.5)))

        self.ema_start = float(ema_cfg.get("start", 0.996))
        self.ema_end = float(ema_cfg.get("end", 1.0))

    @property
    def feature_dim(self) -> int:
        return int(self.context_encoder.embed_dim)

    def _sample_target_block_hw(self, device: torch.device) -> Tuple[int, int]:
        G = self.grid_size
        r = float(torch.rand(1, device="cpu").item())
        min_s, max_s = self.target_block_scale
        area = max(1.0, self.num_patches * (min_s + r * (max_s - min_s)))
        r_ar = float(torch.rand(1, device="cpu").item())
        min_ar, max_ar = self.target_aspect_ratio
        ar = min_ar + r_ar * (max_ar - min_ar)
        h = max(1, min(int(round(math.sqrt(area * ar))), G - 1))
        w = max(1, min(int(round(math.sqrt(area / ar))), G - 1))
        return h, w

    def _sample_concentric_masks(
        self, batch_size: int, device: torch.device
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Build progressive concentric visible ring indices and disjoint target indices:
          - target_mode == "blocks" (Target-First, default):
              1) Sample compact rectangular target blocks anywhere on the GxG grid (covering foreground objects).
              2) Sample a context seed (cy, cx) strictly outside the target union and expand concentric
                 rings S1 -> ... -> SK outward over non-target patches, progressively closing in around targets.
          - target_mode == "outer" (ablation):
              Expand concentric rings from an unrestricted center (cy, cx) and predict unseen outer patches.
        """
        G = self.grid_size
        coords = torch.arange(self.num_patches, device=device)
        py = (coords // G).unsqueeze(0)  # (1, N)
        px = (coords % G).unsqueeze(0)   # (1, N)

        if self.target_mode == "blocks":
            # 1. Sample compact rectangular target blocks anywhere in [0, G) x [0, G)
            tgt_mask = torch.zeros((batch_size, G, G), dtype=torch.bool, device=device)
            for _ in range(max(1, self.num_target_blocks)):
                bh, bw = self._sample_target_block_hw(device)
                top = torch.randint(0, G - bh + 1, (batch_size, 1, 1), device=device)
                left = torch.randint(0, G - bw + 1, (batch_size, 1, 1), device=device)
                yy = torch.arange(G, device=device).view(1, G, 1)
                xx = torch.arange(G, device=device).view(1, 1, G)
                blk = (yy >= top) & (yy < top + bh) & (xx >= left) & (xx < left + bw)
                tgt_mask = tgt_mask | blk

            tgt_flat = tgt_mask.view(batch_size, self.num_patches)  # (B, N)
            # Ensure every image keeps enough non-target patches for context and >=1 target patch
            n_tgt_per_img = tgt_flat.sum(dim=1)
            min_tgt = int(n_tgt_per_img.min().item())
            max_tgt = int(n_tgt_per_img.max().item())
            max_visible = max(1, self.num_patches - max_tgt)

            # Extract uniform (B, min_tgt) target indices per image
            tgt_priority = torch.where(
                tgt_flat,
                torch.rand((batch_size, self.num_patches), device=device),
                torch.full((batch_size, self.num_patches), 2.0, device=device),
            )
            target_indices = tgt_priority.argsort(dim=1)[:, : max(1, min_tgt)]

            # 2. Sample context seed (cy, cx) strictly outside tgt_flat
            seed_priority = torch.where(
                ~tgt_flat,
                torch.rand((batch_size, self.num_patches), device=device),
                torch.full((batch_size, self.num_patches), 2.0, device=device),
            )
            seed_idx = seed_priority.argmin(dim=1)  # (B,)
            cy = seed_idx // G
            cx = seed_idx % G

            # 3. Expand concentric rings outward strictly over non-target patches
            dy = (py - cy.unsqueeze(1)).abs().float()
            dx = (px - cx.unsqueeze(1)).abs().float()
            dist = (
                torch.maximum(dy, dx)
                + 1e-3 * (dy.pow(2) + dx.pow(2)).sqrt()
                + 1e-5 * torch.rand((batch_size, self.num_patches), device=device)
            )
            dist = dist.masked_fill(tgt_flat, 1e6)
            sorted_idx = dist.argsort(dim=1)

            stage_new_indices: List[torch.Tensor] = []
            prev_count = 0
            for k, frac in enumerate(self.stage_fractions):
                if k == self.num_stages - 1:
                    target_count = max_visible
                else:
                    target_count = max(1, min(int(round(frac * max_visible)), max_visible))
                target_count = max(target_count, prev_count)
                stage_new_indices.append(sorted_idx[:, prev_count:target_count])
                prev_count = target_count

            return stage_new_indices, target_indices

        # Legacy "outer" mode: unrestricted center (cy, cx) + unseen outer patches as targets
        cy = torch.randint(0, G, (batch_size,), device=device)
        cx = torch.randint(0, G, (batch_size,), device=device)
        dy = (py - cy.unsqueeze(1)).abs().float()
        dx = (px - cx.unsqueeze(1)).abs().float()
        dist = (
            torch.maximum(dy, dx)
            + 1e-3 * (dy.pow(2) + dx.pow(2)).sqrt()
            + 1e-5 * torch.rand((batch_size, self.num_patches), device=device)
        )
        sorted_idx = dist.argsort(dim=1)

        stage_new_indices = []
        prev_count = 0
        max_visible = max(self.num_stages, int(round(0.6 * self.num_patches)))
        for k, frac in enumerate(self.stage_fractions):
            target_count = max_visible if k == self.num_stages - 1 else max(1, int(round(frac * max_visible)))
            target_count = max(target_count, prev_count)
            stage_new_indices.append(sorted_idx[:, prev_count:target_count])
            prev_count = target_count

        target_indices = sorted_idx[:, prev_count:]
        if self.max_target_patches > 0 and target_indices.size(1) > self.max_target_patches:
            target_indices = target_indices[:, : self.max_target_patches]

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
            blk_start, blk_end = self.stage_ranges[k]
            new_idx = stage_new_indices[k]
            if new_idx.size(1) > 0:
                new_raw = apply_masks(raw_tokens, [new_idx])  # (B, N_new, D)
                if self.ring_embed is not None:
                    new_raw = new_raw + self.ring_embed[k]
                if self.encoder_mode == "split" and self.depth_aligned_rings and blk_start > 0:
                    # Process newly revealed ring independently through blocks[0..blk_start-1]
                    # so all tokens entering stage k share identical semantic depth blk_start
                    new_tokens = new_raw
                    for pre_idx in range(blk_start):
                        new_tokens = self.context_encoder.blocks[pre_idx](new_tokens)
                else:
                    new_tokens = new_raw
            else:
                new_raw = None
                new_tokens = None

            if k == 0:
                patches_k = new_tokens
                cur_indices = new_idx
                raw_inner_so_far = new_raw
            else:
                # Residual fusion of processed inner patch tokens + newly unveiled border context
                if self.encoder_mode == "loop":
                    h_norm = F.layer_norm(h_cur, (h_cur.size(-1),))
                    inner = raw_inner_so_far + self.loop_gate * h_norm
                else:
                    inner = (h_cur + raw_inner_so_far) if self.fusion_mode == "add" else h_cur
                if new_tokens is not None:
                    patches_k = torch.cat([inner, new_tokens], dim=1)
                    cur_indices = torch.cat([cur_indices, new_idx], dim=1)
                    raw_inner_so_far = torch.cat([raw_inner_so_far, new_raw], dim=1)
                else:
                    patches_k = inner

            # Prepend [CLS]/register tokens before processing stage k blocks
            x_k = torch.cat([regs_cur, patches_k], dim=1) if regs_cur is not None else patches_k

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
                if self.shared_predictor:
                    pred_k = self.predictor(
                        h_normed,
                        [cur_indices],
                        [target_indices],
                        cond_embed=self.stage_pred_embed[k],
                    )
                else:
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
