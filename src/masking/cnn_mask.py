"""2D Spatial Multi-Block, Random, and Concentric Ring Masking for Sparse ResNet JEPA methods."""

import math
from typing import List, Tuple
import torch


class SpatialMultiBlockMask:
    """Multi-block spatial masking operating on ResNet final feature maps (H_f x W_f)."""

    def __init__(
        self,
        input_size: Tuple[int, int] | int = 224,
        patch_size: int = 16,
        enc_mask_scale: Tuple[float, float] = (0.85, 1.0),
        pred_mask_scale: Tuple[float, float] = (0.15, 0.25),
        aspect_ratio: Tuple[float, float] = (0.75, 1.5),
        num_enc_blocks: int = 1,
        num_pred_blocks: int = 4,
        min_keep: int = 4,
        allow_overlap: bool = False,
    ):
        if not isinstance(input_size, tuple):
            input_size = (int(input_size), int(input_size))
        self.patch_size = int(patch_size)
        self.height = input_size[0] // self.patch_size
        self.width = input_size[1] // self.patch_size
        self.enc_mask_scale = tuple(enc_mask_scale)
        self.pred_mask_scale = tuple(pred_mask_scale)
        self.aspect_ratio = tuple(aspect_ratio)
        self.nenc = int(num_enc_blocks)
        self.npred = int(num_pred_blocks)
        self.min_keep = min(int(min_keep), max(1, (self.height * self.width) // 6))
        self.allow_overlap = bool(allow_overlap)
        self._itr_counter = 0

    def step(self) -> int:
        self._itr_counter += 1
        return self._itr_counter

    def _sample_block_size(self, generator: torch.Generator, scale, aspect_ratio_scale) -> Tuple[int, int]:
        _rand = torch.rand(1, generator=generator).item()
        min_s, max_s = scale
        mask_scale = min_s + _rand * (max_s - min_s)
        max_keep = max(1, int(self.height * self.width * mask_scale))
        min_ar, max_ar = aspect_ratio_scale
        aspect_ratio = min_ar + _rand * (max_ar - min_ar)
        h = max(1, min(int(round(math.sqrt(max_keep * aspect_ratio))), self.height))
        w = max(1, min(int(round(math.sqrt(max_keep / aspect_ratio))), self.width))
        return h, w

    def _sample_block_mask(self, b_size: Tuple[int, int], acceptable_regions=None):
        h, w = b_size

        def constrain_mask(mask, tries=0):
            n_regions = max(int(len(acceptable_regions) - tries), 0)
            for k in range(n_regions):
                mask *= acceptable_regions[k]

        tries = 0
        timeout = og_timeout = 20
        valid_mask = False
        mask = None
        top, left = 0, 0
        min_req = min(self.min_keep, max(1, h * w - 1))

        while not valid_mask:
            top = int(torch.randint(0, max(1, self.height - h + 1), (1,)).item())
            left = int(torch.randint(0, max(1, self.width - w + 1), (1,)).item())
            grid = torch.zeros((self.height, self.width), dtype=torch.int32)
            grid[top : top + h, left : left + w] = 1
            if acceptable_regions is not None:
                constrain_mask(grid, tries)
            nz = torch.nonzero(grid.flatten(), as_tuple=False)
            valid_mask = len(nz) >= min_req
            if not valid_mask:
                timeout -= 1
                if timeout == 0:
                    tries += 1
                    timeout = og_timeout
                    if acceptable_regions is None or tries > len(acceptable_regions):
                        min_req = 1
            else:
                mask = nz.squeeze(-1)

        comp = torch.ones((self.height, self.width), dtype=torch.int32)
        comp[top : top + h, left : left + w] = 0
        return mask, comp

    def _indices_to_hw(self, indices: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(self.height * self.width, dtype=torch.bool)
        mask[indices] = True
        return mask.view(self.height, self.width)

    def __call__(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator()
        g.manual_seed(self.step())
        p_size = self._sample_block_size(g, self.pred_mask_scale, self.aspect_ratio)
        e_size = self._sample_block_size(g, self.enc_mask_scale, (1.0, 1.0))

        enc_masks, pred_masks = [], []
        for _ in range(batch_size):
            masks_p, masks_c = [], []
            for _ in range(self.npred):
                m, mc = self._sample_block_mask(p_size)
                masks_p.append(m)
                masks_c.append(mc)
            acceptable = None if self.allow_overlap else masks_c
            masks_e = [self._sample_block_mask(e_size, acceptable_regions=acceptable)[0] for _ in range(self.nenc)]
            pred_masks.append(self._indices_to_hw(torch.cat(masks_p).unique()))
            enc_masks.append(self._indices_to_hw(torch.cat(masks_e).unique()))

        return torch.stack(enc_masks, dim=0), torch.stack(pred_masks, dim=0)


def sample_cnn_masks(
    batch_size: int,
    fmap_h: int,
    fmap_w: int,
    device: torch.device,
    strategy: str = "mixed",
    mask_ratio: float = 0.6,
    mixed_multi_block_ratio: float = 0.75,
    multi_block_mask: SpatialMultiBlockMask | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    chosen = strategy
    if strategy == "mixed":
        chosen = "multi-block" if torch.rand(1).item() < mixed_multi_block_ratio else "random"

    if chosen == "random":
        total = fmap_h * fmap_w
        len_keep = max(1, min(total - 1, round(total * (1.0 - mask_ratio))))
        idx = torch.rand(batch_size, total).argsort(dim=1)[:, :len_keep].to(device)
        ctx = torch.zeros(batch_size, total, dtype=torch.bool, device=device).scatter_(1, idx, True).view(batch_size, 1, fmap_h, fmap_w)
        return ctx, ctx.logical_not()

    if chosen == "multi-block":
        ctx, tgt = multi_block_mask(batch_size)
        return ctx.unsqueeze(1).to(device=device, dtype=torch.bool), tgt.unsqueeze(1).to(device=device, dtype=torch.bool)

    raise ValueError(f"Unknown CNN mask strategy: {strategy}")


def sample_concentric_spatial_masks(
    batch_size: int,
    grid_h: int,
    grid_w: int,
    num_stages: int,
    device: torch.device,
    num_target_blocks: int = 2,
    target_block_scale: Tuple[float, float] = (0.15, 0.22),
    target_aspect_ratio: Tuple[float, float] = (0.75, 1.5),
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    Target-First proportional 2D masks of shape (B, 1, grid_h, grid_w) for CNN-Res-JEPA:
      1) Sample compact rectangular target blocks T anywhere on the HxW grid.
      2) Sample a context seed strictly outside T and grow concentric visible masks uniformly
         by stage fraction p_k = k / K (25% -> 50% -> 75% -> 100% of all non-target cells).
    """
    num_cells = grid_h * grid_w
    tgt_mask = torch.zeros((batch_size, grid_h, grid_w), dtype=torch.bool, device=device)
    min_s, max_s = target_block_scale
    min_ar, max_ar = target_aspect_ratio
    for _ in range(max(1, num_target_blocks)):
        r = float(torch.rand(1, device="cpu").item())
        area = max(1.0, num_cells * (min_s + r * (max_s - min_s)))
        r_ar = float(torch.rand(1, device="cpu").item())
        ar = min_ar + r_ar * (max_ar - min_ar)
        bh = max(1, min(int(round(math.sqrt(area * ar))), grid_h - 1))
        bw = max(1, min(int(round(math.sqrt(area / ar))), grid_w - 1))
        top = torch.randint(0, grid_h - bh + 1, (batch_size, 1, 1), device=device)
        left = torch.randint(0, grid_w - bw + 1, (batch_size, 1, 1), device=device)
        yy = torch.arange(grid_h, device=device).view(1, grid_h, 1)
        xx = torch.arange(grid_w, device=device).view(1, 1, grid_w)
        tgt_mask = tgt_mask | ((yy >= top) & (yy < top + bh) & (xx >= left) & (xx < left + bw))

    tgt_flat = tgt_mask.view(batch_size, num_cells)
    non_tgt_counts = (~tgt_flat).sum(dim=1)  # (B,)

    seed_prio = torch.where(
        ~tgt_flat,
        torch.rand((batch_size, num_cells), device=device),
        torch.full((batch_size, num_cells), 2.0, device=device),
    )
    seed_idx = seed_prio.argmin(dim=1)
    cy = seed_idx // grid_w
    cx = seed_idx % grid_w

    coords = torch.arange(num_cells, device=device)
    py = (coords // grid_w).unsqueeze(0)
    px = (coords % grid_w).unsqueeze(0)
    dy = (py - cy.unsqueeze(1)).abs().float()
    dx = (px - cx.unsqueeze(1)).abs().float()
    dist = (
        torch.maximum(dy, dx)
        + 1e-3 * (dy.pow(2) + dx.pow(2)).sqrt()
        + 1e-5 * torch.rand((batch_size, num_cells), device=device)
    )
    dist = dist.masked_fill(tgt_flat, 1e6)
    ranks = dist.argsort(dim=1).argsort(dim=1)  # rank 0..(N-1) per image

    ring_masks: List[torch.Tensor] = []
    for k in range(num_stages):
        if k == num_stages - 1:
            vis_flat = ~tgt_flat
        else:
            frac = (k + 1) / num_stages
            cutoff = (non_tgt_counts.float() * frac).round().long().clamp(min=1)
            vis_flat = (~tgt_flat) & (ranks < cutoff.unsqueeze(1))
        ring_masks.append(vis_flat.view(batch_size, 1, grid_h, grid_w))

    target_mask = tgt_mask.unsqueeze(1)
    return ring_masks, target_mask
