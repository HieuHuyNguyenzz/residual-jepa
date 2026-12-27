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
    ring_radii: List[int],
    device: torch.device,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    Sample concentric 2D boolean masks of shape (B, 1, grid_h, grid_w) for CNN-Res-JEPA:
      - ring_masks[k]: visible region at stage k (1x1 -> 3x3 -> 5x5 -> 7x7)
      - target_mask: unseen outer region strictly outside the largest ring
    """
    max_r = min(max(ring_radii), max(0, (min(grid_h, grid_w) - 2) // 2))
    cy = torch.randint(max_r, grid_h - max_r, (batch_size,), device=device)
    cx = torch.randint(max_r, grid_w - max_r, (batch_size,), device=device)

    yy = torch.arange(grid_h, device=device).view(1, grid_h, 1)
    xx = torch.arange(grid_w, device=device).view(1, 1, grid_w)
    dy = (yy - cy.view(batch_size, 1, 1)).abs()
    dx = (xx - cx.view(batch_size, 1, 1)).abs()
    chebyshev = torch.maximum(dy, dx)  # (B, H, W)

    ring_masks = [(chebyshev <= min(r, max_r)).unsqueeze(1) for r in ring_radii]
    target_mask = ~ring_masks[-1]
    return ring_masks, target_mask
