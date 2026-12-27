"""Multi-block patch masking from Meta's I-JEPA (also used by Probabilistic I-JEPA)."""

import math
from typing import List, Tuple
import torch


def apply_masks(x: torch.Tensor, masks: List[torch.Tensor]) -> torch.Tensor:
    """
    Gather patches specified by `masks`.
    Args:
        x: [B, N, D]
        masks: list of [B, K] index tensors
    Returns:
        [len(masks) * B, K, D]
    """
    all_x = []
    for m in masks:
        mask_keep = m.unsqueeze(-1).repeat(1, 1, x.size(-1))
        all_x.append(torch.gather(x, dim=1, index=mask_keep))
    return torch.cat(all_x, dim=0)


def repeat_interleave_batch(x: torch.Tensor, B: int, repeat: int) -> torch.Tensor:
    N = len(x) // B
    return torch.cat(
        [torch.cat([x[i * B : (i + 1) * B] for _ in range(repeat)], dim=0) for i in range(N)],
        dim=0,
    )


class PatchMaskCollator:
    """I-JEPA multi-block patch mask collator, safe for both standard (14x14) and small (8x8) grids."""

    def __init__(
        self,
        input_size: Tuple[int, int] | int = 224,
        patch_size: int = 16,
        enc_mask_scale: Tuple[float, float] = (0.85, 1.0),
        pred_mask_scale: Tuple[float, float] = (0.15, 0.2),
        aspect_ratio: Tuple[float, float] = (0.75, 1.5),
        nenc: int = 1,
        npred: int = 4,
        min_keep: int = 4,
        allow_overlap: bool = False,
    ):
        if not isinstance(input_size, tuple):
            input_size = (int(input_size), int(input_size))
        self.patch_size = int(patch_size)
        self.height = input_size[0] // self.patch_size
        self.width = input_size[1] // self.patch_size
        if self.height < 2 or self.width < 2:
            raise ValueError(
                f"Patch grid ({self.height}x{self.width}) is too small for input_size={input_size}, "
                f"patch_size={self.patch_size}. Choose a smaller patch_size."
            )
        self.enc_mask_scale = tuple(enc_mask_scale)
        self.pred_mask_scale = tuple(pred_mask_scale)
        self.aspect_ratio = tuple(aspect_ratio)
        self.nenc = int(nenc)
        self.npred = int(npred)
        # Ensure min_keep is always feasible on small patch grids (e.g. 8x8 on CIFAR-10)
        self.min_keep = min(int(min_keep), max(1, (self.height * self.width) // 8))
        self.allow_overlap = bool(allow_overlap)
        self._itr_counter = -1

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
        h = int(round(math.sqrt(max_keep * aspect_ratio)))
        w = int(round(math.sqrt(max_keep / aspect_ratio)))
        h = max(1, min(h, self.height))
        w = max(1, min(w, self.width))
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
            mask_grid = torch.zeros((self.height, self.width), dtype=torch.int32)
            mask_grid[top : top + h, left : left + w] = 1
            if acceptable_regions is not None:
                constrain_mask(mask_grid, tries)
            nonzero = torch.nonzero(mask_grid.flatten(), as_tuple=False)
            valid_mask = len(nonzero) >= min_req
            if not valid_mask:
                timeout -= 1
                if timeout == 0:
                    tries += 1
                    timeout = og_timeout
                    if acceptable_regions is None or tries > len(acceptable_regions):
                        min_req = 1
            else:
                mask = nonzero.squeeze(-1)

        mask_complement = torch.ones((self.height, self.width), dtype=torch.int32)
        mask_complement[top : top + h, left : left + w] = 0
        return mask, mask_complement

    def __call__(self, batch):
        B = len(batch)
        collated_batch = torch.utils.data.default_collate(batch)

        worker_info = torch.utils.data.get_worker_info()
        worker_offset = (worker_info.id * 1_000_000) if worker_info is not None else 0
        seed = self.step() + worker_offset
        g = torch.Generator()
        g.manual_seed(seed)
        p_size = self._sample_block_size(g, self.pred_mask_scale, self.aspect_ratio)
        e_size = self._sample_block_size(g, self.enc_mask_scale, (1.0, 1.0))

        collated_masks_pred, collated_masks_enc = [], []
        min_keep_pred = self.height * self.width
        min_keep_enc = self.height * self.width

        for _ in range(B):
            masks_p, masks_c = [], []
            for _ in range(self.npred):
                mask, mask_c = self._sample_block_mask(p_size)
                masks_p.append(mask)
                masks_c.append(mask_c)
                min_keep_pred = min(min_keep_pred, len(mask))
            collated_masks_pred.append(masks_p)

            acceptable_regions = None if self.allow_overlap else masks_c
            masks_e = []
            for _ in range(self.nenc):
                mask, _ = self._sample_block_mask(e_size, acceptable_regions=acceptable_regions)
                masks_e.append(mask)
                min_keep_enc = min(min_keep_enc, len(mask))
            collated_masks_enc.append(masks_e)

        collated_masks_pred = [[cm[:min_keep_pred] for cm in cm_list] for cm_list in collated_masks_pred]
        collated_masks_pred = torch.utils.data.default_collate(collated_masks_pred)

        collated_masks_enc = [[cm[:min_keep_enc] for cm in cm_list] for cm_list in collated_masks_enc]
        collated_masks_enc = torch.utils.data.default_collate(collated_masks_enc)

        return collated_batch, collated_masks_enc, collated_masks_pred
