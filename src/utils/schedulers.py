import math
from typing import Iterable, List, Tuple
import torch
import torch.nn as nn


def split_weight_decay_params(
    named_parameters: Iterable[Tuple[str, nn.Parameter]],
    weight_decay: float,
) -> List[dict]:
    """Exclude 1D parameters (biases, LayerNorm/BatchNorm weights) and mask tokens from weight decay."""
    decay, no_decay = [], []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "mask_token" in name
            or "pos_embed" in name
            or "register_tokens" in name
            or "ring_embed" in name
            or "stage_pred_embed" in name
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "WD_exclude": True})
    return groups


class CosineLRSchedule:
    """Step-level linear warmup followed by cosine annealing."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        start_lr: float,
        ref_lr: float,
        total_steps: int,
        final_lr: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.warmup_steps = max(0, int(warmup_steps))
        self.start_lr = float(start_lr)
        self.ref_lr = float(ref_lr)
        self.total_steps = max(1, int(total_steps))
        self.final_lr = float(final_lr)
        self._step = 0

    def step(self) -> float:
        self._step += 1
        if self.warmup_steps > 0 and self._step <= self.warmup_steps:
            progress = self._step / float(self.warmup_steps)
            new_lr = self.start_lr + progress * (self.ref_lr - self.start_lr)
        else:
            denom = max(1, self.total_steps - self.warmup_steps)
            progress = min(1.0, (self._step - self.warmup_steps) / float(denom))
            new_lr = self.final_lr + 0.5 * (self.ref_lr - self.final_lr) * (1.0 + math.cos(math.pi * progress))

        for group in self.optimizer.param_groups:
            lr_scale = group.get("lr_scale", 1.0)
            group["lr"] = new_lr * lr_scale
        return new_lr


class CosineWDSchedule:
    """Step-level cosine weight decay schedule (matches I-JEPA)."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        ref_wd: float,
        final_wd: float,
        total_steps: int,
    ):
        self.optimizer = optimizer
        self.ref_wd = float(ref_wd)
        self.final_wd = float(final_wd)
        self.total_steps = max(1, int(total_steps))
        self._step = 0

    def step(self) -> float:
        self._step += 1
        progress = min(1.0, self._step / float(self.total_steps))
        new_wd = self.final_wd + 0.5 * (self.ref_wd - self.final_wd) * (1.0 + math.cos(math.pi * progress))
        for group in self.optimizer.param_groups:
            if not group.get("WD_exclude", False):
                group["weight_decay"] = new_wd
        return new_wd


def ema_momentum_value(step: int, total_steps: int, start_m: float = 0.996, end_m: float = 1.0) -> float:
    progress = min(1.0, max(0.0, step / float(max(1, total_steps))))
    return start_m + progress * (end_m - start_m)


@torch.no_grad()
def update_ema(online: nn.Module, target: nn.Module, momentum: float) -> None:
    for p_q, p_k in zip(online.parameters(), target.parameters()):
        p_k.data.mul_(momentum).add_(p_q.detach().data, alpha=1.0 - momentum)
