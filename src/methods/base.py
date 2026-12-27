from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterable, Optional, Tuple
import torch
import torch.nn as nn


class BaseJEPAMethod(nn.Module, ABC):
    """Unified interface implemented by all ViT and Sparse ResNet JEPA benchmark methods."""

    method_name: str = "base"
    requires_multi_view: bool = False

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """Dimensionality D of representations returned by extract_features(x)."""

    def build_collate_fn(self) -> Optional[Callable]:
        """Optional custom DataLoader collate_fn (used by patch-masked ViT JEPAs)."""
        return None

    def forward(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        """Delegate forward() to forward_loss() so PyTorch DDP hooks fire properly."""
        return self.forward_loss(batch, device)

    @abstractmethod
    def forward_loss(
        self, batch: Any, device: torch.device
    ) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor]:
        """
        Compute SSL pretraining loss on a single batch.
        Returns:
            loss: scalar tensor to backpropagate
            metrics: dict of scalar float metrics for logging
            probe_features: detached (B, D) features for optional online linear probing
            labels: (B,) integer labels on `device`
        """

    @abstractmethod
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract frozen inference representations (B, D) for k-NN & Linear Probing."""

    def on_step_end(self, step: int, total_steps: int) -> None:
        """Hook called after optimizer.step() (used for EMA target encoder updates)."""

    def get_trainable_named_parameters(self) -> Iterable[Tuple[str, nn.Parameter]]:
        return ((n, p) for n, p in self.named_parameters() if p.requires_grad)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_params": total, "trainable_params": trainable}
