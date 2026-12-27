from typing import Any, Dict

from .base import BaseJEPAMethod
from .cjepa import CJEPAMethod
from .cnn_jepa import CNNJEPAMethod
from .cnn_res_jepa import CNNResJEPAMethod
from .djepa import DJEPAMethod
from .ijepa import IJEPAMethod
from .iwm import IWMMethod
from .res_jepa import ResJEPAMethod
from .sjepa import SJEPAMethod

VIT_METHODS = (
    "ijepa",
    "pijepa",
    "cjepa",
    "sjepa",
    "iwm",
    "djepa",
    "res_jepa",
)

RESNET_METHODS = (
    "cnn_ijepa",
    "cnn_pijepa",
    "cnn_cjepa",
    "cnn_res_jepa",
)

METHOD_NAMES = VIT_METHODS + RESNET_METHODS


def build_method(cfg: Dict[str, Any]) -> BaseJEPAMethod:
    name = str(cfg["method"]).lower()
    # Track 1: Masked ViT JEPA
    if name == "ijepa":
        return IJEPAMethod(cfg, probabilistic=False)
    if name in ("pijepa", "p-ijepa", "probabilistic_ijepa"):
        return IJEPAMethod(cfg, probabilistic=True)
    if name in ("cjepa", "c-jepa", "contrastive_jepa"):
        return CJEPAMethod(cfg)
    if name in ("sjepa", "s-jepa", "stochastic_jepa"):
        return SJEPAMethod(cfg)
    if name in ("iwm", "image_world_model"):
        return IWMMethod(cfg)
    if name in ("djepa", "d-jepa", "denoising_jepa"):
        return DJEPAMethod(cfg)
    if name in ("res_jepa", "res-jepa", "resjepa"):
        return ResJEPAMethod(cfg)

    # Track 2: Sparse ResNet JEPA
    if name in ("cnn_ijepa", "cnn_jepa", "cnn-jepa"):
        return CNNJEPAMethod(cfg, variant="cnn_ijepa")
    if name in ("cnn_pijepa", "cnn-pijepa"):
        return CNNJEPAMethod(cfg, variant="cnn_pijepa")
    if name in ("cnn_cjepa", "cnn-cjepa"):
        return CNNJEPAMethod(cfg, variant="cnn_cjepa")
    if name in ("cnn_res_jepa", "cnn-res-jepa"):
        return CNNResJEPAMethod(cfg)

    raise ValueError(f"Unknown method '{name}'. Supported: {METHOD_NAMES}")


__all__ = [
    "BaseJEPAMethod",
    "IJEPAMethod",
    "CJEPAMethod",
    "SJEPAMethod",
    "IWMMethod",
    "DJEPAMethod",
    "ResJEPAMethod",
    "CNNJEPAMethod",
    "CNNResJEPAMethod",
    "VIT_METHODS",
    "RESNET_METHODS",
    "METHOD_NAMES",
    "build_method",
]
