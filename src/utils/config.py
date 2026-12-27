from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

from src.data.datasets import get_dataset_info


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def load_config(config_path: str, base_path: str = "configs/base.yaml") -> Dict[str, Any]:
    base_cfg: Dict[str, Any] = {}
    base_file = Path(base_path)
    if base_file.exists() and Path(config_path).resolve() != base_file.resolve():
        with open(base_file, "r") as f:
            base_cfg = yaml.safe_load(f) or {}

    with open(config_path, "r") as f:
        method_cfg = yaml.safe_load(f) or {}

    cfg = deep_merge(base_cfg, method_cfg)
    return cfg


def resolve_auto_fields(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Auto-resolve dataset-dependent img_size and sensible ViT patch_size when set to 'auto'."""
    data_cfg = cfg["data"]
    info = get_dataset_info(data_cfg["dataset"])

    if data_cfg.get("img_size") in (None, "auto"):
        data_cfg["img_size"] = info["default_img_size"]
    else:
        data_cfg["img_size"] = int(data_cfg["img_size"])

    img_size = data_cfg["img_size"]
    model_cfg = cfg["model"]
    patch_size = model_cfg.get("patch_size", "auto")
    if patch_size in (None, "auto"):
        # Enforce grid_size >= 12 across all datasets so 7x7 context (49 patches)
        # stays <= 34% of the image and never collapses targets to outer image borders.
        if img_size <= 36:
            model_cfg["patch_size"] = 2      # 32px -> 16x16 (256 patches)
        elif img_size <= 72:
            model_cfg["patch_size"] = 4      # 48px -> 12x12 (144), 64px -> 16x16 (256)
        elif img_size <= 160:
            model_cfg["patch_size"] = 8      # 96px -> 12x12 (144), 128px -> 16x16 (256)
        else:
            model_cfg["patch_size"] = 16     # 224px -> 14x14 (196 patches)
    else:
        model_cfg["patch_size"] = int(patch_size)

    return cfg
