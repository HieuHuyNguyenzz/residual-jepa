from typing import Tuple
from torchvision import transforms

DATASET_NORM = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "stl10": ((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713)),
    "imagenette": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "imagefolder": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "synthetic": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def get_normalization(dataset_name: str) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    return DATASET_NORM.get(dataset_name.lower(), DATASET_NORM["imagenette"])


def build_jepa_train_transform(
    img_size: int,
    dataset_name: str,
    crop_scale: Tuple[float, float] = (0.3, 1.0),
    horizontal_flip: bool = True,
    color_jitter: float = 0.0,
) -> transforms.Compose:
    """Shared single-view minimal augmentation for all Masked ViT JEPA methods."""
    mean, std = get_normalization(dataset_name)
    ops = [transforms.RandomResizedCrop(img_size, scale=tuple(crop_scale))]
    if horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if color_jitter and color_jitter > 0:
        ops.append(
            transforms.RandomApply(
                [transforms.ColorJitter(color_jitter, color_jitter, color_jitter, min(0.2, color_jitter * 0.25))],
                p=0.8,
            )
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


def build_eval_transform(img_size: int, dataset_name: str) -> transforms.Compose:
    """Shared deterministic transform for Online Probe, k-NN, and Linear Probing."""
    mean, std = get_normalization(dataset_name)
    return transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
