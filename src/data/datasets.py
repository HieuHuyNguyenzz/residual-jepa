from dataclasses import dataclass
import os
from typing import Callable, Dict, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import torchvision.datasets as tv_datasets

from src.utils.device import DeviceConfig
from src.utils.seed import seed_worker

DATASET_META: Dict[str, Dict[str, int]] = {
    "cifar10": {"num_classes": 10, "default_img_size": 48},
    "cifar100": {"num_classes": 100, "default_img_size": 48},
    "stl10": {"num_classes": 10, "default_img_size": 96},
    "imagenette": {"num_classes": 10, "default_img_size": 128},
    "imagefolder": {"num_classes": 100, "default_img_size": 224},
    "synthetic": {"num_classes": 10, "default_img_size": 48},
}


def get_dataset_info(name: str) -> Dict[str, int]:
    key = name.lower()
    if key not in DATASET_META:
        raise ValueError(f"Unsupported dataset '{name}'. Choose from: {list(DATASET_META.keys())}")
    return dict(DATASET_META[key])


class SyntheticImageDataset(Dataset):
    """Deterministic synthetic RGB dataset with class-dependent visual patterns for fast smoke testing."""

    def __init__(self, num_samples: int = 256, img_size: int = 64, num_classes: int = 10, transform=None, seed: int = 0):
        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes
        self.transform = transform
        rng = np.random.RandomState(seed)
        proto_rng = np.random.RandomState(0)
        self.labels = rng.randint(0, num_classes, size=num_samples)
        # Generate shared class-correlated color patterns across splits + per-sample noise
        self.images = []
        class_colors = proto_rng.randint(30, 225, size=(num_classes, 3))
        for lbl in self.labels:
            base = np.ones((img_size, img_size, 3), dtype=np.float32) * class_colors[lbl]
            noise = rng.normal(0, 25.0, size=(img_size, img_size, 3)).astype(np.float32)
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            self.images.append(arr)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


@dataclass
class DatasetBundle:
    pretrain_loader: DataLoader
    eval_train_loader: DataLoader
    eval_val_loader: DataLoader
    pretrain_sampler: Optional[DistributedSampler]
    num_classes: int
    img_size: int


class HFImageDataset(Dataset):
    """Lightweight wrapper around a HuggingFace image classification split."""

    def __init__(self, hf_split, image_key: str = "img", label_key: str = "label", transform=None):
        self.ds = hf_split
        self.image_key = image_key
        self.label_key = label_key
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        item = self.ds[idx]
        img = item[self.image_key].convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(item[self.label_key])


def _load_cifar_with_fallback(name: str, data_dir: str, pretrain_transform, eval_transform):
    tv_cls = tv_datasets.CIFAR10 if name == "cifar10" else tv_datasets.CIFAR100
    expected_dir = os.path.join(data_dir, "cifar-10-batches-py" if name == "cifar10" else "cifar-100-python")
    if os.path.exists(expected_dir):
        pretrain_ds = tv_cls(data_dir, train=True, download=False, transform=pretrain_transform)
        eval_train_ds = tv_cls(data_dir, train=True, download=False, transform=eval_transform)
        eval_val_ds = tv_cls(data_dir, train=False, download=False, transform=eval_transform)
        return pretrain_ds, eval_train_ds, eval_val_ds

    # Prefer HuggingFace CDN (fast & reliable) with torchvision fallback
    try:
        from datasets import load_dataset

        hf_repo = "uoft-cs/cifar10" if name == "cifar10" else "uoft-cs/cifar100"
        label_key = "label" if name == "cifar10" else "fine_label"
        cache_dir = os.path.join(data_dir, "hf_cache")
        ds_train = load_dataset(hf_repo, split="train", cache_dir=cache_dir)
        ds_test = load_dataset(hf_repo, split="test", cache_dir=cache_dir)
        pretrain_ds = HFImageDataset(ds_train, image_key="img", label_key=label_key, transform=pretrain_transform)
        eval_train_ds = HFImageDataset(ds_train, image_key="img", label_key=label_key, transform=eval_transform)
        eval_val_ds = HFImageDataset(ds_test, image_key="img", label_key=label_key, transform=eval_transform)
        return pretrain_ds, eval_train_ds, eval_val_ds
    except Exception:
        pretrain_ds = tv_cls(data_dir, train=True, download=True, transform=pretrain_transform)
        eval_train_ds = tv_cls(data_dir, train=True, download=False, transform=eval_transform)
        eval_val_ds = tv_cls(data_dir, train=False, download=False, transform=eval_transform)
        return pretrain_ds, eval_train_ds, eval_val_ds


def _instantiate_datasets(
    dataset_name: str,
    data_dir: str,
    img_size: int,
    pretrain_transform,
    eval_transform,
    synthetic_samples: int = 256,
):
    name = dataset_name.lower()
    os.makedirs(data_dir, exist_ok=True)

    if name in ("cifar10", "cifar100"):
        pretrain_ds, eval_train_ds, eval_val_ds = _load_cifar_with_fallback(
            name, data_dir, pretrain_transform, eval_transform
        )
        num_classes = 10 if name == "cifar10" else 100
    elif name == "stl10":
        pretrain_ds = tv_datasets.STL10(data_dir, split="train+unlabeled", download=True, transform=pretrain_transform)
        eval_train_ds = tv_datasets.STL10(data_dir, split="train", download=True, transform=eval_transform)
        eval_val_ds = tv_datasets.STL10(data_dir, split="test", download=True, transform=eval_transform)
        num_classes = 10
    elif name == "imagenette":
        size_variant = "160px" if img_size <= 160 else "320px"
        inet_root = os.path.join(data_dir, "imagenette")
        need_download = not os.path.exists(os.path.join(inet_root, f"imagenette2-{size_variant.replace('px', '')}"))
        pretrain_ds = tv_datasets.Imagenette(
            inet_root, split="train", size=size_variant, download=need_download, transform=pretrain_transform
        )
        eval_train_ds = tv_datasets.Imagenette(
            inet_root, split="train", size=size_variant, download=False, transform=eval_transform
        )
        eval_val_ds = tv_datasets.Imagenette(
            inet_root, split="val", size=size_variant, download=False, transform=eval_transform
        )
        num_classes = 10
    elif name == "imagefolder":
        train_root = os.path.join(data_dir, "train")
        val_root = os.path.join(data_dir, "val")
        pretrain_ds = tv_datasets.ImageFolder(train_root, transform=pretrain_transform)
        eval_train_ds = tv_datasets.ImageFolder(train_root, transform=eval_transform)
        eval_val_ds = tv_datasets.ImageFolder(val_root, transform=eval_transform)
        num_classes = len(pretrain_ds.classes)
    elif name == "synthetic":
        pretrain_ds = SyntheticImageDataset(
            num_samples=synthetic_samples, img_size=img_size, num_classes=10, transform=pretrain_transform, seed=101
        )
        eval_train_ds = SyntheticImageDataset(
            num_samples=synthetic_samples, img_size=img_size, num_classes=10, transform=eval_transform, seed=101
        )
        eval_val_ds = SyntheticImageDataset(
            num_samples=max(64, synthetic_samples // 4), img_size=img_size, num_classes=10, transform=eval_transform, seed=202
        )
        num_classes = 10
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return pretrain_ds, eval_train_ds, eval_val_ds, num_classes


def build_dataloaders(
    dataset_name: str,
    data_dir: str,
    img_size: int,
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    pretrain_transform,
    eval_transform,
    device_cfg: DeviceConfig,
    collate_fn: Optional[Callable] = None,
    seed: int = 42,
    synthetic_samples: int = 256,
) -> DatasetBundle:
    # In DDP, let rank 0 download & extract first so other ranks never read half-extracted files
    if device_cfg.distributed and dist.is_initialized():
        if device_cfg.rank == 0:
            pretrain_ds, eval_train_ds, eval_val_ds, num_classes = _instantiate_datasets(
                dataset_name=dataset_name,
                data_dir=data_dir,
                img_size=img_size,
                pretrain_transform=pretrain_transform,
                eval_transform=eval_transform,
                synthetic_samples=synthetic_samples,
            )
            dist.barrier()
        else:
            dist.barrier()
            pretrain_ds, eval_train_ds, eval_val_ds, num_classes = _instantiate_datasets(
                dataset_name=dataset_name,
                data_dir=data_dir,
                img_size=img_size,
                pretrain_transform=pretrain_transform,
                eval_transform=eval_transform,
                synthetic_samples=synthetic_samples,
            )
    else:
        pretrain_ds, eval_train_ds, eval_val_ds, num_classes = _instantiate_datasets(
            dataset_name=dataset_name,
            data_dir=data_dir,
            img_size=img_size,
            pretrain_transform=pretrain_transform,
            eval_transform=eval_transform,
            synthetic_samples=synthetic_samples,
        )

    pin_memory = device_cfg.device.type == "cuda"
    generator = torch.Generator()
    generator.manual_seed(seed)

    pretrain_sampler = None
    if device_cfg.distributed:
        pretrain_sampler = DistributedSampler(
            pretrain_ds,
            num_replicas=device_cfg.world_size,
            rank=device_cfg.rank,
            shuffle=True,
            drop_last=True,
        )

    drop_last = len(pretrain_ds) >= batch_size
    pretrain_loader = DataLoader(
        pretrain_ds,
        batch_size=batch_size,
        shuffle=(pretrain_sampler is None),
        sampler=pretrain_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
        persistent_workers=(num_workers > 0),
    )

    eval_train_loader = DataLoader(
        eval_train_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    eval_val_loader = DataLoader(
        eval_val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return DatasetBundle(
        pretrain_loader=pretrain_loader,
        eval_train_loader=eval_train_loader,
        eval_val_loader=eval_val_loader,
        pretrain_sampler=pretrain_sampler,
        num_classes=num_classes,
        img_size=img_size,
    )
