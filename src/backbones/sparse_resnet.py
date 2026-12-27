"""Sparse ResNet backbone (SparK / CNN-JEPA) with exact >=12x12 grid alignment across all datasets."""

from typing import List, Tuple
import timm
import torch
import torch.nn as nn

_cur_active: torch.Tensor = None  # (B, 1, fmap_h, fmap_w)


def set_active_mask(mask: torch.Tensor) -> None:
    global _cur_active
    _cur_active = mask


def _get_active_ex_or_ii(H: int, W: int, returning_active_ex: bool = True):
    h_repeat = H // _cur_active.shape[-2]
    w_repeat = W // _cur_active.shape[-1]
    active_ex = _cur_active.repeat_interleave(h_repeat, dim=2).repeat_interleave(w_repeat, dim=3)
    return active_ex if returning_active_ex else active_ex.squeeze(1).nonzero(as_tuple=True)


def sp_conv_forward(self, x: torch.Tensor) -> torch.Tensor:
    x = super(type(self), self).forward(x)
    active = _get_active_ex_or_ii(H=x.shape[2], W=x.shape[3], returning_active_ex=True)
    return x * active.to(dtype=x.dtype)


def sp_bn_forward(self, x: torch.Tensor) -> torch.Tensor:
    ii = _get_active_ex_or_ii(H=x.shape[2], W=x.shape[3], returning_active_ex=False)
    bhwc = x.permute(0, 2, 3, 1)
    nc = bhwc[ii]
    nc = super(type(self), self).forward(nc)
    out = torch.zeros_like(bhwc)
    out[ii] = nc.to(dtype=bhwc.dtype)
    return out.permute(0, 3, 1, 2)


class SparseConv2d(nn.Conv2d):
    forward = sp_conv_forward


class SparseMaxPooling(nn.MaxPool2d):
    forward = sp_conv_forward


class SparseAvgPooling(nn.AvgPool2d):
    forward = sp_conv_forward


class SparseBatchNorm2d(nn.BatchNorm1d):
    forward = sp_bn_forward


class SparseSyncBatchNorm2d(nn.SyncBatchNorm):
    forward = sp_bn_forward


def dense_model_to_sparse(m: nn.Module, sbn: bool = False) -> nn.Module:
    oup = m
    if isinstance(m, nn.Conv2d):
        bias = m.bias is not None
        oup = SparseConv2d(
            m.in_channels,
            m.out_channels,
            kernel_size=m.kernel_size,
            stride=m.stride,
            padding=m.padding,
            dilation=m.dilation,
            groups=m.groups,
            bias=bias,
            padding_mode=m.padding_mode,
        )
        oup.weight.data.copy_(m.weight.data)
        if bias:
            oup.bias.data.copy_(m.bias.data)
    elif isinstance(m, nn.MaxPool2d):
        oup = SparseMaxPooling(
            m.kernel_size,
            stride=m.stride,
            padding=m.padding,
            dilation=m.dilation,
            return_indices=m.return_indices,
            ceil_mode=m.ceil_mode,
        )
    elif isinstance(m, nn.AvgPool2d):
        oup = SparseAvgPooling(
            m.kernel_size,
            m.stride,
            m.padding,
            ceil_mode=m.ceil_mode,
            count_include_pad=m.count_include_pad,
            divisor_override=m.divisor_override,
        )
    elif isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
        cls = SparseSyncBatchNorm2d if sbn else SparseBatchNorm2d
        oup = cls(
            m.weight.shape[0],
            eps=m.eps,
            momentum=m.momentum,
            affine=m.affine,
            track_running_stats=m.track_running_stats,
        )
        oup.weight.data.copy_(m.weight.data)
        oup.bias.data.copy_(m.bias.data)
        oup.running_mean.data.copy_(m.running_mean.data)
        oup.running_var.data.copy_(m.running_var.data)
        oup.num_batches_tracked.data.copy_(m.num_batches_tracked.data)

    for name, child in m.named_children():
        oup.add_module(name, dense_model_to_sparse(child, sbn=sbn))
    return oup


RESNET_STAGE_CHANNELS = {
    "resnet18": [64, 128, 256, 512],
    "resnet34": [64, 128, 256, 512],
    "resnet50": [256, 512, 1024, 2048],
}


class ResNetEncoder(nn.Module):
    """
    Wraps a timm ResNet (resnet18/34/50) with resolution-adaptive output stride so that:
      - 48px  (CIFAR-10/100)  -> downsample=4  -> 12x12 feature grid
      - 96px  (STL-10)        -> downsample=8  -> 12x12 feature grid
      - 128px (ImageNette)    -> downsample=8  -> 16x16 feature grid
      - 224px (ImageNet/224)  -> downsample=16 -> 14x14 feature grid
    Exposes both full forward(x) and stage-by-stage stem + [layer1..layer4] for CNN-Res-JEPA.
    """

    def __init__(self, name: str = "resnet18", img_size: int = 48, drop_path_rate: float = 0.0):
        super().__init__()
        key = name.lower()
        if key not in RESNET_STAGE_CHANNELS:
            raise ValueError(f"Unsupported ResNet '{name}'. Supported: {list(RESNET_STAGE_CHANNELS.keys())}")

        self.arch_name = key
        self.stage_channels: List[int] = list(RESNET_STAGE_CHANNELS[key])
        self.num_features = self.stage_channels[-1]

        # Choose output_stride & stem so final grid is always >= 12x12 and divides every intermediate stage cleanly
        if img_size <= 64:
            # 3x3 stride=1 stem + no maxpool + dilated layer4 (stride=1) => total downsample = 4
            # 48px -> 12x12, 64px -> 16x16, 32px -> 8x8
            net = timm.create_model(key, pretrained=False, num_classes=0, global_pool="", output_stride=16, drop_path_rate=drop_path_rate)
            net.conv1 = nn.Conv2d(3, net.conv1.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
            self.downsample_ratio = 4
        elif img_size <= 160:
            # 3x3 stride=1 stem + no maxpool + standard layers (strides 1,2,2,2) => total downsample = 8
            # 96px -> 12x12, 128px -> 16x16
            net = timm.create_model(key, pretrained=False, num_classes=0, global_pool="", output_stride=32, drop_path_rate=drop_path_rate)
            net.conv1 = nn.Conv2d(3, net.conv1.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
            self.downsample_ratio = 8
        else:
            # Standard ImageNet stem (stride 4) + dilated layer4 (output_stride=16) => total downsample = 16
            # 224px -> 14x14
            net = timm.create_model(key, pretrained=False, num_classes=0, global_pool="", output_stride=16, drop_path_rate=drop_path_rate)
            self.downsample_ratio = 16

        if img_size % self.downsample_ratio != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by ResNet downsample_ratio ({self.downsample_ratio})."
            )

        self.conv1 = net.conv1
        self.bn1 = net.bn1
        self.act1 = net.act1
        self.maxpool = net.maxpool
        self.stem_channels = int(self.conv1.out_channels)

        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

    def forward_stem(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool(self.act1(self.bn1(self.conv1(x))))

    def get_stages(self) -> List[nn.Module]:
        return [self.layer1, self.layer2, self.layer3, self.layer4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x  # (B, C_4, H_f, W_f)


def build_resnet_backbone(
    name: str = "resnet18",
    img_size: int = 48,
    drop_path_rate: float = 0.0,
) -> Tuple[ResNetEncoder, int, int]:
    model = ResNetEncoder(name=name, img_size=img_size, drop_path_rate=drop_path_rate)
    return model, model.num_features, model.downsample_ratio
