"""
efficientnetv2.py - EfficientNetV2-S backbone modules for YAML-driven YOLO integration.

Parameter ordering matches torchvision.models.efficientnet_v2_s for direct
layer-by-layer state copying in pretrained initialization controls.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = (
    "SqueezeExcite",
    "FusedMBConvBlock",
    "MBConvBlock",
    "FusedMBConvStage",
    "MBConvStage",
)


class SqueezeExcite(nn.Module):
    """Channel attention via global average pooling and two 1x1 convolutions."""

    def __init__(self, c1: int, c_se: int):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(c1, c_se, 1, bias=True)
        self.act1 = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(c_se, c1, 1, bias=True)
        self.act2 = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avgpool(x)
        scale = self.fc1(scale)
        scale = self.act1(scale)
        scale = self.fc2(scale)
        scale = self.act2(scale)
        return x * scale


class FusedMBConvBlock(nn.Module):
    """Single Fused-MBConv block for early EfficientNetV2 stages."""

    def __init__(self, c1: int, c2: int, expand_ratio: int = 4, stride: int = 1):
        super().__init__()
        c_mid = int(c1 * expand_ratio)
        self.use_skip = stride == 1 and c1 == c2

        if c_mid != c1:
            self.fused = nn.Sequential(
                nn.Conv2d(c1, c_mid, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(c_mid, eps=1e-5),
                nn.SiLU(inplace=True),
            )
        else:
            self.fused = None

        self.project = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, bias=False),
            nn.BatchNorm2d(c2, eps=1e-5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fused(x) if self.fused is not None else x
        y = self.project(y)
        return x + y if self.use_skip else y


class MBConvBlock(nn.Module):
    """Single MBConv block with Squeeze-and-Excitation for later EfficientNetV2 stages."""

    def __init__(
        self,
        c1: int,
        c2: int,
        expand_ratio: int = 4,
        stride: int = 1,
        se_ratio: float = 0.25,
    ):
        super().__init__()
        c_mid = int(c1 * expand_ratio)
        c_se = max(1, int(c1 * se_ratio))
        self.use_skip = stride == 1 and c1 == c2

        self.expand_conv = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, bias=False),
            nn.BatchNorm2d(c_mid, eps=1e-5),
            nn.SiLU(inplace=True),
        )

        self.dw_conv = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, stride=stride, padding=1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid, eps=1e-5),
            nn.SiLU(inplace=True),
        )

        self.se = SqueezeExcite(c_mid, c_se)

        self.project_conv = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, bias=False),
            nn.BatchNorm2d(c2, eps=1e-5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.expand_conv(x)
        y = self.dw_conv(y)
        y = self.se(y)
        y = self.project_conv(y)
        return x + y if self.use_skip else y


class FusedMBConvStage(nn.Module):
    """EfficientNetV2 Fused-MBConv stage for YAML-driven YOLO backbones."""

    def __init__(
        self,
        c1: int,
        c2: int,
        expand_ratio: int = 4,
        stride: int = 1,
        num_blocks: int = 4,
    ):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            in_ch = c1 if i == 0 else c2
            s = stride if i == 0 else 1
            blocks.append(FusedMBConvBlock(in_ch, c2, expand_ratio, s))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class MBConvStage(nn.Module):
    """EfficientNetV2 MBConv-SE stage for YAML-driven YOLO backbones."""

    def __init__(
        self,
        c1: int,
        c2: int,
        expand_ratio: int = 4,
        stride: int = 2,
        num_blocks: int = 6,
        se_ratio: float = 0.25,
    ):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            in_ch = c1 if i == 0 else c2
            s = stride if i == 0 else 1
            blocks.append(MBConvBlock(in_ch, c2, expand_ratio, s, se_ratio))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)
