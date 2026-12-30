"""
mobilenetv2.py - MobileNetV2 backbone modules for YAML-driven YOLO integration.

Wraps MobileNetV2 inverted-residual building blocks for use in YOLO model YAML
definitions. Output stage widths at P3/P4/P5 (64/128/256 channels) match the
shared YOLOv8 neck/head interface directly without auxiliary adapter layers,
isolating backbone micro-architecture (inverted residuals, ReLU6, linear
bottlenecks, no Squeeze-and-Excitation, no fused convolutions) as the controlled
architectural variable.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = (
    "InvertedResidual",
    "InvertedResidualStage",
)


class InvertedResidual(nn.Module):
    """Single MobileNetV2 inverted-residual block with linear bottleneck.

    Structure (when expand_ratio > 1):
      1x1 expand conv + BN + ReLU6
      3x3 depthwise conv (stride) + BN + ReLU6
      1x1 project conv + BN (linear bottleneck, no activation)
    When expand_ratio == 1, the expansion layer is omitted to match torchvision's
    first MobileNetV2 block. Residual skip is applied when stride == 1 and c1 == c2.
    """

    def __init__(self, c1: int, c2: int, expand_ratio: int = 6, stride: int = 1):
        super().__init__()
        assert stride in (1, 2), f"Expected stride in (1, 2), got {stride}"
        c_mid = int(round(c1 * expand_ratio))
        self.use_skip = stride == 1 and c1 == c2

        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(c1, c_mid, 1, bias=False),
                nn.BatchNorm2d(c_mid, eps=1e-5),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            nn.Conv2d(c_mid, c_mid, 3, stride=stride, padding=1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid, eps=1e-5),
            nn.ReLU6(inplace=True),
        ]
        layers += [
            nn.Conv2d(c_mid, c2, 1, bias=False),
            nn.BatchNorm2d(c2, eps=1e-5),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return x + y if self.use_skip else y


class InvertedResidualStage(nn.Module):
    """MobileNetV2 inverted-residual stage for YAML-driven YOLO backbones.

    YAML arguments: [c2, expand_ratio, stride, num_blocks]
    Instantiation: InvertedResidualStage(c1, c2, expand_ratio, stride, num_blocks)
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        expand_ratio: int = 6,
        stride: int = 1,
        num_blocks: int = 1,
    ):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            in_ch = c1 if i == 0 else c2
            s = stride if i == 0 else 1
            blocks.append(InvertedResidual(in_ch, c2, expand_ratio, s))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)
