#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA (Low-Rank Adaptation) module for YOLO backbone fine-tuning.

Usage:
    from ultralytics.nn.modules.lora import inject_lora, freeze_except_lora
    inject_lora(model, r=4, alpha=8)
    freeze_except_lora(model)
"""

import torch.nn as nn


class LoRAConv2d(nn.Module):
    """Wraps Conv2d with low-rank adaptation bypass."""

    def __init__(self, conv: nn.Conv2d, r: int = 4, alpha: int = 8):
        super().__init__()
        self.conv = conv
        self.lora_A = nn.Conv2d(conv.in_channels, r, 1, bias=False)
        self.lora_B = nn.Conv2d(r, conv.out_channels, 1, bias=False)
        self.scaling = alpha / r
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.conv(x) + self.lora_B(self.lora_A(x)) * self.scaling


def inject_lora(model: nn.Module, r=4, alpha=8, min_channels=16):
    """Replace Conv2d layers with LoRAConv2d in model."""
    for name, module in model.named_children():
        if isinstance(module, nn.Conv2d) and module.in_channels >= min_channels:
            setattr(model, name, LoRAConv2d(module, r, alpha))
        else:
            inject_lora(module, r, alpha, min_channels)


def freeze_except_lora(model: nn.Module):
    """Freeze all parameters except LoRA weights."""
    for name, p in model.named_parameters():
        p.requires_grad = 'lora_' in name
