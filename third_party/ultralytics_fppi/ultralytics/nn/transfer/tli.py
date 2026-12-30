"""TLI (Transfer Learning by Injection) implementation."""

import torch.nn as nn

from .base import BackboneTransfer

# Try to import TLI functions
try:
    from toolkit.tli import apply_tli
    TLI_AVAILABLE = True
except ImportError as e:
    TLI_AVAILABLE = False
    TLI_ERROR = str(e)


class TLITransfer(BackboneTransfer):
    """Transfer weights using TLI graph matching."""

    def __init__(self, injection_mode="centercrop", lambda_combo=0.75):
        """
        Args:
            injection_mode: 'centercrop', 'resize', or 'combo'
            lambda_combo: Weight for combo injection (default 0.75)
        """
        if not TLI_AVAILABLE:
            raise ImportError(f"TLI not available: {TLI_ERROR}")

        self.injection_mode = injection_mode
        self.lambda_combo = lambda_combo

    def transfer(self, teacher: nn.Module, student: nn.Module) -> nn.Module:
        """Transfer using TLI graph matching."""
        # Enable gradients temporarily
        teacher.train()
        for param in teacher.parameters():
            param.requires_grad = True

        # Apply TLI transfer
        apply_tli(student, teacher=teacher)

        # Restore teacher state
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False

        return student
