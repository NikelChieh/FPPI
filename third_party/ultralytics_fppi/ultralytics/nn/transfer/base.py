"""Base class for backbone transfer learning."""

from abc import ABC, abstractmethod
import torch.nn as nn


class BackboneTransfer(ABC):
    """Base interface for transferring weights from teacher to student backbone."""

    @abstractmethod
    def transfer(self, teacher: nn.Module, student: nn.Module) -> nn.Module:
        """
        Transfer weights from teacher backbone to student backbone.

        Args:
            teacher: Source backbone model (e.g., ImageNet pretrained)
            student: Target backbone model to initialize

        Returns:
            Student backbone with transferred weights
        """
        pass
