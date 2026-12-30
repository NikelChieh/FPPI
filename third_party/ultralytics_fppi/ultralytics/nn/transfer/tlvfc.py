"""TLVFC (Transfer Learning via Feature mapping and exchange) implementation."""

import torch.nn as nn

from .base import BackboneTransfer

# Try to import TLVFC
try:
    from toolkit.tlvfc import TLVFC
    TLVFC_AVAILABLE = True
except ImportError as e:
    TLVFC_AVAILABLE = False
    TLVFC_ERROR = str(e)


class TLVFCTransfer(BackboneTransfer):
    """Transfer weights using TLVFC sequential matching."""

    def __init__(self):
        if not TLVFC_AVAILABLE:
            raise ImportError(f"TLVFC not available: {TLVFC_ERROR}")
        # Initialize with default parameters
        self.tlvfc = TLVFC(
            standardization='blocks',
            matching='dp',
            transfer='clip',
            score='ShapeScore'
        )
        # Set score for matching
        self.tlvfc.matching.set_score(self.tlvfc.score)

    def transfer(self, teacher: nn.Module, student: nn.Module) -> nn.Module:
        """Transfer using TLVFC sequential matching."""
        import torch
        import torch.nn as nn

        # Patch compute_mean_std to handle layers without weight/bias
        original_compute = self.tlvfc.__class__.compute_mean_std

        @staticmethod
        def patched_compute(modules, len_target_module):
            # Filter only nn.Linear layers
            valid_modules = [m for m in modules if isinstance(m, nn.Linear)]
            if not valid_modules:
                return {"mean": 0.0, "std": 0.01}

            fc_mean = torch.zeros(len(valid_modules))
            fc_std = torch.zeros(len(valid_modules))
            with torch.no_grad():
                for index, m in enumerate(valid_modules):
                    fc_mean[index] = m.weight.mean()
                    fc_std[index] = m.weight.std()

            return {
                "mean": fc_mean.mean() / max(len_target_module, 1),
                "std": fc_std.mean() / max(len_target_module, 1)
            }

        # Patch FC initialization to check bias
        from toolkit.tlvfc import group_filter
        original_run = self.tlvfc.run

        def patched_run(from_module, to_module, *args, **kwargs):
            context = {'from_module': from_module, 'to_module': to_module}

            # Transfer conv layers
            conv_from = self.tlvfc.standardization(from_module, group_filter['conv'])
            conv_to = self.tlvfc.standardization(to_module, group_filter['conv'])
            matched = self.tlvfc.matching(conv_from, conv_to, context=context)
            self.tlvfc.transfer(matched, context=context)

            # Transfer FC layers with bias check
            fc_from = self.tlvfc.standardization(from_module, group_filter['fc'])
            fc_to = self.tlvfc.standardization(to_module, group_filter['fc'])
            fc_to_linear = [m for m in fc_to if isinstance(m, nn.Linear)]

            if fc_to_linear:
                outputs = patched_compute(fc_from, len(fc_to_linear))
                for m in fc_to_linear:
                    nn.init.normal_(m.weight, outputs['mean'], outputs['std'])
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

        self.tlvfc.run = patched_run
        self.tlvfc.run(teacher, student)
        self.tlvfc.run = original_run

        return student
