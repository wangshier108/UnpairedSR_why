from .degradation import DegradationGenerator, PatchDiscriminator
from .mixed_ops import MixedOp1D, MixedOpChannelWise


def arch_parameters(module):
    """Collect architecture parameters (alphas) from MixedOp modules."""
    params = []
    for m in module.modules():
        if isinstance(m, (MixedOp1D, MixedOpChannelWise)):
            for p in m.parameters():
                if p.requires_grad:
                    params.append(p)
    return params


def weight_parameters(module):
    """Collect regular weights, excluding MixedOp alphas."""
    alpha_set = set()
    for m in module.modules():
        if isinstance(m, (MixedOp1D, MixedOpChannelWise)):
            for p in m.parameters():
                alpha_set.add(p)
    params = []
    for p in module.parameters():
        if p not in alpha_set and p.requires_grad:
            params.append(p)
    return params

__all__ = [
    'DegradationGenerator', 'PatchDiscriminator', 'MixedOp1D', 'MixedOpChannelWise',
    'arch_parameters', 'weight_parameters'
]
