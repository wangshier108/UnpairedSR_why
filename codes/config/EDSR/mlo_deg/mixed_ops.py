import torch
import torch.nn as nn
import torch.nn.functional as F


class MixedOp1D(nn.Module):
    """Differentiable discrete selection via softmax convex combination."""

    def __init__(self, num_choices: int):
        super().__init__()
        self.num_choices = num_choices
        self.alpha = nn.Parameter(torch.zeros(num_choices))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """
        values: shape [num_choices] or [num_choices, ...]
        Returns softmax(alpha) weighted convex combination.
        """
        weights = F.softmax(self.alpha, dim=0)
        return torch.tensordot(weights, values, dims=1)


class MixedOpChannelWise(nn.Module):
    """Channel-wise differentiable choice, used for noise scales (sigma/mu)."""

    def __init__(self, num_channels: int, num_choices: int):
        super().__init__()
        self.num_channels = num_channels
        self.num_choices = num_choices
        self.alpha = nn.Parameter(torch.zeros(num_channels, num_choices))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """
        values: shape [C, K]
        Returns shape [C] convex combination.
        """
        assert values.shape == (self.num_channels, self.num_choices)
        weights = F.softmax(self.alpha, dim=-1)
        out = (weights * values).sum(dim=-1)
        return out
