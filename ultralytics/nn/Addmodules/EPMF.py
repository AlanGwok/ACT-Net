"""Embedded Pixel-level Multimodal Fusion for registered RGB–T images."""

import torch
from torch import nn

__all__ = ("EPMF",)


class _SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.weights = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.weights(x)


class _FusionBranch(nn.Module):
    def __init__(self, channels, reduction):
        super().__init__()
        self.attention = _SqueezeExcitation(channels, reduction)
        self.spatial_weights = nn.Conv2d(channels, channels, 1)
        self.projection = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        weighted = self.attention(x)
        return self.projection(x + weighted * self.spatial_weights(weighted))


class EPMF(nn.Module):
    """Fuse three RGB channels and one thermal channel before the backbone."""

    def __init__(self, channels=4, reduction=16):
        super().__init__()
        if channels != 4:
            raise ValueError("EPMF requires three RGB channels and one thermal channel.")
        if reduction < 1:
            raise ValueError("EPMF reduction must be positive.")
        self.rgb = _FusionBranch(3, reduction)
        self.thermal = _FusionBranch(1, reduction)
        self.fused = _SqueezeExcitation(channels, reduction)

    def forward(self, x):
        """Return a four-channel fused feature map at the input resolution."""
        rgb, thermal = x.split((3, 1), dim=1)
        return self.fused(torch.cat((self.rgb(rgb), self.thermal(thermal)), dim=1))
