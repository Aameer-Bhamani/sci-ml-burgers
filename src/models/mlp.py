"""Fully connected tanh network used as the PINN backbone.

Input (x, t) is first mapped to features (cos 2 pi x, sin 2 pi x, 2t - 1):
* The cos/sin pair makes u exactly 1-periodic in x, so the periodic boundary condition holds by
  construction and needs no loss term ("hard" BC). This is the PINN analogue of a periodic grid.
* 2t - 1 maps t in [0, 1] to [-1, 1], where tanh is not saturated.

tanh, not ReLU: the PDE residual needs u_xx, and a ReLU network is piecewise linear, so its
second derivative is zero almost everywhere. A PINN is a strong-form collocation method, so the
network must be at least C^2.

Xavier (Glorot) initialisation keeps activation variance roughly constant through tanh layers.
"""

import math

import torch
from torch import nn


class PeriodicMLP(nn.Module):
    def __init__(self, width: int = 32, depth: int = 6):
        """depth = number of hidden layers."""
        super().__init__()
        layers, d_in = [], 3
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x, t: shape (N, 1). Returns u, shape (N, 1)."""
        feats = torch.cat([torch.cos(2 * math.pi * x), torch.sin(2 * math.pi * x), 2 * t - 1], dim=1)
        return self.net(feats)
