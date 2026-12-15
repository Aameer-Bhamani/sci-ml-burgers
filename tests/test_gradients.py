"""Checks for burgers_residual (float64, CPU).

1. On a function with a known derivative, the residual must match the analytic formula.
2. The parameter gradient of mean(r^2) must match a finite-difference estimate. This catches a
   residual whose derivatives were computed without the graph needed to differentiate them again
   (the create_graph vs retain_graph mistake from Lesson 1): that version can run without error
   and still give wrong parameter gradients.
"""

import math

import pytest
import torch

from src.models.mlp import PeriodicMLP
from src.models.pinn import burgers_residual

torch.set_default_dtype(torch.float64)
NU = 0.05


def points(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g).requires_grad_(True)
    t = torch.rand(n, 1, generator=g).requires_grad_(True)
    return x, t


def test_residual_shape():
    x, t = points()
    r = burgers_residual(PeriodicMLP(8, 2), x, t, NU)
    assert r.shape == (64, 1)


def test_residual_matches_analytic():
    """u = e^{-t} sin(2 pi x) + 0.3:  u_t = -(u - 0.3),  u_x = 2 pi e^{-t} cos(2 pi x),  u_xx = -(2 pi)^2 (u - 0.3)."""
    k = 2 * math.pi
    model = lambda x, t: torch.exp(-t) * torch.sin(k * x) + 0.3
    x, t = points()
    r = burgers_residual(model, x, t, NU)
    with torch.no_grad():
        s = torch.exp(-t) * torch.sin(k * x)
        u, ux = s + 0.3, k * torch.exp(-t) * torch.cos(k * x)
        expected = -s + u * ux + NU * k**2 * s
    assert torch.allclose(r, expected, atol=1e-12)


def test_parameter_gradients_match_finite_differences():
    torch.manual_seed(0)
    model = PeriodicMLP(8, 2)
    x, t = points(32)
    loss_fn = lambda: (burgers_residual(model, x, t, NU) ** 2).mean()

    model.zero_grad()
    loss_fn().backward()
    params = list(model.parameters())
    assert all(p.grad is not None for p in params), "some parameters received no gradient"

    h = 1e-6
    for p in params:
        for idx in [0, p.numel() // 2, p.numel() - 1]:
            flat = p.data.view(-1)
            old = flat[idx].item()
            flat[idx] = old + h
            lp = loss_fn().item()
            flat[idx] = old - h
            lm = loss_fn().item()
            flat[idx] = old
            fd = (lp - lm) / (2 * h)
            ad = p.grad.view(-1)[idx].item()
            assert ad == pytest.approx(fd, rel=1e-5, abs=1e-8), f"param {tuple(p.shape)}[{idx}]: autograd {ad:.6e} vs FD {fd:.6e}"
