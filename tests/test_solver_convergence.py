"""Verification of the FV Burgers solver against the Cole-Hopf exact solution.

Run with:  .venv/bin/python -m pytest -q
"""

import numpy as np
import pytest

from src.solvers.cole_hopf import cole_hopf_sine, cole_hopf_sine_cell_averages
from src.solvers.fv_burgers import solve

NU, T = 0.02, 0.5          # smooth regime: the asymptotic order shows already at N = 64..512
NS = [64, 128, 256, 512]


def observed_orders(flux_name, recon, nu=NU, t=T, Ns=NS):
    errs = []
    for N in Ns:
        u = solve(cole_hopf_sine_cell_averages(N, 0.0, nu), nu, [t], flux_name, recon)[0]
        errs.append(np.mean(np.abs(u - cole_hopf_sine_cell_averages(N, t, nu))))   # L1 error
    errs = np.array(errs)
    return errs, np.log2(errs[:-1] / errs[1:])


@pytest.mark.parametrize("flux_name", ["rusanov", "godunov"])
def test_first_order(flux_name):
    _, p = observed_orders(flux_name, "first")
    assert abs(p[-1] - 1.0) < 0.1


@pytest.mark.parametrize("flux_name", ["rusanov", "godunov"])
def test_muscl_second_order(flux_name):
    errs, p = observed_orders(flux_name, "muscl")
    assert p[-1] > 1.9
    assert errs[-1] < 5e-5


def test_conservation():
    """Flux differencing on a periodic grid telescopes: the mean of u is conserved to round-off."""
    N, nu = 256, 0.01 / np.pi
    u0 = cole_hopf_sine_cell_averages(N, 0.0, nu) + 0.3     # non-zero mean
    u = solve(u0, nu, [0.25, 1.0])
    assert np.abs(u.mean(axis=-1) - u0.mean()).max() < 1e-13


def test_batched_matches_single():
    N, nu = 128, 0.01
    rng = np.random.default_rng(0)
    u0 = np.stack([np.sin(2 * np.pi * (np.arange(N) + 0.5) / N + rng.uniform(0, 6)) for _ in range(3)])
    batch = solve(u0, nu, [0.3])[0]
    for b in range(3):
        # dt comes from the batch-wide max|u|; every row has amplitude 1, so the dt is identical
        single = solve(u0[b], nu, [0.3])[0]
        assert np.allclose(batch[b], single, atol=1e-14)


def test_exact_solution_initial_condition_and_residual():
    x = np.linspace(0.02, 0.98, 49)
    nu, t, h = 0.01 / np.pi, 0.5, 1e-5
    assert np.allclose(cole_hopf_sine(x, 0.0, nu), np.sin(2 * np.pi * x))
    u = cole_hopf_sine(x, t, nu)
    ut = (cole_hopf_sine(x, t + h, nu) - cole_hopf_sine(x, t - h, nu)) / (2 * h)
    ux = (cole_hopf_sine(x + h, t, nu) - cole_hopf_sine(x - h, t, nu)) / (2 * h)
    uxx = (cole_hopf_sine(x + h, t, nu) - 2 * u + cole_hopf_sine(x - h, t, nu)) / h**2
    assert np.abs(ut + u * ux - nu * uxx).max() < 1e-4     # limited by the finite differences
