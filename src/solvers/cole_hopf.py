"""Exact solution of viscous Burgers via the Cole-Hopf transform, used to verify the FV solver.

Problem: u_t + u u_x = nu u_xx on the real line with a 1-periodic initial condition u0
(here u0 = sin(2 pi x)), so the solution is 1-periodic too.

Cole-Hopf: u = -2 nu phi_x / phi, where phi solves the heat equation phi_t = nu phi_xx with
phi0(y) = exp(-(1 / (2 nu)) int_0^y u0). Writing phi = G * phi0 (G = heat kernel), moving the
x-derivative onto phi0 and using phi0' = -u0 phi0 / (2 nu) gives a weighted average of u0:

    u(x, t) = int u0(y) w(x, y, t) dy / int w(x, y, t) dy,
    log w   = -(x - y)^2 / (4 nu t) - (1 / (2 nu)) int_0^y u0.

For u0 = sin(2 pi x): int_0^y u0 = (1 - cos(2 pi y)) / (2 pi), so up to a constant
log w = -(x - y)^2 / (4 nu t) + z cos(2 pi y), with z = 1 / (4 pi nu).

Why not the Fourier/Bessel series? It is exact on paper, but the denominator phi becomes as small
as exp(-2 z) relative to its largest terms, which is below machine precision for nu < ~0.01:
catastrophic cancellation. Here w is evaluated as log-weights, the maximum is subtracted before
exponentiating (log-sum-exp), and the integral is done with the trapezoid rule on a fine grid.
The integrand is smooth and decays to below 1e-16 at the ends, so the trapezoid rule converges
exponentially fast.
"""

import numpy as np


def cole_hopf_sine(x, t: float, nu: float, chunk: int = 256) -> np.ndarray:
    """Exact u(x, t) for u0 = sin(2 pi x), nu > 0."""
    x = np.asarray(x, dtype=np.float64)
    if t == 0:
        return np.sin(2.0 * np.pi * x)
    z = 1.0 / (4.0 * np.pi * nu)
    sigma = np.sqrt(4.0 * nu * t)                  # heat-kernel width
    # Truncate where the Gaussian factor beats the largest possible boost exp(2 z) by e^-40.
    half_width = sigma * np.sqrt(2.0 * z + 40.0)
    # Grid spacing: resolve the narrowest feature of log w (scale ~ min(sigma, sqrt(nu))).
    dy = min(sigma, np.sqrt(nu)) / 40.0
    s = np.arange(-half_width, half_width + dy, dy)    # y = x - s

    xf = x.ravel()
    out = np.empty_like(xf)
    for i in range(0, xf.size, chunk):                 # chunk to bound memory
        y = xf[i:i + chunk, None] - s[None, :]
        logw = -s[None, :] ** 2 / (4.0 * nu * t) + z * np.cos(2.0 * np.pi * y)
        w = np.exp(logw - logw.max(axis=1, keepdims=True))
        out[i:i + chunk] = (w * np.sin(2.0 * np.pi * y)).sum(axis=1) / w.sum(axis=1)
    return out.reshape(x.shape)


def cole_hopf_sine_cell_averages(N: int, t: float, nu: float) -> np.ndarray:
    """Exact cell averages on N uniform cells (4-point Gauss-Legendre per cell).

    The FV solver evolves cell averages, not point values. Comparing against point values at
    cell centres would add an O(dx^2) mismatch that is not solver error.
    """
    g, w = np.polynomial.legendre.leggauss(4)
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    return sum(0.5 * wi * cole_hopf_sine(xc + 0.5 * gi * dx, t, nu) for gi, wi in zip(g, w))
