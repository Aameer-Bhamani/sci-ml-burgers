"""Conservative finite-volume solver for viscous Burgers on a periodic domain.

    u_t + (u^2 / 2)_x = nu u_xx,   x in [0, 1) periodic.

Unknowns are cell averages u_i on N uniform cells, centres x_i = (i + 1/2) dx.
Semi-discrete form (method of lines):

    du_i/dt = -(F_{i+1/2} - F_{i-1/2}) / dx + nu (u_{i+1} - 2 u_i + u_{i-1}) / dx^2

* Convective flux F_{i+1/2} = numerical flux (Rusanov or exact Godunov) applied to the left
  and right states at the interface. The states are either the neighbouring cell averages
  (first order) or MUSCL reconstructions with a minmod limiter (second order away from extrema).
* Diffusion: second-order central difference.
* Time: SSP-RK3 (Shu-Osher), a convex combination of forward-Euler steps, so it keeps the
  TVD / max-principle properties of the forward-Euler scheme under the same CFL limit.

Everything works on arrays of shape (..., N), so a whole batch of initial conditions is
advanced at once (used for dataset generation).
"""

import numpy as np


def flux(u):
    return 0.5 * u * u


def rusanov_flux(uL, uR):
    """Local Lax-Friedrichs: central flux plus dissipation scaled by the local max wave speed |f'(u)| = |u|."""
    a = np.maximum(np.abs(uL), np.abs(uR))
    return 0.5 * (flux(uL) + flux(uR)) - 0.5 * a * (uR - uL)


def godunov_flux(uL, uR):
    """Exact Riemann-solver flux for convex f(u) = u^2 / 2.

    uL <= uR (rarefaction): minimum of f on [uL, uR], which is 0 if the interval contains 0 (sonic point).
    uL >  uR (shock):       maximum of f(uL), f(uR).
    """
    fL, fR = flux(uL), flux(uR)
    rare = np.where((uL < 0.0) & (uR > 0.0), 0.0, np.minimum(fL, fR))
    shock = np.maximum(fL, fR)
    return np.where(uL <= uR, rare, shock)


FLUXES = {"rusanov": rusanov_flux, "godunov": godunov_flux}


def minmod(a, b):
    return np.where(a * b > 0.0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def interface_states(u, recon):
    """Left and right states at interfaces i+1/2, i = 0..N-1 (interface i+1/2 sits between cells i and i+1)."""
    up = np.roll(u, -1, axis=-1)            # u_{i+1}
    if recon == "first":
        return u, up
    if recon == "muscl":
        um = np.roll(u, 1, axis=-1)          # u_{i-1}
        slope = minmod(u - um, up - u)       # limited slope times dx, in cell i
        slope_p = np.roll(slope, -1, axis=-1)
        return u + 0.5 * slope, up - 0.5 * slope_p
    raise ValueError(f"unknown reconstruction {recon!r}")


def rhs(u, nu, dx, flux_name="rusanov", recon="muscl"):
    uL, uR = interface_states(u, recon)
    F = FLUXES[flux_name](uL, uR)                      # F_{i+1/2}
    conv = -(F - np.roll(F, 1, axis=-1)) / dx           # -(F_{i+1/2} - F_{i-1/2}) / dx
    diff = nu * (np.roll(u, -1, axis=-1) - 2.0 * u + np.roll(u, 1, axis=-1)) / dx**2
    return conv + diff


def ssp_rk3_step(u, dt, f):
    u1 = u + dt * f(u)
    u2 = 0.75 * u + 0.25 * (u1 + dt * f(u1))
    return u / 3.0 + 2.0 / 3.0 * (u2 + dt * f(u2))


def stable_dt(umax, nu, dx, cfl=0.4, diff_number=0.4):
    """Largest dt satisfying both limits.

    Advection: dt <= cfl * dx / max|u|.  (max|u| cannot grow: Burgers obeys a maximum principle.)
    Diffusion: dt <= diff_number * dx^2 / nu.  SSP-RK3 is stable on the negative real axis up to
    about 2.51 and the central Laplacian has eigenvalues down to -4 nu / dx^2, giving a limit near 0.63;
    0.4 leaves a margin.
    """
    dts = [diff_number * dx**2 / nu if nu > 0 else np.inf]
    if umax > 0:
        dts.append(cfl * dx / umax)
    return min(dts)


def solve(u0, nu, t_save, flux_name="rusanov", recon="muscl", cfl=0.4, diff_number=0.4):
    """Advance cell averages u0 (shape (..., N)) and return snapshots at the times in t_save.

    Returns an array of shape (len(t_save), ..., N). The step size is fixed from the initial
    max|u| and shrunk slightly so each save time is hit exactly.
    """
    u = np.array(u0, dtype=np.float64)
    N = u.shape[-1]
    dx = 1.0 / N
    dt_max = stable_dt(np.abs(u).max(), nu, dx, cfl, diff_number)
    f = lambda v: rhs(v, nu, dx, flux_name, recon)

    out, t = [], 0.0
    for t_target in t_save:
        span = t_target - t
        if span < 0:
            raise ValueError("t_save must be increasing")
        n = int(np.ceil(span / dt_max - 1e-12))
        for _ in range(n):
            u = ssp_rk3_step(u, span / n, f)
        t = t_target
        out.append(u.copy())
    return np.stack(out)


def cell_centres(N):
    return (np.arange(N) + 0.5) / N
