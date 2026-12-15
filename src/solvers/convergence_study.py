"""Grid-convergence study and solution snapshots for the FV solver.

Run from the repo root:  .venv/bin/python -m src.solvers.convergence_study
Writes results/fv_convergence.png and results/fv_snapshots.png and prints the error table.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.solvers.cole_hopf import cole_hopf_sine, cole_hopf_sine_cell_averages
from src.solvers.fv_burgers import cell_centres, solve

OUT = Path("results")
CASES = [(0.02, 0.5), (0.01 / np.pi, 1.0)]          # (nu, final time)
SCHEMES = [("rusanov", "first"), ("rusanov", "muscl"), ("godunov", "muscl")]
NS = [64, 128, 256, 512, 1024, 2048]


def study():
    fig, axes = plt.subplots(1, len(CASES), figsize=(11, 4.2), sharey=True)
    for ax, (nu, T) in zip(axes, CASES):
        print(f"\nnu = {nu:.5g}, T = {T}")
        print(f"{'scheme':18s}" + "".join(f"{N:>14d}" for N in NS))
        for k, (fl, rc) in enumerate(SCHEMES):
            errs, times = [], []
            for N in NS:
                t0 = time.perf_counter()
                u = solve(cole_hopf_sine_cell_averages(N, 0.0, nu), nu, [T], fl, rc)[0]
                times.append(time.perf_counter() - t0)
                errs.append(np.mean(np.abs(u - cole_hopf_sine_cell_averages(N, T, nu))))
            errs = np.array(errs)
            p = np.log2(errs[:-1] / errs[1:])
            print(f"{fl + '/' + rc:18s}" + "".join(f"{e:14.2e}" for e in errs))
            print(f"{'  order':18s}{'':14s}" + "".join(f"{q:14.2f}" for q in p))
            print(f"{'  time [s]':18s}" + "".join(f"{s:14.2f}" for s in times))
            ax.loglog(NS, errs, "o-", color=f"C{k}", label=f"{fl}, {rc}")
        h = np.array(NS, float)
        ax.loglog(h, 0.6 / h, "k:", lw=1, label=r"$O(N^{-1})$")
        ax.loglog(h, 30 / h**2, "k--", lw=1, label=r"$O(N^{-2})$")
        ax.set_title(rf"$\nu = {nu:.4g}$, $T = {T}$")
        ax.set_xlabel("cells $N$")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel(r"$L^1$ error of cell averages")
    axes[0].legend(fontsize=8)
    fig.suptitle("FV Burgers solver vs Cole-Hopf exact solution, $u_0 = \\sin 2\\pi x$")
    fig.tight_layout()
    fig.savefig(OUT / "fv_convergence.png", dpi=200)


def snapshots(nu=0.02, N=256, times=(0.0, 0.1, 0.2, 0.4, 1.0)):
    xf = np.linspace(0, 1, 2001)
    u = solve(cole_hopf_sine_cell_averages(N, 0.0, nu), nu, list(times))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, (t, uk) in enumerate(zip(times, u)):
        ax.plot(xf, cole_hopf_sine(xf, t, nu), color=f"C{k}", lw=1, label=f"exact, t = {t}")
        ax.plot(cell_centres(N), uk, ".", color=f"C{k}", ms=3)
    ax.set_title(rf"$\nu = {nu:.4g}$: lines exact, dots FV (Rusanov + MUSCL, N = {N})")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fv_snapshots.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    study()
    snapshots()
