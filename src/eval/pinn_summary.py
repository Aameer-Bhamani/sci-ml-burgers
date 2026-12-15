"""Summary of the PINN study across viscosities: accuracy, cost at equal accuracy, loss curves, sharpness.

Run from the repo root after training, e.g.
    .venv/bin/python -m src.eval.pinn_summary --tags nu1.00e-01_w32d6_s0 nu3.18e-03_w32d6_s0 nu3.18e-04_w32d6_s0

Cost at equal accuracy: for each run, the FV solver (Rusanov + MUSCL) is run on N = 64, 128, ... cells until
its relative L2 error, measured at t = 0, 0.1, ..., 1 against the exact solution, is no larger than the PINN's
on the same times. The FV wall-clock time at that N is compared with the PINN's training time. Both errors are
relative L2 over space and time; the PINN is compared with exact point values on 256 cell centres, the FV
solution with exact cell averages on its own grid.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.eval.metrics import relative_l2
from src.models.mlp import PeriodicMLP
from src.solvers.cole_hopf import cole_hopf_sine, cole_hopf_sine_cell_averages
from src.solvers.fv_burgers import cell_centres, solve

ROOT = Path("results/pinn")
TIMES = np.linspace(0.0, 1.0, 11)


def load_run(tag):
    d = ROOT / tag
    m = json.loads((d / "metrics.json").read_text())
    a = m["args"]
    dtype = getattr(torch, a["dtype"])
    model = PeriodicMLP(a["width"], a["depth"]).to(dtype=dtype)
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    model.eval()
    hist = np.load(d / "history.npz")
    return m, model, hist, dtype


@torch.no_grad()
def pinn_on_grid(model, x, t, dtype):
    X, T = np.meshgrid(x, t)
    out = model(torch.tensor(X.reshape(-1, 1), dtype=dtype), torch.tensor(T.reshape(-1, 1), dtype=dtype))
    return out.numpy().reshape(X.shape)


def fv_error(nu, N):
    """(relative L2 error at TIMES against exact cell averages, wall-clock seconds) for FV on N cells."""
    u0 = cole_hopf_sine_cell_averages(N, 0.0, nu)
    t0 = time.perf_counter()
    u = solve(u0, nu, list(TIMES[1:]))
    secs = time.perf_counter() - t0
    u = np.concatenate([u0[None], u])
    ref = np.stack([cole_hopf_sine_cell_averages(N, tk, nu) for tk in TIMES])
    return relative_l2(u, ref), secs


def fv_at_equal_accuracy(nu, target, n_max=8192):
    """Smallest N (power of 2) whose FV error is <= target. Returns list of (N, error, seconds)."""
    rows, N = [], 64
    while N <= n_max:
        err, secs = fv_error(nu, N)
        rows.append((N, err, secs))
        print(f"    FV N={N:5d}: rel. L2 {err:.2e}, {secs:.2f} s")
        if err <= target:
            break
        N *= 2
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--name", default="summary", help="output file prefix in results/pinn/")
    args = p.parse_args()

    runs = []
    for tag in args.tags:
        m, model, hist, dtype = load_run(tag)
        nu = m["args"]["nu"]
        x = cell_centres(256)
        exact = np.stack([cole_hopf_sine(x, tk, nu) for tk in TIMES])
        pinn = pinn_on_grid(model, x, TIMES, dtype)
        err = relative_l2(pinn, exact)
        train_s = m["timing_s"]["adam_s"] + m["timing_s"]["lbfgs_s"]
        print(f"{tag}: nu = {nu:.4g}, PINN rel. L2 (11 times) {err:.2e}, training {train_s:.1f} s")
        fv = fv_at_equal_accuracy(nu, err)
        searched = {n: e for (n, e, _) in fv}
        fv_ref = {N: searched[N] if N in searched else fv_error(nu, N)[0] for N in (256, 1024)}
        runs.append(dict(tag=tag, nu=nu, m=m, hist=hist, x=x, exact=exact, pinn=pinn, err=err,
                         train_s=train_s, fv=fv, fv_ref=fv_ref, matched=fv[-1][1] <= err))
    runs.sort(key=lambda r: -r["nu"])

    # ---------------- table
    print("\n| nu | PINN rel. L2 | PINN training [s] | FV N at equal accuracy | FV error | FV time [s] | time ratio |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        N, e, s = r["fv"][-1]
        tag = "" if r["matched"] else f" (not reached by N={N})"
        print(f"| {r['nu']:.4g} | {r['err']:.2e} | {r['train_s']:.0f} | {N}{tag} | {e:.2e} | {s:.2f} | {r['train_s'] / s:.0f}x |")

    # ---------------- figure 1: accuracy and cost
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    nus = [r["nu"] for r in runs]
    ax[0].loglog(nus, [r["err"] for r in runs], "o-", label="PINN")
    for N in (256, 1024):
        ax[0].loglog(nus, [r["fv_ref"][N] for r in runs], "s--", label=f"FV, N = {N}")
    ax[0].set_xlabel(r"$\nu$")
    ax[0].set_ylabel("relative $L^2$ error (t = 0, 0.1, ..., 1)")
    ax[0].set_title("Accuracy")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend()
    xs = np.arange(len(runs))
    ax[1].bar(xs - 0.2, [r["train_s"] for r in runs], 0.4, label="PINN training")
    ax[1].bar(xs + 0.2, [r["fv"][-1][2] for r in runs], 0.4, label="FV at equal accuracy")
    ax[1].set_yscale("log")
    ax[1].set_xticks(xs, [rf"$\nu$ = {r['nu']:.3g}" + ("" if r["matched"] else "\n(FV N capped)") for r in runs])
    ax[1].set_ylabel("wall-clock [s], Apple M1 CPU")
    ax[1].set_title("Cost at equal accuracy")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(ROOT / f"{args.name}_accuracy_cost.png", dpi=200)

    # ---------------- figure 2: solutions at t = 0.5 and 1
    fig, axes = plt.subplots(1, len(runs), figsize=(4.4 * len(runs), 3.6), sharey=True)
    for ax_, r in zip(np.atleast_1d(axes), runs):
        for k, tk in enumerate((0.5, 1.0)):
            j = int(np.argmin(np.abs(TIMES - tk)))
            ax_.plot(r["x"], r["exact"][j], color=f"C{k}", lw=1.2, label=f"exact, t = {tk}")
            ax_.plot(r["x"], r["pinn"][j], "--", color=f"C{k}", lw=1.2, label=f"PINN, t = {tk}")
        ax_.set_title(rf"$\nu$ = {r['nu']:.3g}: rel. $L^2$ {r['err']:.1e}")
        ax_.set_xlabel("x")
        ax_.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("u")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / f"{args.name}_solutions.png", dpi=200)

    # ---------------- figure 3: loss histories
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, r in enumerate(runs):
        ax.semilogy(r["hist"]["total"], color=f"C{k}", lw=0.8, label=rf"$\nu$ = {r['nu']:.3g}")
        ax.axvline(r["m"]["args"]["adam_steps"], color=f"C{k}", lw=0.6, ls=":")
    ax.set_xlabel("Adam steps, then L-BFGS loss evaluations (dotted: hand-over)")
    ax.set_ylabel("total loss")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / f"{args.name}_loss.png", dpi=200)

    # ---------------- figure 4: sharpness during Adam (only runs that measured it)
    sh = [r for r in runs if r["m"].get("sharpness")]
    if sh:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for k, r in enumerate(runs):
            if not r["m"].get("sharpness"):
                continue
            s = np.array(r["m"]["sharpness"])
            ax[0].semilogy(s[:, 0], s[:, 1], "o-", color=f"C{k}", ms=3, label=rf"$\nu$ = {r['nu']:.3g}")
            ax[1].plot(s[:, 0], s[:, 2], "o-", color=f"C{k}", ms=3, label=rf"$\nu$ = {r['nu']:.3g}")
        ax[1].axhline(38, color="k", lw=1, ls="--", label="stability limit 38")
        ax[0].set_title(r"raw sharpness $\lambda_{\max}(H)$")
        ax[1].set_title(r"Adam-rescaled sharpness $\lambda_{\max}(P^{1/2}HP^{1/2})$")
        for a_ in ax:
            a_.set_xlabel("Adam step")
            a_.grid(alpha=0.3, which="both")
            a_.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ROOT / f"{args.name}_sharpness.png", dpi=200)

    print(f"\nfigures written to {ROOT}/{args.name}_*.png")


if __name__ == "__main__":
    main()
