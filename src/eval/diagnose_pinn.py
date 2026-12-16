"""Where does a PINN fail? Error map, residual map, shock position and zoomed snapshots for one run.

Run from the repo root, e.g.
    .venv/bin/python -m src.eval.diagnose_pinn --tag study_nu1e-3pi

Writes results/pinn/<tag>/diagnosis.png and prints a short table. Questions it answers:
* Is the error concentrated at the shock, and is u(x, 0) itself right?
* Is the PDE residual small where the error is large? If so, the network found a different function that
  nearly satisfies the PDE (an optimisation/competition problem); if the residual is large there too, the PDE
  is simply not satisfied at the shock (a sampling or capacity problem).
* Is the PINN's shock in the right place? (Position = where u_x is most negative.)
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.mlp import PeriodicMLP
from src.models.pinn import burgers_residual
from src.solvers.cole_hopf import cole_hopf_sine


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--nx", type=int, default=512)
    p.add_argument("--nt", type=int, default=101)
    a = p.parse_args()

    d = Path("results/pinn") / a.tag
    m = json.loads((d / "metrics.json").read_text())
    args = m["args"]
    nu = args["nu"]
    dtype = getattr(torch, args["dtype"])
    model = PeriodicMLP(args["width"], args["depth"]).to(dtype=dtype)
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))

    x = (np.arange(a.nx) + 0.5) / a.nx
    t = np.linspace(0.0, 1.0, a.nt)
    X, T = np.meshgrid(x, t)
    xt = torch.tensor(X.reshape(-1, 1), dtype=dtype, requires_grad=True)
    tt = torch.tensor(T.reshape(-1, 1), dtype=dtype, requires_grad=True)
    r = burgers_residual(model, xt, tt, nu).detach().numpy().reshape(X.shape)
    with torch.no_grad():
        u = model(xt, tt).numpy().reshape(X.shape)
    u_ex = np.stack([cole_hopf_sine(x, tk, nu) for tk in t])
    err = np.abs(u - u_ex)

    # shock position: where u_x is most negative (periodic central difference)
    def front(f):
        ux = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) * a.nx / 2
        return x[np.argmin(ux, axis=1)], -ux.min(axis=1)

    xs_ex, s_ex = front(u_ex)
    xs_nn, s_nn = front(u)

    print(f"{a.tag}, nu = {nu:.4g}")
    print("   t   | max err (x)        | |r| at that point | median |r| | front x: exact / net | max -u_x: exact / net")
    for tk in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        j = int(np.argmin(np.abs(t - tk)))
        i = int(np.argmax(err[j]))
        print(f"  {t[j]:4.2f} | {err[j, i]:.2e} ({x[i]:.3f}) | {abs(r[j, i]):.2e}          | {np.median(np.abs(r[j])):.1e}   "
              f"| {xs_ex[j]:.3f} / {xs_nn[j]:.3f}        | {s_ex[j]:7.1f} / {s_nn[j]:7.1f}")
    band = np.abs(X - 0.5) < 0.05
    print(f"  mean |r| inside |x-0.5|<0.05: {np.abs(r[band]).mean():.2e};  outside: {np.abs(r[~band]).mean():.2e}")
    print(f"  mean error inside: {err[band].mean():.2e};  outside: {err[~band].mean():.2e}")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    im = ax[0, 0].pcolormesh(x, t, err, cmap="magma", shading="auto")
    fig.colorbar(im, ax=ax[0, 0]); ax[0, 0].set_title("|u_net - u_exact|")
    im = ax[0, 1].pcolormesh(x, t, np.log10(np.abs(r) + 1e-12), cmap="viridis", shading="auto")
    fig.colorbar(im, ax=ax[0, 1]); ax[0, 1].set_title("log10 |PDE residual| of the network")
    for a_ in ax[0]:
        a_.set_xlabel("x"); a_.set_ylabel("t")
    ax[1, 0].plot(t, xs_ex, "k-", label="exact")
    ax[1, 0].plot(t, xs_nn, "r--", label="network")
    ax[1, 0].set_xlabel("t"); ax[1, 0].set_ylabel("front position (min u_x)"); ax[1, 0].legend(); ax[1, 0].grid(alpha=0.3)
    zoom = np.abs(x - 0.5) < 0.1
    for k, tk in enumerate([0.0, 0.2, 0.5, 1.0]):
        j = int(np.argmin(np.abs(t - tk)))
        ax[1, 1].plot(x[zoom], u_ex[j, zoom], color=f"C{k}", label=f"exact t={t[j]:.2f}")
        ax[1, 1].plot(x[zoom], u[j, zoom], "--", color=f"C{k}", label=f"net t={t[j]:.2f}")
    ax[1, 1].set_xlabel("x (zoom on the shock)"); ax[1, 1].legend(fontsize=7, ncol=2); ax[1, 1].grid(alpha=0.3)
    fig.suptitle(f"{a.tag}: nu = {nu:.4g}, rel. L2 = {m['pinn_rel_l2']:.2e}")
    fig.tight_layout()
    fig.savefig(d / "diagnosis.png", dpi=200)
    print(f"wrote {d / 'diagnosis.png'}")


if __name__ == "__main__":
    main()
