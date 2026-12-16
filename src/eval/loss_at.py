"""Evaluate the PINN loss (PDE residual + IC) of saved networks, including ones NOT trained as PINNs.

Run from the repo root, e.g.
    .venv/bin/python -m src.eval.loss_at --nu 0.001/pi --tags study_nu1e-3pi diag_fit_nu1e-3pi

Why: if a network that is close to the true solution (the regression fit) has a LOWER PINN loss than the
trained PINN, the PINN objective prefers the right answer and the optimiser failed to find it (an optimisation
problem). If it has a HIGHER PINN loss, the objective itself, as sampled, prefers the wrong function (a
problem with the loss, not the optimiser).

Two point sets, so the answer does not hinge on one sample:
* "train": the exact 8000 collocation points of a default run (seed 0; regenerated the way train_pinn does it).
* "grid":  a uniform 256 x 100 grid of cell centres in [0,1) x (0,1].
"""

import argparse
import json
from pathlib import Path

import torch

from src.models.mlp import PeriodicMLP
from src.models.pinn import pinn_loss
from src.train.train_pinn import parse_nu


def load(tag):
    d = Path("results/pinn") / tag
    a = json.loads((d / "metrics.json").read_text())["args"]
    model = PeriodicMLP(a["width"], a["depth"]).to(torch.float64)
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    return model, a


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nu", type=parse_nu, required=True)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--n-colloc", type=int, default=8000)
    a = p.parse_args()
    # the training points of a default seed-0 run, drawn exactly as train_pinn does: seed, build the model
    # (float32 init, then cast), then draw x_r, t_r in float64
    torch.manual_seed(0)
    PeriodicMLP(32, 6).to(torch.float64)
    x_tr = torch.rand(a.n_colloc, 1, dtype=torch.float64)
    t_tr = torch.rand(a.n_colloc, 1, dtype=torch.float64)
    torch.set_default_dtype(torch.float64)
    gx, gt = torch.meshgrid((torch.arange(256) + 0.5) / 256, torch.arange(1, 101) / 100, indexing="ij")
    sets = {"train": (x_tr, t_tr), "grid": (gx.reshape(-1, 1), gt.reshape(-1, 1))}
    x_ic = (torch.arange(256) / 256).reshape(-1, 1)

    print(f"PINN loss at nu = {a.nu:.4g} (lambda_ic = 1)")
    print(f"{'tag':24s} | {'points':5s} | {'total':>9s} | {'residual':>9s} | {'IC':>9s}")
    for tag in a.tags:
        model, _ = load(tag)
        for name, (x, t) in sets.items():
            x, t = x.clone().requires_grad_(True), t.clone().requires_grad_(True)
            tot, lr, lic = pinn_loss(model, x, t, x_ic, a.nu, 1.0)
            print(f"{tag:24s} | {name:5s} | {tot.item():9.2e} | {lr.item():9.2e} | {lic.item():9.2e}")


if __name__ == "__main__":
    main()
