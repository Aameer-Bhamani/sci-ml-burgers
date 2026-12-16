"""Train a PINN on viscous Burgers with u0 = sin(2 pi x): Adam first, then L-BFGS.

Run from the repo root, e.g.
    .venv/bin/python -m src.train.train_pinn --nu 0.01/pi
    .venv/bin/python -m src.train.train_pinn --nu 0.1 --adam-steps 2000 --lbfgs-iters 1000   # quick

Outputs go to results/pinn/<tag>/: metrics.json, figures, and (gitignored) model.pt and history.npz.
At the end the script prints a block to paste into RUNLOG.md; fill in the "what went wrong" line yourself.

Diagnostic options (for the failure at small nu):
    --fit exact      regression, not a PINN: the same network fitted to exact Cole-Hopf values at the same
                     points (no PDE). Tests whether the network can REPRESENT the solution at all.
    --n-shock K      K extra collocation points in the strip |x - 0.5| < --shock-halfwidth (all t), where the
                     shock forms. Tests whether the residual is too sparsely SAMPLED near the shock. It uses
                     prior knowledge of the shock position, so it is a diagnostic, not a remedy.

Remedy for the failure at small nu (collocation points overfitted; the shock hides in the gaps):
    --resample-every k   fresh uniform random collocation points every k Adam steps, so the gaps move and nothing
                         can hide in them. L-BFGS needs a fixed loss, so it then runs in chunks of --lbfgs-chunk
                         iterations, with fresh points and a fresh L-BFGS state for each chunk. Adam's LAST weights
                         go to L-BFGS (a "best" loss is meaningless when every step uses different points).

Every run also records the held-out residual: the mean squared PDE residual on a fixed uniform 256 x 100 grid that is
never trained on. A large gap between it and the training residual means the collocation points are overfitted.

Why two optimisers: Adam is robust far from a minimum, where the loss landscape of a PINN is badly
conditioned; L-BFGS builds a curvature model and converges much faster close to a minimum, but needs
deterministic full-batch gradients and a line search, and can stall or diverge from a poor start.
"""

import argparse
import copy
import datetime as dt
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch

from src.eval.metrics import max_abs, relative_l2
from src.eval.plots import loss_history, snapshot_lines, spacetime_panels
from src.eval.sharpness import adam_step_sizes, sharpness
from src.models.mlp import PeriodicMLP
from src.models.pinn import burgers_residual, pinn_loss
from src.solvers.cole_hopf import cole_hopf_sine, cole_hopf_sine_cell_averages
from src.solvers.fv_burgers import cell_centres, solve


def parse_nu(s: str) -> float:
    """Accept '0.01', '0.01/pi' or '1e-3/pi'."""
    s = s.strip().lower()
    if s.endswith("/pi"):
        return float(s[:-3]) / math.pi
    return float(s)


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nu", type=parse_nu, default=0.01 / math.pi)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=6, help="hidden layers")
    p.add_argument("--n-colloc", type=int, default=8000, help="interior collocation points")
    p.add_argument("--n-ic", type=int, default=256, help="initial-condition points")
    p.add_argument("--lambda-ic", type=float, default=1.0)
    p.add_argument("--adam-steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"],
                   help="cosine: decay from lr to lr/100 over the Adam phase")
    p.add_argument("--adam-last", action="store_true",
                   help="hand Adam's LAST weights to L-BFGS (default: its best weights)")
    p.add_argument("--sharpness-every", type=int, default=0,
                   help="measure Hessian sharpness every n Adam steps (0 = off; ~3 s per measurement)")
    p.add_argument("--lbfgs-iters", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--tag", default=None)
    p.add_argument("--fit", default="pinn", choices=["pinn", "exact"],
                   help="exact: regression on Cole-Hopf values at the same points (no PDE), as a diagnostic")
    p.add_argument("--n-shock", type=int, default=0, help="extra collocation points near x = 0.5")
    p.add_argument("--shock-halfwidth", type=float, default=0.02)
    p.add_argument("--resample-every", type=int, default=0,
                   help="fresh collocation points every k Adam steps (0 = fixed points); L-BFGS then runs in chunks")
    p.add_argument("--lbfgs-chunk", type=int, default=500, help="L-BFGS iterations per point set when resampling")
    a = p.parse_args()
    if a.resample_every and (a.fit != "pinn" or a.n_shock):
        p.error("--resample-every is for the plain PINN (no --fit exact, no --n-shock)")
    if a.device == "mps" and a.dtype == "float64":
        p.error("MPS has no float64; use --dtype float32 with --device mps")
    return a


def train(model, terms, args, resample=None, heldout=None, log_every=1000):
    """terms() returns (total, residual-or-interior term, IC term) for the current weights.
    resample(): draws fresh collocation points (None = fixed points). heldout(): held-out residual (or None)."""
    hist = {"total": [], "residual": [], "ic": [], "sharpness": [], "heldout": []}
    # sharpness: (step, lambda_H, lambda_Adam); heldout: (index in the loss history, held-out residual)

    def check_heldout():
        if heldout is not None:
            hist["heldout"].append((len(hist["total"]), heldout()))
            print(f"       held-out residual {hist['heldout'][-1][1]:.3e} (training residual {hist['residual'][-1]:.3e})")

    def record(total, lr_, lic):
        hist["total"].append(total.item())
        hist["residual"].append(lr_.item())
        hist["ic"].append(lic.item())

    # ---- phase 1: Adam
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.adam_steps, eta_min=args.lr / 100)
             if args.lr_schedule == "cosine" else None)
    loss_fn = lambda: terms()[0]
    best_loss, best_step, best_state, t_sharp, t_held = math.inf, -1, None, 0.0, 0.0
    t0 = time.perf_counter()
    for step in range(args.adam_steps):
        if args.sharpness_every and step > 0 and step % args.sharpness_every == 0:
            ts = time.perf_counter()
            lam_h = sharpness(loss_fn, model.parameters())
            lam_a = sharpness(loss_fn, model.parameters(), precond=adam_step_sizes(opt))
            hist["sharpness"].append((step, lam_h, lam_a))
            t_sharp += time.perf_counter() - ts
            print(f"       sharpness at step {step}: lambda_max(H) = {lam_h:.3e}, Adam-rescaled = {lam_a:.2f} (limit 38)")
        if resample is not None and step % args.resample_every == 0:
            resample()
        opt.zero_grad()
        total, lr_, lic = terms()
        total.backward()
        if total.item() < best_loss:          # loss of the weights BEFORE this step's update
            best_loss, best_step = total.item(), step
            best_state = copy.deepcopy(model.state_dict())    # state_dict holds live references: copy it
        opt.step()
        if sched is not None:
            sched.step()
        record(total, lr_, lic)
        if not math.isfinite(hist["total"][-1]):
            raise FloatingPointError(f"loss became {hist['total'][-1]} at Adam step {step}")
        if step % log_every == 0 or step == args.adam_steps - 1:
            print(f"adam {step:6d}  loss {hist['total'][-1]:.3e}  (res {hist['residual'][-1]:.2e}, ic {hist['ic'][-1]:.2e})")
            if step > 0 and step % log_every == 0:
                ts = time.perf_counter()
                check_heldout()
                t_held += time.perf_counter() - ts       # held-out checks are excluded from training time too
    t_adam = time.perf_counter() - t0 - t_sharp - t_held  # training time only, diagnostics excluded
    ts = time.perf_counter()
    check_heldout()
    t_held += time.perf_counter() - ts
    if not args.adam_last and resample is None and best_state is not None:
        model.load_state_dict(best_state)
        print(f"handing Adam's best weights to L-BFGS: step {best_step}, loss {best_loss:.3e} (last {hist['total'][-1]:.3e})")

    # ---- phase 2: L-BFGS (full batch; one .step() runs up to max_iter iterations)
    n_eval = 0

    def closure():
        nonlocal n_eval
        opt.zero_grad()
        total, lr_, lic = terms()
        total.backward()
        record(total, lr_, lic)
        n_eval += 1
        if n_eval % log_every == 0:
            print(f"lbfgs eval {n_eval:6d}  loss {hist['total'][-1]:.3e}")
        return total

    # one L-BFGS run on fixed points, or (when resampling) chunks with fresh points and a fresh L-BFGS state each
    chunks = [args.lbfgs_iters] if resample is None else \
        [min(args.lbfgs_chunk, args.lbfgs_iters - k) for k in range(0, args.lbfgs_iters, args.lbfgs_chunk)]
    n_iter = 0
    t0 = time.perf_counter()
    for c in chunks:
        if c <= 0:
            continue
        if resample is not None:
            resample()
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=c, max_eval=int(1.25 * c), history_size=50,
                                tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")
        opt.step(closure)
        n_iter += opt.state[opt._params[0]].get("n_iter", 0)
    t_lbfgs = time.perf_counter() - t0
    ts = time.perf_counter()
    check_heldout()
    t_held += time.perf_counter() - ts
    print(f"lbfgs done: {n_iter} iterations in {len([c for c in chunks if c > 0])} chunk(s), {n_eval} loss/gradient "
          f"evaluations, loss {hist['total'][-1]:.3e}")
    return hist, {"adam_s": t_adam, "lbfgs_s": t_lbfgs, "lbfgs_iters_done": int(n_iter), "lbfgs_evals": n_eval,
                  "sharpness_s": t_sharp, "heldout_s": t_held, "adam_best_step": best_step, "adam_best_loss": best_loss}


@torch.no_grad()
def predict(model, x, t, device, dtype):
    X, T = np.meshgrid(x, t)                       # shape (len(t), len(x))
    xt = torch.tensor(X.reshape(-1, 1), device=device, dtype=dtype)
    tt = torch.tensor(T.reshape(-1, 1), device=device, dtype=dtype)
    return model(xt, tt).cpu().numpy().reshape(X.shape)


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    tag = args.tag or f"nu{args.nu:.2e}_w{args.width}d{args.depth}_s{args.seed}"
    out = Path("results/pinn") / tag
    out.mkdir(parents=True, exist_ok=True)

    model = PeriodicMLP(args.width, args.depth).to(device=device, dtype=dtype)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{tag}: {n_params} parameters, {args.device}, {args.dtype}")

    # Collocation points: fixed uniform random sample of [0,1) x [0,1].
    x_r = torch.rand(args.n_colloc, 1, device=device, dtype=dtype).requires_grad_(True)
    t_r = torch.rand(args.n_colloc, 1, device=device, dtype=dtype).requires_grad_(True)
    x_ic = (torch.arange(args.n_ic, device=device, dtype=dtype) / args.n_ic).reshape(-1, 1)
    if args.n_shock:   # drawn AFTER the base points, so the base points match a run without them
        xs = 0.5 + args.shock_halfwidth * (2 * torch.rand(args.n_shock, 1, device=device, dtype=dtype) - 1)
        ts = torch.rand(args.n_shock, 1, device=device, dtype=dtype)
        x_r = torch.cat([x_r.detach(), xs]).requires_grad_(True)
        t_r = torch.cat([t_r.detach(), ts]).requires_grad_(True)

    pts = {"x": x_r, "t": t_r}           # the current collocation points (replaced when resampling)

    def resample():
        pts["x"] = torch.rand(args.n_colloc, 1, device=device, dtype=dtype).requires_grad_(True)
        pts["t"] = torch.rand(args.n_colloc, 1, device=device, dtype=dtype).requires_grad_(True)

    # held-out points: a fixed uniform 256 x 100 grid, never trained on (same grid as src/eval/loss_at.py)
    gx, gt = torch.meshgrid((torch.arange(256, device=device, dtype=dtype) + 0.5) / 256,
                            torch.arange(1, 101, device=device, dtype=dtype) / 100, indexing="ij")
    x_h, t_h = gx.reshape(-1, 1).requires_grad_(True), gt.reshape(-1, 1).requires_grad_(True)

    def heldout():
        r = burgers_residual(model, x_h, t_h, args.nu)
        return (r.detach() ** 2).mean().item()

    if args.fit == "pinn":
        terms = lambda: pinn_loss(model, pts["x"], pts["t"], x_ic, args.nu, args.lambda_ic)
    else:              # regression on exact values at the same points: no PDE anywhere
        xr_np, tr_np = x_r.detach().cpu().numpy().ravel(), t_r.detach().cpu().numpy().ravel()
        print(f"computing {xr_np.size} exact values for the regression fit ...")
        u_r = np.array([cole_hopf_sine(np.array([xi]), ti, args.nu)[0] for xi, ti in zip(xr_np, tr_np)])
        u_r = torch.tensor(u_r, device=device, dtype=dtype).reshape(-1, 1)
        u_ic = torch.sin(2 * math.pi * x_ic)
        x_d, t_d, t_ic = x_r.detach(), t_r.detach(), torch.zeros_like(x_ic)

        def terms():
            l_int = ((model(x_d, t_d) - u_r) ** 2).mean()
            l_ic = ((model(x_ic, t_ic) - u_ic) ** 2).mean()
            return l_int + args.lambda_ic * l_ic, l_int, l_ic

    hist, timing = train(model, terms, args, resample=resample if args.resample_every else None,
                         heldout=heldout if args.fit == "pinn" else None)

    # ---- evaluation against the exact solution, on a 256 x 101 grid of cell centres and times
    N = 256
    x, t = cell_centres(N), np.linspace(0.0, 1.0, 101)
    u_exact = np.stack([cole_hopf_sine(x, tk, args.nu) for tk in t])
    u_pinn = predict(model, x, t, device, dtype)

    # FV on the same grid, as the classical baseline (its error vs exact cell averages)
    t0 = time.perf_counter()
    u_fv = solve(cole_hopf_sine_cell_averages(N, 0.0, args.nu), args.nu, list(t))
    t_fv = time.perf_counter() - t0
    u_exact_avg = np.stack([cole_hopf_sine_cell_averages(N, tk, args.nu) for tk in t])

    metrics = {
        "tag": tag, "date": dt.date.today().isoformat(), "args": vars(args), "n_params": n_params,
        "hardware": f"{platform.machine()} {args.device}, 1 device", "torch": torch.__version__,
        "timing_s": timing, "final_loss": hist["total"][-1], "final_residual_loss": hist["residual"][-1],
        "final_ic_loss": hist["ic"][-1],
        "pinn_rel_l2": relative_l2(u_pinn, u_exact), "pinn_max_abs": max_abs(u_pinn, u_exact),
        "pinn_rel_l2_t1": relative_l2(u_pinn[-1], u_exact[-1]),
        "fv_N": N, "fv_rel_l2": relative_l2(u_fv, u_exact_avg), "fv_time_s": t_fv,
    }
    metrics["sharpness"] = hist["sharpness"]
    metrics["heldout_residual"] = hist["heldout"]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez(out / "history.npz", **{k: np.array(v) for k, v in hist.items()})
    torch.save(model.state_dict(), out / "model.pt")

    nu_s = f"{args.nu:.4g}"
    name = "PINN" if args.fit == "pinn" else "regression fit"
    spacetime_panels(x, t, [u_exact, u_pinn, np.abs(u_pinn - u_exact)],
                     ["exact (Cole-Hopf)", name, f"|{name} - exact|"], out / "spacetime.png",
                     suptitle=f"Burgers, nu = {nu_s}: {name} rel. L2 = {metrics['pinn_rel_l2']:.2e}")
    snapshot_lines(x, t, u_exact, u_pinn, [0.0, 0.25, 0.5, 1.0], out / "snapshots.png",
                   labels=("exact", name), title=f"nu = {nu_s}: exact (solid) vs {name} (dashed)")
    loss_history(hist, args.adam_steps, out / "loss.png", title=f"{name} loss, nu = {nu_s}")

    total_s = timing["adam_s"] + timing["lbfgs_s"]
    print(f"""
---------------- paste into RUNLOG.md ----------------
### {metrics['date']}: pinn/{tag}, {"PINN" if args.fit == "pinn" else "REGRESSION FIT to exact values (no PDE)"} on u0 = sin(2 pi x), nu = {nu_s}
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width {args.width}, {args.depth} hidden layers, Xavier init
- **Parameters:** {n_params}
- **Data:** {args.n_colloc} random {"collocation" if args.fit == "pinn" else "data"} points in [0,1]x[0,1] (fixed){f" + {args.n_shock} in |x - 0.5| < {args.shock_halfwidth}" if args.n_shock else ""}, {args.n_ic} IC points{"" if args.fit == "pinn" else "; loss = MSE to exact values (the 'residual' column in the history is this interior MSE)"}
- **Hardware:** {args.device.upper()} (Apple M1), 1 device
- **Precision:** {args.dtype}
- **Optimiser / schedule:** Adam lr={args.lr} ({args.lr_schedule}) for {args.adam_steps} steps, then L-BFGS (strong Wolfe, history 50) from Adam's {"last weights" if (args.adam_last or args.resample_every) else f"best weights (step {timing['adam_best_step']})"}
- **Epochs / steps:** {args.adam_steps} Adam + {timing['lbfgs_iters_done']} L-BFGS iterations ({timing['lbfgs_evals']} evaluations){f"; collocation points resampled every {args.resample_every} Adam step(s) and for each {args.lbfgs_chunk}-iteration L-BFGS chunk" if args.resample_every else ""}
- **Wall-clock:** {total_s:.1f} s training (Adam {timing['adam_s']:.1f} s, L-BFGS {timing['lbfgs_s']:.1f} s){f"; plus {timing['sharpness_s']:.1f} s of sharpness measurements, excluded" if timing['sharpness_s'] else ""}{f"; plus {timing['heldout_s']:.1f} s of held-out checks, excluded" if timing.get('heldout_s') else ""}
- **Seed:** {args.seed}
- **Final metrics:** loss {metrics['final_loss']:.2e} ({"residual" if args.fit == "pinn" else "interior MSE"} {metrics['final_residual_loss']:.2e}, IC {metrics['final_ic_loss']:.2e}); rel. L2 vs exact {metrics['pinn_rel_l2']:.2e} (t=1: {metrics['pinn_rel_l2_t1']:.2e}), max abs {metrics['pinn_max_abs']:.2e}. FV N={N}: rel. L2 {metrics['fv_rel_l2']:.2e} in {t_fv:.2f} s
- **Held-out residual** (mean squared PDE residual on a fixed uniform 256 x 100 grid, never trained on): {"; ".join(f"{v:.2e} {'at the end of Adam' if i == len(hist['heldout']) - 2 else 'at the end' if i == len(hist['heldout']) - 1 else f'after {k} Adam steps'}" for i, (k, v) in enumerate(hist['heldout'])) if hist['heldout'] else "not measured"}; final training residual {metrics['final_residual_loss']:.2e}
- **What went wrong / what fixed it:** <fill in>
- **Command / config:** `python -m src.train.train_pinn` with {json.dumps({k: v for k, v in vars(args).items()})}
------------------------------------------------------""")


if __name__ == "__main__":
    main()
