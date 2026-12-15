"""Largest Hessian eigenvalue of a loss ("sharpness"), by power iteration on Hessian-vector products.

Used to test the explanation of Adam's loss spikes: with momentum in Adam's form (beta1 = 0.9), training on a
quadratic is stable only while  lambda_max(P^1/2 H P^1/2) < 2 (1 + beta1) / (1 - beta1) = 38,  where
P = diag(lr / (sqrt(v_hat) + eps)) is Adam's per-parameter step size. See docs/Lesson2_Exercises_and_Questions.pdf.

A Hessian-vector product H w is the gradient of (grad L . w): one extra backward pass, no Hessian is ever formed.
For a PINN this differentiates through u_xx, so it costs a few training steps per product.
"""

import torch

ADAM_LIMIT_BETA1_09 = 2 * (1 + 0.9) / (1 - 0.9)     # = 38


def _flat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


def adam_step_sizes(opt: torch.optim.Adam) -> torch.Tensor:
    """Adam's current per-parameter step size lr / (sqrt(v_hat) + eps), flattened (the diagonal of P)."""
    g = opt.param_groups[0]
    lr, (_, beta2), eps = g["lr"], g["betas"], g["eps"]
    out = []
    for p in g["params"]:
        st = opt.state[p]
        bc2 = 1 - beta2 ** float(st["step"])
        out.append(lr / ((st["exp_avg_sq"] / bc2).sqrt() + eps))
    return _flat(out)


def sharpness(loss_fn, params, precond: torch.Tensor | None = None, iters: int = 20, seed: int = 0) -> float:
    """lambda_max of H (precond None) or of P^1/2 H P^1/2 (precond = diag of P), by power iteration.

    loss_fn() must return a scalar loss built from params. Uses its own random generator, so it does not
    change the training run's random state.
    """
    params = list(params)
    g = _flat(torch.autograd.grad(loss_fn(), params, create_graph=True))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(g.numel(), generator=gen, dtype=g.dtype).to(g.device)
    v /= v.norm()
    s = precond.sqrt() if precond is not None else None
    lam = 0.0
    for _ in range(iters):
        w = v * s if s is not None else v
        Hw = _flat(torch.autograd.grad(g, params, w, retain_graph=True))
        Mv = Hw * s if s is not None else Hw
        lam = torch.dot(v, Mv).item()
        v = Mv / Mv.norm()
    return lam
