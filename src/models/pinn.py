"""PINN for viscous Burgers: u_t + u u_x - nu u_xx = 0 on x in [0, 1) periodic, t in [0, 1].

Loss = mean(r^2) over collocation points  +  lambda_ic * mean((u(x, 0) - u0(x))^2).
The periodic BC is built into the network (see mlp.py), so there is no BC term.

burgers_residual is written by Aameer. Everything else in this file is scaffolding.
"""

import torch


def burgers_residual(model, x: torch.Tensor, t: torch.Tensor, nu: float) -> torch.Tensor:
    """PDE residual r = u_t + u * u_x - nu * u_xx at the collocation points.

    Args:
        model: callable, model(x, t) -> u with shape (N, 1).
        x, t:  shape (N, 1). The caller has already set requires_grad=True on both.
        nu:    viscosity.
    Returns:
        r with shape (N, 1). The result must still be connected to the model parameters,
        so that loss = (r ** 2).mean() followed by loss.backward() gives correct
        parameter gradients.

    Hints:
        * torch.autograd.grad(outputs, inputs, grad_outputs=..., create_graph=...) returns a TUPLE.
        * u has shape (N, 1), not a scalar: grad_outputs=torch.ones_like(u) gives du_i/dx_i for every
          point at once. That works because u_i depends only on (x_i, t_i); explain why to yourself.
        * Decide for each of the derivative calls whether create_graph must be True, and why
          (see Lesson 1: create_graph vs retain_graph). tests/test_gradients.py will tell you if
          the parameter gradients come out wrong.
    """

    u = model(x, t)

    (u_x , u_t) = torch.autograd.grad(u, (x, t), create_graph=True, grad_outputs= torch.ones_like(u))
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u), create_graph= True)[0]

    r = u_t + u * u_x - nu * u_xx

    return r



def initial_condition(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * torch.pi * x)


def pinn_loss(model, x_r, t_r, x_ic, nu: float, lambda_ic: float = 1.0):
    """Returns (total, residual part, IC part). x_r, t_r need requires_grad=True."""
    r = burgers_residual(model, x_r, t_r, nu)
    loss_r = (r ** 2).mean()
    u_ic = model(x_ic, torch.zeros_like(x_ic))
    loss_ic = ((u_ic - initial_condition(x_ic)) ** 2).mean()
    return loss_r + lambda_ic * loss_ic, loss_r, loss_ic
