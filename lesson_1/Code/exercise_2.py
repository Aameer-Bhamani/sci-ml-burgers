import torch

def du_analytic(x):
    return -2*x*torch.exp(-x*x)

def d2u_analytic(x):
    return 2*torch.exp(-x*x)*(2*x*x - 1)


x = torch.linspace(-3, 3, 201, dtype=torch.float64, requires_grad=True)
u = torch.exp(-x*x)

du  = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
# du  = torch.autograd.grad(u.sum(), x)[0]
d2u = torch.autograd.grad(du.sum(), x)[0]

error_du = torch.linalg.vector_norm(du - du_analytic(x.detach()), ord = float("inf"))
error_d2u = torch.linalg.vector_norm(d2u - d2u_analytic(x.detach()), ord = float("inf"))
print(float(error_du), float(error_d2u))