import torch
import matplotlib.pyplot as plt
import numpy as np

def f(x):
    return x*x*x*torch.sin(x)

def f_dash(x):
    return x*x*(x*torch.cos(x) + 3*torch.sin(x))

def central_diff(x, dx):
    result = (f(x+dx) - f(x-dx))/(2*dx)

    return result


dx_list = [10 ** -k for k in np.arange(1, 11, 0.1)]
error_cd_list = []

x = torch.linspace(0, 3, 10, dtype=torch.float64, requires_grad=True)
u = f(x)
du_analytic = f_dash(x.detach())
du_autograd = torch.autograd.grad(u.sum(), x)[0]

error_autograd = torch.linalg.vector_norm(du_autograd-du_analytic, ord = float("inf"))

for dx in dx_list:
    du_cd = central_diff(x.detach(), dx)
    error_cd = torch.linalg.vector_norm(du_cd - du_analytic, ord = float("inf"))
    error_cd_list.append(float(error_cd))


h = np.array(dx_list)
e = np.array(error_cd_list)
e_ad = float(error_autograd)
i_min = e.argmin()

fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)

ax.loglog(h, e, "o-", ms=3, lw=1.5, color="C0", label="central difference")
ax.axhline(e_ad, color="C3", ls="--", lw=1.5, label=f"autograd ({e_ad:.1e})")

# O(h^2) reference line, anchored at the largest h, drawn only where it's meaningful
mask = h >= 1e-6
ax.loglog(h[mask], e[0] * (h[mask] / h[0])**2, "k:", lw=1, label=r"$\mathcal{O}(h^2)$ reference")

ax.plot(h[i_min], e[i_min], "o", ms=8, mfc="none", mec="k")
ax.annotate(f"min {e[i_min]:.1e}\nat h = {h[i_min]:.0e}",
            xy=(h[i_min], e[i_min]), xytext=(15, -35), textcoords="offset points",
            fontsize=9, arrowprops=dict(arrowstyle="-", lw=0.8))

ax.set_xlabel(r"step size $h$")
ax.set_ylabel(r"$\max_i \, |D_h f(x_i) - f'(x_i)|$")
ax.set_title(r"Derivative error for $f(x) = x^3 \sin x$ (float64, CPU)")
ax.set_ylim(1e-16, 1e1)
ax.grid(True, which="major", alpha=0.4)
ax.grid(True, which="minor", alpha=0.15)
ax.legend(loc="upper left", frameon=False)

fig.savefig("exercise_1_error.png", dpi=200)
plt.show()