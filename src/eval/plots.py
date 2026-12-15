"""Figure helpers for the PINN and FNO write-up."""

import matplotlib.pyplot as plt
import numpy as np


def spacetime_panels(x, t, fields, titles, path, suptitle=""):
    """Heat maps of u(x, t). fields: list of arrays of shape (len(t), len(x)). The last one is
    drawn with its own colour scale (meant for an error field)."""
    fig, axes = plt.subplots(1, len(fields), figsize=(4.2 * len(fields), 3.6), sharey=True)
    vmax = max(np.abs(f).max() for f in fields[:-1])
    for k, (ax, f, title) in enumerate(zip(axes, fields, titles)):
        if k < len(fields) - 1:
            im = ax.pcolormesh(x, t, f, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        else:
            im = ax.pcolormesh(x, t, f, cmap="magma", shading="auto")
        fig.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("x")
    axes[0].set_ylabel("t")
    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def snapshot_lines(x, t, ref, pred, times, path, labels=("exact", "PINN"), title=""):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, tk in enumerate(times):
        j = int(np.argmin(np.abs(t - tk)))
        ax.plot(x, ref[j], color=f"C{k}", lw=1.2, label=f"{labels[0]}, t = {t[j]:.2f}")
        ax.plot(x, pred[j], "--", color=f"C{k}", lw=1.2, label=f"{labels[1]}, t = {t[j]:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def loss_history(hist, n_adam, path, title=""):
    fig, ax = plt.subplots(figsize=(7, 4))
    it = np.arange(len(hist["total"]))
    for key, style in [("total", "-"), ("residual", ":"), ("ic", "--")]:
        ax.semilogy(it, hist[key], style, lw=1, label=key)
    ax.axvline(n_adam, color="k", lw=0.8, alpha=0.6)
    ax.text(n_adam, ax.get_ylim()[1], "  Adam | L-BFGS", va="top", fontsize=8)
    ax.set_xlabel("Adam steps, then L-BFGS loss evaluations")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
