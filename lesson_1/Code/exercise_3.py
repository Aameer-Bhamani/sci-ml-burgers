import time

import matplotlib.pyplot as plt
import torch


# --- Model -------------------------------------------------------------------
# Defined once at module level, not inside train(): the class doesn't change
# between runs, only the width you pass in does.
class MLP(torch.nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, width), torch.nn.Tanh(),
            torch.nn.Linear(width, width), torch.nn.Tanh(),
            torch.nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x)


def target(x):
    return torch.sin(2 * torch.pi * x)


# --- One training run ----------------------------------------------------------
def train(width, n_epochs, seed, snapshot_epochs, x_fine):
    """Train one MLP and return everything needed for the plots and the table.

    snapshot_epochs: epochs at which to store the prediction on x_fine
                     (counted as "after this many optimiser steps").
    x_fine:          fine evaluation grid, shape (M, 1), shared by all runs.
    """
    torch.manual_seed(seed)

    model = MLP(width)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    x = torch.linspace(0, 1, 64).reshape(-1, 1)
    y = target(x)

    # TODO: count the parameters. Derive the formula in terms of width by hand
    #       first, then check it against the parameter tensors' sizes.

    # n_params = 1 + width*(4+width)
    n_params = sum(p.numel() for p in model.parameters())

    loss_history = []
    snapshots = {}

    # TODO: start the clock here
    start_time = time.perf_counter()

    for epoch in range(n_epochs):
        opt.zero_grad()
        loss = ((model(x) - y)**2).mean()
        loss.backward()
        opt.step()

        # TODO: record this epoch's loss as a plain Python float
        # loss_history.append(float(loss.detach()))
        loss_history.append(loss.item())

        # TODO: if (epoch + 1) is in snapshot_epochs, evaluate the model on
        #       x_fine without building a graph, and store the result in
        #       snapshots[epoch + 1]
        if epoch + 1 in snapshot_epochs:
            with torch.no_grad():
                snapshots[epoch + 1] = model(x_fine)
    
    
    # TODO: stop the clock here
    stop_time = time.perf_counter()
    wall_time = stop_time - start_time

    return {
        "width": width,
        "loss_history": loss_history,  # list of floats, length n_epochs
        "snapshots": snapshots,        # {epoch: tensor of shape (M, 1)}
        "n_params": n_params,
        "wall_time": wall_time,        # seconds, whole run
        "final_loss": loss.item(),            # TODO: last entry of loss_history
    }


# --- Experiment ----------------------------------------------------------------
if __name__ == "__main__":
    widths = [8, 32, 128]
    n_epochs = 10_000
    snapshot_epochs = [500, 2_000, 6_000, 10_000]
    seed = 1
    x_fine = torch.linspace(0, 1, 512).reshape(-1, 1)

    analytic = target(x_fine.detach())

    # TODO: call train() once per width (same seed for every width) and
    #       collect the returned dictionaries in a list called `results`
    results = []
    for width in widths:
        width_result = train(width, n_epochs, seed, snapshot_epochs, x_fine)
        results.append(width_result)

    # --- Table: one row per width ------------------------------------------------
    # TODO: print width, n_params, final_loss and wall_time for each run,
    #       plus the device used (CPU). Format the floats so the columns line up.

    # --- Figure 1: loss against epoch ----------------------------------------------
    # TODO: one line per width, log-scale y-axis, labelled axes, legend.
    plt.figure(1)
    for result in results:
        plt.semilogy(range(1, n_epochs + 1), result["loss_history"], label = f"Width: {result['width']}")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    # --- Figure 2: fit against target, one panel per snapshot epoch ------------------
    x_train = torch.linspace(0, 1, 64).reshape(-1, 1)   # same points train() uses
    n_snap = len(snapshot_epochs)

    fig2, axes2 = plt.subplots(1, n_snap, figsize=(3.5 * n_snap, 3.5),
                               sharey=True, constrained_layout=True)
    for ax, ep in zip(axes2, snapshot_epochs):
        ax.plot(x_fine, analytic, color="k", lw=3, alpha=0.25, label="target")
        ax.plot(x_train, target(x_train), "k.", ms=4, label="training points")
        for i, result in enumerate(results):
            ax.plot(x_fine, result["snapshots"][ep], color=f"C{i}", lw=1.2,
                    label=f"width {result['width']}")
        ax.set_title(f"after {ep:,} epochs")
        ax.set_xlabel("$x$")
        ax.grid(True, alpha=0.3)
    axes2[0].set_ylabel("$u(x)$")
    axes2[0].legend(fontsize=8, frameon=False)
    fig2.suptitle(r"MLP fit to $\sin(2\pi x)$")

    # --- Figure 2b: |prediction - target| on x_fine, log-scale y-axis ------------------
    fig3, axes3 = plt.subplots(1, n_snap, figsize=(3.5 * n_snap, 3.5),
                               sharey=True, constrained_layout=True)
    for ax, ep in zip(axes3, snapshot_epochs):
        for i, result in enumerate(results):
            err = (result["snapshots"][ep] - analytic).abs()
            ax.semilogy(x_fine, err, color=f"C{i}", lw=1,
                        label=f"width {result['width']}")
        ax.set_title(f"after {ep:,} epochs")
        ax.set_xlabel("$x$")
        ax.grid(True, which="major", alpha=0.3)
    axes3[0].set_ylabel(r"$|\hat{u}(x) - u(x)|$")
    axes3[0].legend(fontsize=8, frameon=False)
    fig3.suptitle("Pointwise error of the MLP fit")

    plt.show()
