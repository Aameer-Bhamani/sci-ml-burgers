# Run log

One entry per training run, appended in date order. Entries are never edited after the fact
except to add a clearly dated correction underneath. Failed runs are logged too.

Hardware for this project: MacBook Pro, Apple M1 (one device). "MPS" means the M1 GPU via PyTorch's
Metal backend; "CPU" means the M1 CPU. Wall-clock time is measured, not estimated.

Environment: Python 3.12.16, PyTorch 2.15.0 (see requirements.txt).

## Template

### YYYY-MM-DD: <run id>, <short description>
- **Model:** <architecture, key hyperparameters>
- **Parameters:** <count from sum(p.numel() for p in model.parameters())>
- **Data:** <number of trajectories / collocation points, grid size, train/val/test split>
- **Hardware:** <CPU | MPS>, 1 device
- **Precision:** <float32 | float64>
- **Optimiser / schedule:** <e.g. Adam lr=1e-3, cosine decay>
- **Epochs / steps:** <n>
- **Wall-clock:** <measured time>
- **Seed:** <n>
- **Final metrics:** <train loss, val loss, rel. L2 on test, ...>
- **What went wrong / what fixed it:** <NaNs, unsupported ops, divergence, rollout blow-up, ...; "nothing" is allowed if true>
- **Command / config:** <exact command or config file to reproduce>

---

<!-- entries below -->
