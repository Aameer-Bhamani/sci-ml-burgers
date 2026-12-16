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

### 2026-12-15: pinn/nu1.00e-01_w32d6_s0, PINN on u0 = sin(2 pi x), nu = 0.1
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random collocation points in [0,1]x[0,1] (fixed), 256 IC points
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 for 2000 steps, then L-BFGS (strong Wolfe, history 50)
- **Epochs / steps:** 2000 Adam + 1000 L-BFGS iterations (1058 evaluations)
- **Wall-clock:** 91.2 s training (Adam 58.7 s, L-BFGS 32.5 s)
- **Seed:** 0
- **Final metrics:** loss 1.57e-06 (residual 1.34e-06, IC 2.30e-07); rel. L2 vs exact 2.89e-04 (t=1: 3.02e-03), max abs 8.25e-04. FV N=256: rel. L2 4.55e-05 in 1.97 s
- **What went wrong / what fixed it:** No errors or NaNs. There were three spikes in the loss, in the Adam regime. At the transition from adam to L-BFGS, there was a spike. L-BFGS recovered within ~5 evaluations. L-BFGS hit the 1000-iteration cap while still improving, so not converged. Late in L-BFGS the IC loss rose slightly (1.4e-7 → 2.5e-7) as the residual fell. Nothing needed fixing.
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.1, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 2000, "lr": 0.001, "lbfgs_iters": 1000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": null}

### 2026-12-15: pinn/nu1.00e-02_w32d6_s0, PINN on u0 = sin(2 pi x), nu = 0.01
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random collocation points in [0,1]x[0,1] (fixed), 256 IC points
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 for 2000 steps, then L-BFGS (strong Wolfe, history 50)
- **Epochs / steps:** 2000 Adam + 1000 L-BFGS iterations (1075 evaluations)
- **Wall-clock:** 91.5 s training (Adam 59.2 s, L-BFGS 32.3 s)
- **Seed:** 0
- **Final metrics:** loss 1.97e-06 (residual 1.93e-06, IC 4.41e-08); rel. L2 vs exact 3.12e-04 (t=1: 8.47e-04), max abs 7.02e-04. FV N=256: rel. L2 1.05e-03 in 0.21 s
- **What went wrong / what fixed it:** No errors or NaNs. Number of spikes in the loss for the Adam regime has increased to about 14 spikes, compared to 3 for nu=0.1. The handover from Adam to L-BFGS was clean this time, not during a spike. L-BFGS still hasn't fully converged as the loss was still falling when it hit the 1000 iteration limit. Nothing needed fixing. (Hypothesis, needs testing: The increase number of spikes could be due to the lower nu allows for a sharper front/gradient which is more difficult to resolve. This translates to increased curvature in the parameter space of the loss function, and causing more instability in the stepping of the Adam algorithm.)
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.01, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 2000, "lr": 0.001, "lbfgs_iters": 1000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": null}

### 2026-12-15: Predictions, PINN training at decreasing nu
- As nu reduces, we expect the relative l2 error over the spacetime domain to increase as, the steeper gradients will be harder to resolve in the parameter space. The l2 error is expected to be about 1e-3.
- The number of adam spikes will also increase, likely to be 15 in the nu=0.1 case and probably on the order of 10^2 in the smaller nu cases. 
- This is because the curvatures in the parameter space is hypothesised to be larger as nu reduces. The largest eigenvalue of the hessian will increase as nu reduces, and the effective learning rate required will reduce.
- From the investigations done before, the error is likely to be largest near x=0.5 for all t. 

### 2026-12-15: pinn/study_nu1e-1, PINN on u0 = sin(2 pi x), nu = 0.1
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random collocation points in [0,1]x[0,1] (fixed), 256 IC points
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 (constant) for 10000 steps, then L-BFGS (strong Wolfe, history 50) from Adam's best weights (step 9975)
- **Epochs / steps:** 10000 Adam + 4162 L-BFGS iterations (6250 evaluations)
- **Wall-clock:** 490.4 s training (Adam 300.0 s, L-BFGS 190.5 s); plus 48.5 s of sharpness measurements, excluded
- **Seed:** 0
- **Final metrics:** loss 1.88e-07 (residual 1.79e-07, IC 9.14e-09); rel. L2 vs exact 6.17e-05 (t=1: 6.67e-04), max abs 1.92e-04. FV N=256: rel. L2 4.55e-05 in 1.92 s
- **What went wrong / what fixed it:** <fill in>
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.1, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 500, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "study_nu1e-1"}

### 2026-12-15: pinn/study_nu1e-2pi, PINN on u0 = sin(2 pi x), nu = 0.003183
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random collocation points in [0,1]x[0,1] (fixed), 256 IC points
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 (constant) for 10000 steps, then L-BFGS (strong Wolfe, history 50) from Adam's best weights (step 9709)
- **Epochs / steps:** 10000 Adam + 4836 L-BFGS iterations (6251 evaluations)
- **Wall-clock:** 463.7 s training (Adam 282.7 s, L-BFGS 181.0 s); plus 46.4 s of sharpness measurements, excluded
- **Seed:** 0
- **Final metrics:** loss 8.14e-07 (residual 7.64e-07, IC 5.00e-08); rel. L2 vs exact 1.77e-04 (t=1: 2.93e-04), max abs 8.71e-04. FV N=256: rel. L2 4.40e-03 in 0.08 s
- **What went wrong / what fixed it:** <fill in>
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.003183098861837907, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 500, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "study_nu1e-2pi"}

### 2026-12-15: pinn/study_nu1e-3pi, PINN on u0 = sin(2 pi x), nu = 0.0003183
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random collocation points in [0,1]x[0,1] (fixed), 256 IC points
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 (constant) for 10000 steps, then L-BFGS (strong Wolfe, history 50) from Adam's best weights (step 4916)
- **Epochs / steps:** 10000 Adam + 5000 L-BFGS iterations (5718 evaluations)
- **Wall-clock:** 454.6 s training (Adam 285.1 s, L-BFGS 169.5 s); plus 46.9 s of sharpness measurements, excluded
- **Seed:** 0
- **Final metrics:** loss 5.81e-03 (residual 2.39e-03, IC 3.42e-03); rel. L2 vs exact 4.06e-01 (t=1: 2.08e-01), max abs 2.00e+00. FV N=256: rel. L2 2.30e-02 in 0.08 s
- **What went wrong / what fixed it:** <fill in>
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.0003183098861837907, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 500, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "study_nu1e-3pi"}