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

### 2026-12-16: pinn/study_nu1e-1, PINN on u0 = sin(2 pi x), nu = 0.1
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
- **What went wrong / what fixed it:** No errors or NaNs. There were a lot of spikes in the loss, on the order of 10^2 spikes, in the Adam regime. L-BFGS picks the best parameters from Adam. L-BFGS was able to converge, to about 10^-7. L-BFGS converged after about 2000 steps. Nothing needed fixing.
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.1, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 500, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "study_nu1e-1"}
- **Correction (2026-12-16):** spike count measured from history.npz: 62 (125) in 10000 Adam steps, with the rule: spike = the loss exceeds k times its minimum over the previous 100 Adam steps; counted once until it falls back below 1.5 times that minimum; k = 10 (k = 3 in brackets). The "order 10^2" estimate stands. Measured by Claude at the user's request.
- **Note (2026-12-16):** the heading says 2026-12-16, but this run was made on 2026-12-15 (the date in its metrics.json); the entry's comments were written on 2026-12-16. This run was executed twice on 2026-12-15 with the same command and identical results (same rel. L2 6.17e-05, final loss 1.88e-07, 4162 L-BFGS iterations, Adam best step 9975): training is deterministic on the CPU with a fixed seed. The block above is from the first execution; the files in results/pinn/study_nu1e-1/ are from the second, which measured 467.4 s training (Adam 284.1 s, L-BFGS 183.3 s; 46.5 s of sharpness measurements excluded) and FV N=256 in 2.20 s. Wall-clock time varies between executions by about 5%; quote the figure that matches the files. Added by Claude at the user's request.

### 2026-12-16: pinn/study_nu1e-2pi, PINN on u0 = sin(2 pi x), nu = 0.003183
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
- **What went wrong / what fixed it:** No errors or NaNs. There were significanlty more spikes in the loss, on the order of 10^3 spikes, in the Adam regime. L-BFGS picks the best parameters from Adam. L-BFGS was able to converge, to about 10^-6. L-BFGS converged after about 4000 steps. Nothing needed fixing.
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.003183098861837907, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 500, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "study_nu1e-2pi"}
- **Correction (2026-12-16):** "on the order of 10^3 spikes" is too high. Measured from history.npz: 120 (234) in 10000 Adam steps, about twice the nu = 0.1 count, not ten times. Rule: spike = the loss exceeds k times its minimum over the previous 100 Adam steps; counted once until it falls back below 1.5 times that minimum; k = 10 (k = 3 in brackets). Measured by Claude at the user's request.
- **Note (2026-12-16):** the heading says 2026-12-16, but this run was made on 2026-12-15 (the date in its metrics.json); the entry's comments were written on 2026-12-16. Added by Claude at the user's request.

### 2026-12-16: pinn/study_nu1e-3pi, PINN on u0 = sin(2 pi x), nu = 0.0003183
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
- **What went wrong / what fixed it:** No errors or NaNs. Adam struggled to find a minima, and after a spike, took significantly longer to recover, roughly 50 steps. L-BFGS began to decrease the loss minimising, but a significantly slow rate. It was not able to converge. There were also some smaller spikes in this region, but quite small. L-BFGS was still reducing the loss when the training ended.
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.0003183098861837907, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 500, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "study_nu1e-3pi"}
- **Correction (2026-12-16):** spike count measured from history.npz: 5 (12), far fewer than the other two runs. Rule: spike = the loss exceeds k times its minimum over the previous 100 Adam steps; counted once until it falls back below 1.5 times that minimum; k = 10 (k = 3 in brackets). Measured by Claude at the user's request.
- **Note (2026-12-16):** the heading says 2026-12-16, but this run was made on 2026-12-15 (the date in its metrics.json); the entry's comments were written on 2026-12-16. Added by Claude at the user's request.

### 2026-12-16: Analysis of predictions made on 2026-12-15, PINN training at decreasing nu, and using pinn_summary results
- As nu reduces, the equation becomes increasingly advection dominated. Additionally, with the sinusoidal initial condition, the characteristic lines are such that the solutions tends to develop sharp gradients, and eventually a shock.
- It was expected that as nu decreased, the relative error on the whole domain would increase. This is exactly observed, as the relative l2 error grows from the order -5 to -4 and finally -1 at the smallest nu. The expeceted error was incorrect as the PINN was more accurate for the large and moderate nu, and very optimistic for the smallest nu.
- Analysing the stability behaviour as Adam finds the minima of the loss function for the varying nu. The exepctation that the number of spikes would increase as nu decreased was correct, apart from the smallest nu, which seems to be an exception. 
- For the largest nu, we expected about 15 spikes in the adam region, which was an underestimation. Additionally, the as we continue to explore the minimum, as the number of epochs increases, the frequency of spikes increases, meaning Adam is struggling to keep stable, until the L-BFGS handoff starts, and the loss begins to reduce quickly until it plateaus around 10^-7. We can confirm this by analysing the sharpness/curvature of the loss function near the minimum of the loss function. This can be done by looking at the largest eigenvalue of the HEssian used in the Adam alg, as the largest step occurs in the corresponding eigenvetor of the largest eigenvalue. Additionally, we can rescale eigenvalues according to the natural scaling of the Adam alg, and it was derived that there is a stability limit for this rescaled eigenvalue, at which point the spikes occur. For the largest nu, the rescaled eigenvalue hovers below the limit, but tends toward the limit as we step through epochs.
- For the moderate nu, we have similar behaviour as the larger nu, except the fact that the frequency of spikes is significantly higher. It seems that Adam is incredibly unstable for this case, requiring the learning rate to be adjusted frequently. This is further shown by the largest eigenvalue which is significantly higher than that of the larger nu. An even stronger measure is the size of the largest eigenvalue, which very quickly hits the stability limit, and hovers near it for almost all the epochs, which translates to the very large frequency of spikes. 
- The smallest nu case is exceptional as the loss is orders of magnitude higher throughout the epochs. Clearly Adam is struggling to find the minima for this loss function, which is likely due to the curvature and sharpness. The largest eigenvalue shows this, as it is multiple orders of magnitude larger than the other cases. Additionally, for the rescasled eigenvalue, we have significantly more variability, and more tendency to overshoot the stability limit. The lower eigenvalue means the network learns much slower, meaning when the loss is being optimised, it happens slowly, and when the stability limit is overshot, we encounter a spike and it takes longer to recover, shown by the shallower gradient recoverign from the spike.
- Finally, the largest error in all cases was clumped near the x=0.5 region for all t, as this is the region where the shock developed, the main difficulty of the solution. This is exaggerated in the smallest nu case, where clearly the error is largest in this region, sometimes on the order of 1, for the maximum error. 
- **Corrections (2026-12-16), checked against history.npz, metrics.json and the saved models (measured by Claude at the user's request):**
  - *Spike counts:* see the corrections under each study entry: 62, 120 and 5 spikes (10x rule). nu = 0.01/pi has about twice as many as nu = 0.1, not ten times; nu = 0.001/pi has the fewest.
  - *"Multiple orders of magnitude larger" eigenvalue at nu = 0.001/pi:* the raw largest Hessian eigenvalue reaches 1.1e4 to 1.4e4, against 1.4e3 to 1.7e3 at 0.01/pi and 2.0e2 to 2.9e2 at 0.1: about one order of magnitude above 0.01/pi, about 50 times nu = 0.1.
  - *"More tendency to overshoot the stability limit" at nu = 0.001/pi:* the opposite. The Adam-rescaled eigenvalue is mostly well below 38 (values 2.4, 10.2, 15.5, 20.9, 23.0, ...) and reaches 39.0 once. Raw curvature high but rescaled curvature low means Adam's effective step is small: the loss stays large, so the gradients and v-hat stay large, and Adam crawls through a high-loss region rather than oscillating at the stability limit. The failure at 0.001/pi is therefore not an Adam instability, which is also why it has the fewest spikes. "The lower eigenvalue means the network learns much slower" should read: the low *rescaled* eigenvalue (small effective step) means it learns slowly.
  - *Clarification of the previous point (2026-12-16, Claude):* "mostly well below 38" overstates it. Of the 19 rescaled measurements at nu = 0.001/pi the median is 32, five are at or above 37.8, and the dips go down to 2.4. Fairer: below the limit most of the time and far more variable than the other two runs (whose medians are about 36 and 37), so Adam spends much less time at the stability limit.
  - *nu = 0.1 sharpness, a strengthening:* the raw eigenvalue falls (278 to 199) while the rescaled one rises (27 to 38), so the approach to the limit comes from Adam's effective step growing as gradients shrink, not from the landscape getting sharper.
  - *"The largest error in all cases was near x = 0.5 for all t":* true only at nu = 0.001/pi (x = 0.50 to 0.55 at all t). At nu = 0.01/pi it holds from t = 0.2 on; at t <= 0.1 the largest error is near x = 0.6. At nu = 0.1 there is no shock (max |u_x| decays from 6 to 0), the largest error is scattered (x = 0.14 to 0.74), and the largest of all is at t = 0.
  - *Shock resolution at nu = 0.001/pi:* the exact max |u_x| is about 490, so the shock is about 2/490 = 0.004 wide, while 8000 random collocation points are on average about 1/sqrt(8000) = 0.011 apart. Away from the shock the median error is about 1e-2; the max error of 2.0 is therefore more likely a misplaced or distorted front than a global sign flip (inferred, not yet measured: diagnose_pinn reports the front position).

### 2026-12-16: Hypothesis of why the PINN failed at nu=0.001/pi
- The loss in the IC data is identical for all the runs, so the shape of the loss funciton is purely defined by the loss of the pde/residual. The smaller nu allows for the physics to be more advection dominated, allowing shocks to be developed in the domain. This is also a problem for classical numerical methods, as finer meshes are required to resolve these shocks. However, in the PINN case, its possible that the loss funciton minima is very steep, and difficult to find numerically. 

### 2026-12-16: Revised Hypothesis of why the PINN failed at nu=0.001/pi
- The network in its current state is possible to represent the analytical solution, as I think the network in its current configuration would be able to train the analytical solution very well. The main error comes from the competing optimisations between the pde and the IC. Seen by the fact that Adam is not able to converge well to a minima, and L-BFGS is also taking a while to converge. This can be supported by the fact that the IC is wrong by 0.2 at t = 0 even though the IC term is in the loss, so the network has traded some IC accuracy for something else. I would be proved wrong if the network is not able to train on the analytical solution, as this means we are either underparametrising, or we need to train on more points. Additionally, we could try to clump more points near the shock, if this works, then again, it is not the competing losses, jsut an inability ot resolve the shock, with the current parameters. Thresholds: I'm wrong if the regression fit's relative L2 is above 1e-4 (capacity), or if the shock-point PINN's relative L2 falls below 1e-4 (sampling).

### 2026-12-16: Diagnosing nu=1e-3/pi - error and residual maps
- For most time, the front position obtained from the network solution is not near the analytical solution at all. Only around t=0.9 does it cross over. And at this time, the solution looks to be well represented, with small error for all x. For the other times, the shock is completely in the wrong position. However the loss in the residual is not as bad, only along the front posiiton is the pde not satisfied, whereas for the rest of the domain, the loss in the pde is quite small. This means the network converged to a solution that almost satisfies the pde, except near the shock. In other words the pde is not necessarily satisfied. This can be seen, as the loss in the PDE is relatively small at 10^-3 each. However the relative l2 error is bad as the network has a very large pointwise error within the domain for t>=0. The majority of this error is in the region near the shock and contributes the most, even at the initial condition this is the case. This points toward the fact that we may have insufficent resolution near the shock.

### 2026-12-16: pinn/diag_fit_nu1e-3pi, REGRESSION FIT to exact values (no PDE) on u0 = sin(2 pi x), nu = 0.0003183
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random data points in [0,1]x[0,1] (fixed), 256 IC points; loss = MSE to exact values (the 'residual' column in the history is this interior MSE)
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 (constant) for 10000 steps, then L-BFGS (strong Wolfe, history 50) from Adam's best weights (step 9859)
- **Epochs / steps:** 10000 Adam + 4168 L-BFGS iterations (6250 evaluations)
- **Wall-clock:** 108.3 s training (Adam 68.0 s, L-BFGS 40.3 s)
- **Seed:** 0
- **Final metrics:** loss 2.40e-06 (interior MSE 2.30e-06, IC 1.01e-07); rel. L2 vs exact 4.71e-03 (t=1: 4.76e-03), max abs 9.80e-02. FV N=256: rel. L2 2.30e-02 in 0.09 s
- **What went wrong / what fixed it:** Nothing needed fixing.
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.0003183098861837907, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 0, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "diag_fit_nu1e-3pi", "fit": "exact", "n_shock": 0, "shock_halfwidth": 0.02}
- **Comments:* The network trained almost perfectly. For most of the domain, the training was done well as the pointwise MSE from the training data was 10^-6, and 10^-7 for the IC. However, around t=0.2 when the shock begins to develop, the prediction becomes slightly inaccurate. This is what causes the l2 relative error and max error to be relatively large at 10^-3 and 10^-2 respectively. This further supports the fact that we have insufficient resolution near the shock. However, this still does a significantly better job compared to the PINN minimising the residual, leading to the fact that the network may not be underparametrised. Now what is left to test is when we clump points near the shock to try to capture the sharp features. 

### 2026-12-16: pinn/diag_shock_nu1e-3pi, PINN on u0 = sin(2 pi x), nu = 0.0003183
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random collocation points in [0,1]x[0,1] (fixed) + 8000 in |x - 0.5| < 0.02, 256 IC points
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 (constant) for 10000 steps, then L-BFGS (strong Wolfe, history 50) from Adam's best weights (step 5567)
- **Epochs / steps:** 10000 Adam + 5000 L-BFGS iterations (5528 evaluations)
- **Wall-clock:** 758.3 s training (Adam 485.3 s, L-BFGS 273.1 s)
- **Seed:** 0
- **Final metrics:** loss 1.09e-03 (residual 2.01e-04, IC 8.89e-04); rel. L2 vs exact 5.41e-01 (t=1: 9.24e-01), max abs 2.00e+00. FV N=256: rel. L2 2.30e-02 in 0.09 s
- **What went wrong / what fixed it:** Nothing needed fixing.
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.0003183098861837907, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 0, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "diag_shock_nu1e-3pi", "fit": "pinn", "n_shock": 8000, "shock_halfwidth": 0.02}
- **Comments:** We see almost the same behavior as the regular PINN train for the uniformly random grid of 8000 points. The shock position is completely wrong and the majority of the l2 error comes from the region (0.4,0.6), near the shock. Again we see that the loss in the IC is larger than the loss in the residual like the regular uniformly distributed grid. This leads us to believe that it is not underparametrisation, and it is definitely not mesh resolution as the root cause of the error. Supported by the fact that clumping 8000 points near the shock also did not help. 

### 2026-12-16: Overall interpretation of diagnosis
- For the regular PINN, the majority of the loss error is from the IC, the residual loss is also very small, except near the shock where the residual loss is large. 
- Fitting on the analytical solution provided a significantly better result, however it still struggled at the time when the shock develops, This was thought to be a mesh resoltuion issue near the shock. However we take away from this that the size of network that we chose is sufficient to represent the solution that we want. And the size of the error near the shock was on the order of 10^-2, significantly better than the rest of the runs. 
- Finally, clumping training points near the shock did not improve the PINN solution, in fact it may have made it worse. We take away from this that the issue is definitely not mesh resolution.
- Therefore, since the problem is not mesh resolution, or parametrisation, it must be that the competing losses are causing the network to train to the wrong solution. The network is identifying a function that almost satisfies the pde, except in the region of the shock. but this function is not able to satisfy the IC perfectly, and therefore competes. 

### 2026-12-16: Corrected interpretation of diagnosis, nu=0.001/pi (supersedes the entry above; drafted by Claude at my request, from measurements by diagnose_pinn and loss_at)
- Falsifier check, regression fit: my pre-set threshold was a relative L2 of 1e-4, and the fit reached 4.71e-3. By my own rule this falsifies "the network can represent the solution". The threshold was badly chosen: even FV at N=256 only reaches 2.30e-2 here, so 1e-4 was unrealistic for a shock about 0.004 wide. Compared with the PINN (4.06e-1), the fit is about 90 times better, with the front in exactly the right place (0.501 against 0.501) and the right steepness (max -u_x 440 against 439). So the network size limits accuracy to about 5e-3, but capacity does not explain the failure.
- Falsifier check, shock points: the PINN with 8000 extra points in |x - 0.5| < 0.02 reached 5.41e-1, not below my 1e-4 threshold. But its front sits at x = 0.464 to 0.427 for t = 0.2 to 1, outside the densely sampled strip (0.48 to 0.52). The network moved the shock out of the strip, so this run does not rule out sampling; it is evidence for it.
- PINN loss of each network, on its 8000 training points and on a uniform 256 x 100 grid (src/eval/loss_at.py, which reproduces the recorded study loss of 5.81e-3):

  | network | loss, training points | loss, uniform grid | rel. L2 vs exact |
  |---|---|---|---|
  | PINN (study_nu1e-3pi) | 5.81e-3 | 6.99e+1 | 4.06e-1 |
  | PINN + shock points (diag_shock_nu1e-3pi) | 1.11e-3 | 7.97e+0 | 5.41e-1 |
  | regression fit (diag_fit_nu1e-3pi) | 4.39e+0 | 2.74e-1 | 4.71e-3 |

- On the training points, the wrong PINN scores about 750 times lower than the near-correct fit. So the optimisers did their job: they found a function that the loss, as sampled, prefers. This is not an optimisation failure.
- On the uniform grid the ranking flips: the PINN's residual is about 30000 times larger than on its own training points, and the fit wins. The PINN satisfies the PDE at its collocation points but violates it badly between them.
- Mechanism: the shock is about 0.004 wide, while the 8000 random points are on average about 0.011 apart. The network can place a steep front in a gap between collocation points, where its large residual is never measured. The price is a distorted initial condition: at t = 0 the PINN already has a front at x = 0.56, about 8 times steeper than the true IC (max -u_x 52.7 against 6.3), which is where the IC loss of 3.42e-3 comes from. The competition between the IC and residual losses that I saw is real, but it is a symptom: it only exists because the sampled residual cannot see the shock.
- Physical check: by symmetry the exact shock is stationary at x = 0.501. The PINN's fronts move (0.56 to 0.50 in the study run; 0.47 to 0.43 with shock points). A finite-volume scheme that under-resolves a shock is still conservative, so the shock moves at the right speed. A collocation residual has no conservation built in, so a shock can sit or move anywhere that is not sampled.
- Diagnosis: with a fixed, finite set of collocation points, a PINN cannot see features narrower than the point spacing. At nu = 0.001/pi it exploits this by placing a misplaced shock between the points, trading a small IC error for a residual it never measures. The root cause is sampling, not capacity, and not the optimiser.
- Limitations: one seed for every run. A different seed may put the front elsewhere, which would be consistent with this picture but has not been tested.
- Next (Thursday): remedies that stop the front hiding. (1) Resample the collocation points during Adam, so the gaps move every step, then finish with L-BFGS on a larger fixed set. (2) Residual-based adaptive refinement: periodically evaluate the residual on a dense candidate set and add the worst points, which finds the front wherever it is. Predictions to be written before each run.

### Trying resampling training points as a remedy
### 2026-12-16: pinn/remedy_resample_nu1e-3pi, PINN on u0 = sin(2 pi x), nu = 0.0003183
- **Model:** PeriodicMLP (cos/sin x-embedding, tanh), width 32, 6 hidden layers, Xavier init
- **Parameters:** 5441
- **Data:** 8000 random collocation points in [0,1]x[0,1] (fixed), 256 IC points
- **Hardware:** CPU (Apple M1), 1 device
- **Precision:** float64
- **Optimiser / schedule:** Adam lr=0.001 (constant) for 10000 steps, then L-BFGS (strong Wolfe, history 50) from Adam's last weights
- **Epochs / steps:** 10000 Adam + 5000 L-BFGS iterations (5568 evaluations); collocation points resampled every 1 Adam step(s) and for each 500-iteration L-BFGS chunk
- **Wall-clock:** 464.3 s training (Adam 296.0 s, L-BFGS 168.3 s); plus 0.5 s of held-out checks, excluded
- **Seed:** 0
- **Final metrics:** loss 5.68e-03 (residual 1.42e-03, IC 4.26e-03); rel. L2 vs exact 6.52e-01 (t=1: 1.06e+00), max abs 1.97e+00. FV N=256: rel. L2 2.30e-02 in 0.08 s
- **Held-out residual** (mean squared PDE residual on a fixed uniform 256 x 100 grid, never trained on): 5.09e-02 after 1001 Adam steps; 2.96e-02 after 2001 Adam steps; 4.19e-02 after 3001 Adam steps; 7.04e-03 after 4001 Adam steps; 7.10e-03 after 5001 Adam steps; 7.31e-03 after 6001 Adam steps; 9.75e-03 after 7001 Adam steps; 4.98e-03 after 8001 Adam steps; 5.93e-02 after 9001 Adam steps; 1.07e-02 at the end of Adam; 2.61e+01 at the end; final training residual 1.42e-03
- **What went wrong / what fixed it:** No needed fix.
- **Command / config:** `python -m src.train.train_pinn` with {"nu": 0.0003183098861837907, "width": 32, "depth": 6, "n_colloc": 8000, "n_ic": 256, "lambda_ic": 1.0, "adam_steps": 10000, "lr": 0.001, "lr_schedule": "constant", "adam_last": false, "sharpness_every": 0, "lbfgs_iters": 5000, "seed": 0, "device": "cpu", "dtype": "float64", "tag": "remedy_resample_nu1e-3pi", "fit": "pinn", "n_shock": 0, "shock_halfwidth": 0.02, "resample_every": 1, "lbfgs_chunk": 500}

