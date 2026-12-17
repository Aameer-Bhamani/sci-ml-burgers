# Scientific Machine Learning for PDEs, Part 1: Physics-Informed Neural Networks vs a Verified Finite-Volume Solver on Burgers' Equation

*Part 1 of an investigation into scientific ML methods for PDEs. Part 2, operator learning with a Fourier neural operator, is planned.*

The aim of this project is to take my existing understanding of Neural Networks for supervised learning problems, and apply them to something I am extremely familiar with, PDEs. This is done by learning extensively about Physics Informed Neural Networks (PINNs). The goal is to understand the theory behind PINNs, how they are structured, how they behave and where they fail. We use a classical numerical method as a reference, as this is something I know very well. We use the 1D viscous Burgers' equation as a test case, as it is a good and simple model problem for nonlinear transport. Rather than tuning the PINN until it works, I treat its failures as the object of study, each experiment tests a specific explanation, and every run, including the failures, is recorded in the run log, with my predictions written down beforehand for the main study and diagnosis runs. The next step is operator learning (a Fourier neural operator trained over many initial conditions), where the cost of training is shared across many solutions.

**Key findings**
- the PINN is accurate at moderate ν (rel. L² ~1e-4) but FV matches that accuracy ~80–240× faster;
- at ν = 0.001/π the PINN fails (rel. L² 0.39) although the same network *can* represent the shock (4.7e-3 when fitted directly);
- the cause is in training (overfitting): the PINN hides a wrong front between its collocation points (training loss ~10⁴× lower than on validation points);
- PINNs unfeasible when compared to FV solver. But the prospect of FNOs is worth investigating.

![PINN vs exact solution at three viscosities](results/pinn/study_solutions.png)

## The question

Consider the 1D viscous Burgers' equation, with periodic boundary conditions for $x \in [0,1)$:

```math
\begin{aligned}
u_t + \left(\tfrac{u^2}{2}\right)_x &= \nu\, u_{xx}, \qquad t \in [0,1],\\ u(x,0) &= \sin 2\pi x.
\end{aligned}
```

The Burgers' equation is a widely used simplified model for studying nonlinear transport, whose nonlinear terms correspond directly to those in the fluid momentum conservation equation. Additionally, the Burgers' equation has a known analytical solution that makes it ideal for validating numerical methods. As the diffusion parameter $\nu$ is reduced, the dynamics become more advection dominated, and for the specific initial condition that we use, tends to develop a shock near $x=0.5$. Resolving the shock in classical numerical methods requires a finer mesh resolution to be able to capture the shock. Physics Informed Neural Networks (PINNs) are often presented as a mesh-free method of obtaining a numerical solution. In this study, we investigate the behaviour of a PINN trained on the same problem, and compare this method with classical numerical methods applied to the problem of shock capturing, in terms of accuracy and cost. 

## Methods

**Reference solver (finite volume).** Conservative scheme with Rusanov or exact Godunov flux, MUSCL reconstruction with the minmod limiter, and SSP-RK3 time stepping.
Verified against the exact Cole-Hopf solution. To test the solver, we compute the error of the numerical solution against the analytical, and measure the convergence order of the spatial scheme. The observed L¹ order is 1.97–1.99 on the finest grids, which is as expected and shows the classical numerical solver is working as expected. 
Details: [`docs/FV_Solver_Notes.pdf`](docs/FV_Solver_Notes.pdf), [`results/fv_convergence.png`](results/fv_convergence.png).

**PINN.**
- Network: Multi-layer Perceptron with tanh activation functions (infinitely differentiable), width 32, depth 6, 5441 parameters.
- Inputs: [cos 2πx, sin 2πx, 2t − 1]. The periodic boundary condition is built into the inputs (hard constraint); the initial condition is implemented weakly through the loss function.
- Loss: The network must train on the PDE being analysed, with the aim of capturing the physics of the problem. This is given as a mean squared PDE residual at $N_r = 8000$ random collocation points in $x$ and $t$, plus the initial-condition error at $N_0 = 256$ points, with $\lambda_{IC} = 1$. Residual derivatives come from autograd.

  ```math
  \mathcal{L} = \frac{1}{N_r}\sum_{i=1}^{N_r} r(x_i,t_i)^2 + \lambda_{IC}\,\frac{1}{N_0}\sum_{j=1}^{N_0} \big(u(x_j,0)-\sin 2\pi x_j\big)^2,
  \qquad r = u_t + u\,u_x - \nu\, u_{xx}
  ```
- Training: 10 000 Adam steps (lr 1e-3), then up to 5000 L-BFGS iterations (strong Wolfe line search).
- Setup: float64 on an Apple M1 **CPU**, seed 0.

**Comparison at equal accuracy.** For each ν, the cost of the FV solver is measured on the coarsest grid that matches the PINN's error, not on an arbitrary grid.

The FV solver and the PINN were built with an AI coding assistant (Claude Code). I wrote the PDE residual, verified the solver against the exact solution, and designed, ran and interpreted every experiment. 

## Training: Adam, then L-BFGS
For training the network, the aim is to find the network parameters that minimise the loss function. In order to do this, we use the Adam algorithm, followed by the quasi-Newton L-BFGS optimisation algorithm. We make this choice as Adam does well initially, finding a good region of parameter space where a minimum of the loss function sits, however it tends to become unstable and makes slow progress as it approaches the minimum. To help with this, we hand over the optimisation to L-BFGS using the best set of parameters found using Adam. Near a minimum, L-BFGS converges much faster than Adam, since it uses curvature information. However, it is not used from the start: its quadratic model of the loss is only reliable close to a minimum, and it begins with no curvature history, which is why Adam is used first to identify the region of parameter space. Ideally, L-BFGS would converge and plateau the loss function at the minimum. 

Training is full-batch (every step uses all collocation points, so one step is one epoch). Adam updates the parameters $\theta$ with

```math
\theta_{k+1} = \theta_k - \eta\, \frac{\hat m_k}{\sqrt{\hat v_k} + \epsilon},
```

where $\hat m_k$ and $\hat v_k$ are running averages of the gradient and its square ($\eta = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$). L-BFGS then refines the result with quasi-Newton steps, using curvature estimated from the last 50 gradient changes and a strong Wolfe line search.

Adam can be seen as a Forward Euler update step, of a damped oscillator, moving downhill in parameter space, along the negative gradient of the loss, with learning rate/time-step given by $\eta$. In the results Section 2, we tend to see a large number of instabilities as Adam converges, and these essentially arise as the stability criteria of the Forward Euler step was violated, analogous to the CFL condition in advection. Adam has built in adaptive learning rate/time stepping which allows the loss to recover after a few steps.


## Results

### 1. Accuracy and cost

| ν | PINN rel. L² error | PINN training time | FV grid matching PINN accuracy | FV error | FV time | FV faster by |
|---|---|---|---|---|---|---|
| 0.1 | 1.08e-4 | 467 s | N = 256 | 3.51e-5 | 1.9 s | ~240× |
| 0.01/π | 2.07e-4 | 464 s | N = 2048 | 9.02e-5 | 5.7 s | ~80× |
| 0.001/π | 0.385 (fails) | 455 s | N = 64 is already better | 6.23e-2 | 0.02 s | — |

Errors are measured at 11 times, t = 0, 0.1, …, 1 (`src/eval/pinn_summary.py`). PINN time is Adam plus L-BFGS; the FV time is one solve.

![Accuracy vs cost](results/pinn/study_accuracy_cost.png)

We see that in all cases, the PINN required a longer time to train and obtain a numerical solution, as compared with the FV solver. Additionally, for the case $\nu = 0.001/\pi$, the PINN's training converges, but to a wrong solution, whereas the FV solver gives a far better one (rel. L² 6.2e-2), with a relatively coarse $N=64$ mesh. On all metrics, for this forward problem, the classical FV solver outperforms the PINN.

### 2. Loss spikes during Adam

![Loss curves](results/pinn/study_loss.png)

Adam's loss spikes repeatedly: 62 spikes in 10 000 steps at ν = 0.1 and 120 at ν = 0.01/π, but only 5 at ν = 0.001/π, where training fails (spike = loss above 10× its minimum over the previous 100 steps). At the two larger ν, the measured sharpness of the loss, rescaled by Adam's preconditioner, approaches 38 (from 27 to 38 at ν = 0.1; between 34.5 and 38.8 at ν = 0.01/π), which is the stability limit for Adam with momentum $\beta_1 = 0.9$:

```math
\eta\,\lambda_{\max}\!\left(P^{1/2} H P^{1/2}\right) < \frac{2(1+\beta_1)}{1-\beta_1} = 38,
```

where $H$ is the Hessian of the loss and $P$ is Adam's diagonal preconditioner. In an earlier run at $\nu = 0.01$, measured across a single spike, the rescaled sharpness was 38.3 when the spike started, 38.8 at its peak and 36.8 after recovery, while the raw sharpness $\lambda_{\max}(H)$ barely changed (540 → 536).

![Sharpness](results/pinn/study_sharpness.png)

A spike occurs when the effective step size exceeds this limit: the update overshoots the minimum along the sharpest direction of the loss, and the loss jumps. Training then recovers because the large gradients after the overshoot increase Adam's second-moment estimate $\hat v$, which shrinks the effective step back below the limit. As $\hat v$ decays again, the step grows until the limit is reached once more, so the spikes repeat throughout training.

### 3. Why the PINN fails at ν = 0.001/π

All runs below use seed 0 at ν = 0.001/π. The exact front is about 0.004 wide; the collocation spacing is about 0.011.

| Experiment | What it tests | Result |
|---|---|---|
| Same network fitted directly to the exact solution | Can the network represent the shock? | rel. L² 4.7e-3, front in the right place → **capacity is not the cause** |
| PINN with 8000 extra points near x = 0.5 | Is the shock under-sampled? | rel. L² 0.54, front moved left out of the dense strip |
| PINN loss on its training points vs a held-out grid | Overfitting? | 5.8e-3 vs 69.9: the wrong solution scores ~10⁴× better on its own points |
| Fresh collocation points every Adam step | Does removing overfitting fix it? | Train and held-out residual agree during Adam, but the error stays: rel. L² 0.65. The L-BFGS stage (500 iterations per point set) overfitted again: held-out residual 26 vs 1.4e-3 on its training points |

![Diagnosis](results/pinn/study_nu1e-3pi/diagnosis.png)

The evidence points to two mechanisms. Capacity is not the cause: the same network fitted directly to the exact solution places the front correctly, so the failure lies in training. The first mechanism is overfitting, with a fixed set of collocation points, the PINN places a wrong front in the gaps between them, where the residual is never evaluated; its loss on its own training points is about 10⁴ times lower than on a held-out grid. Resampling the points every step removes this gap during Adam, but the error remains: the initial-condition loss stays at 1e-2 to 2e-2 and the network settles on a different wrong front, which suggests a second mechanism, plausibly a trade-off between fitting the initial condition and reducing the residual, however this is yet to be diagnosed.

**Physical consistency.** The finite-volume scheme is conservative, so it conserves the mean and moves the front at the speed given by the Rankine–Hugoniot condition by construction; here, by symmetry, the exact front stays at x = 0.5. The PINN enforces the PDE only as a pointwise penalty, which carries no such guarantee globally, and its front drifted from 0.56 to 0.495 over the run. For learned solvers, a small residual or L² error is therefore not enough: physical properties such as conservation and front speed need to be built in or checked explicitly.

## Conclusions
- For this problem, training a PINN is more computationally expensive, as compared with the FV solver. 
- For small $\nu$, the PINN's training converges, but to a wrong solution. 
- FV solver clearly preferred for practical simulations.
- However, using machine learning, if the physics of the governing equation can be learned, by training on different initial conditions, this may allow a more practical application.
- This is where operator learning can come in, which aims to learn on a data-set of numerical solutions of a range of different initial conditions. 

## Limitations

- One seed per configuration; one initial condition; three values of ν.
- CPU only (Apple M1, float64). Timings would differ on a GPU.
- Default hyperparameters were not tuned per ν.
- The validation set grid spacing (1/256) is comparable to the shock width at ν = 0.001/π.
- The second failure mechanism (after resampling) is a hypothesis, not tested.


## Next steps

- Fourier neural operator trained on many initial conditions, compared against the same FV baseline (planned; not started).

## What I learned
- I took my existing knowledge of neural networks for supervised learning and learned how to apply it for the case of obtaining a numerical solution of a PDE.
- PINNs train on the whole space-time domain, and ICs are seen as boundary conditions in time, and treated as such, with a weak imposition of the IC.
- Additionally, in the loss, the PINN aims to train on the residual of the PDE itself, trying to produce a function that captures the dynamics of the PDE. 
- However this is only done pointwise on the training points, which could cause the network to overfit, causing the PDE to not be satisfied at other points in the domain (as seen for the small $\nu$ runs)
- The ability to use machine learning in the first place is fascinating, and the idea of FNOs could allow for a generalisation of the solver, which could be even more powerful.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                              # solver and residual tests
python -m src.solvers.convergence_study          # FV convergence table and figures

# PINN study (each run takes about 8 min on an M1 CPU)
python -m src.train.train_pinn --nu 0.1      --sharpness-every 500 --tag study_nu1e-1
python -m src.train.train_pinn --nu 0.01/pi  --sharpness-every 500 --tag study_nu1e-2pi
python -m src.train.train_pinn --nu 0.001/pi --sharpness-every 500 --tag study_nu1e-3pi
python -m src.eval.pinn_summary --tags study_nu1e-1 study_nu1e-2pi study_nu1e-3pi --name study

# Diagnosis at nu = 0.001/pi
python -m src.train.train_pinn --nu 0.001/pi --fit exact --tag diag_fit_nu1e-3pi
python -m src.train.train_pinn --nu 0.001/pi --n-shock 8000 --tag diag_shock_nu1e-3pi
python -m src.train.train_pinn --nu 0.001/pi --resample-every 1 --tag remedy_resample_nu1e-3pi
python -m src.eval.diagnose_pinn --tag study_nu1e-3pi
python -m src.eval.loss_at --nu 0.001/pi --tags study_nu1e-3pi diag_shock_nu1e-3pi diag_fit_nu1e-3pi
```

Every run, including failures, is logged in [`RUNLOG.md`](RUNLOG.md), with my predictions written down beforehand for the main study and diagnosis runs.

## Layout

- `src/solvers/`: finite-volume solver, Cole-Hopf exact solution, convergence study
- `src/models/`: periodic MLP and the PINN loss
- `src/train/train_pinn.py`: training (Adam → L-BFGS; options for resampling, shock points, regression fit)
- `src/eval/`: summary tables and figures, diagnosis maps, loss comparison, sharpness
- `tests/`: solver convergence and gradient checks
- `docs/`: solver notes and day reports
