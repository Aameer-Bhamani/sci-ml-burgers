# Learning Burgers' equation: PINN vs FNO vs finite volume

**Status: work in progress.** Done: finite-volume reference solver, verified against the Cole-Hopf
exact solution (second-order convergence, see `docs/FV_Solver_Notes.pdf` and `results/fv_convergence.png`).
Not yet done: PINN, FNO, comparison.

Question: on the 1D viscous Burgers equation, u_t + (u^2/2)_x = nu u_xx (periodic, x in [0,1), t in [0,1]),
how do a physics-informed neural network and a Fourier neural operator compare with a verified
finite-volume solver in accuracy, long-rollout stability, generalisation and cost at equal accuracy?

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                         # 7 solver tests, ~4 s
python -m src.solvers.convergence_study    # convergence table and figures
```

## Layout

- `src/solvers/`: finite-volume reference solver and Cole-Hopf exact solution
- `src/data/`: dataset generation
- `src/models/`: MLP/PINN and FNO
- `src/train/`, `src/eval/`: training and evaluation scripts
- `tests/`: solver convergence test and gradient checks
- `RUNLOG.md`: every training run, including failures
