"""Error metrics shared by the PINN and FNO evaluations."""

import numpy as np


def relative_l2(pred, ref) -> float:
    """||pred - ref||_2 / ||ref||_2 over all entries (the standard metric in the FNO/PINN literature)."""
    pred, ref = np.asarray(pred), np.asarray(ref)
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def max_abs(pred, ref) -> float:
    return float(np.max(np.abs(np.asarray(pred) - np.asarray(ref))))
