"""Carry-over (adstock) and diminishing-returns (saturation) functions in plain numpy.

These match the PyMC-Marketing definitions used in Phase 2:
- GeometricAdstock(l_max, normalize=True): weights alpha**k / sum(alpha**k), k = 0..l_max-1
- LogisticSaturation: (1 - exp(-lam * x)) / (1 + exp(-lam * x))
"""

from __future__ import annotations

import numpy as np


def geometric_weights(alpha: float, l_max: int, normalize: bool = True) -> np.ndarray:
    """Weights applied to this week (k=0) and the previous l_max-1 weeks."""
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    if l_max < 1:
        raise ValueError("l_max must be at least 1")
    w = alpha ** np.arange(l_max)
    return w / w.sum() if normalize else w


def geometric_adstock(x: np.ndarray, alpha: float, l_max: int, normalize: bool = True) -> np.ndarray:
    """Geometric carry-over along the first axis.

    out[t] = sum_k w[k] * x[t - k], with x before the first week treated as zero.
    """
    x = np.asarray(x, dtype=float)
    w = geometric_weights(alpha, l_max, normalize)
    out = np.zeros_like(x)
    for k, wk in enumerate(w):
        if k == 0:
            out += wk * x
        else:
            out[k:] += wk * x[:-k]
    return out


def logistic_saturation(x: np.ndarray, lam: float) -> np.ndarray:
    """Diminishing returns. 0 at x=0, rises and flattens towards 1. Larger lam saturates sooner."""
    x = np.asarray(x, dtype=float)
    return (1.0 - np.exp(-lam * x)) / (1.0 + np.exp(-lam * x))


def channel_contribution(
    spend: np.ndarray, alpha: float, lam: float, beta: float, scale: float, l_max: int
) -> np.ndarray:
    """Sales (AED) driven by one channel: beta * saturation(lam * adstock(spend) / scale)."""
    adstocked = geometric_adstock(spend, alpha, l_max)
    return beta * logistic_saturation(adstocked / scale, lam)


def steady_state_response(weekly_spend, lam: float, beta: float, scale: float):
    """Weekly sales from a constant weekly spend held long enough for carry-over to settle.

    With normalised adstock a constant spend x has adstock x, so carry-over drops out.
    """
    return beta * logistic_saturation(np.asarray(weekly_spend, dtype=float) / scale, lam)
